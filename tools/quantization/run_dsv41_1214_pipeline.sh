#!/usr/bin/env bash
# Self-contained offline quantization, EP8 balancing, FRACTAL_NZ export, and verification
# driver for DeepSeek-V4.1-Flash-1214 on an air-gapped / intranet 8x Ascend 910B3 host.
#
# Stages (all resumable & independently runnable):
#   preflight   Fast environment, NPU, disk, memory, checkpoint, and corpus sanity checks
#   audit       40-layer W4A8 residual-impact sensitivity audit (Option A, ~5-10 min)
#   calibrate   8-NPU + full-core SmoothQuant + 262K Act-Order Hessian-GPTQ + routing stats
#   export      100% full-refresh 1214 export (zero 1017 inheritance, 96 Engram shards,
#               Vision 309 tensors + certify_values, DSpark, FRACTAL_NZ W8, EP8 placement)
#   verify      validate-model + official 1214 reference KL/NLL check + concise numeric report
#   all         Run preflight -> calibrate -> export -> verify sequentially
#
# Required environment variables:
#   OFFICIAL_DIR       Path to official DeepSeek-V4.1-Flash-1214 checkpoint (48 safetensors)
#   BASE_MODEL         Path to existing 1017 v0.5.1 Orinfer model directory (structural template)
#   SOURCE_EXECUTION   Path to installed v0.5.1 execution cache (containing 8771922f...)
#   CORPUS_JSON        Path to calib-corpus-256x1024.json (brought into intranet)
#   ORINFER_BIN        Path to compiled `orinfer` binary
#   WORK_DIR           Output working directory (>= 1.1 TB free local NVMe recommended)
#
# Optional overrides:
#   W8_LAYERS          Space-separated W8 expert layers (default: "15 39")
#   CD_LAYERS          Space-separated GPTQ CD layers   (default: "0 2 3 4 5 7 37 38")
#   AUDIT_SEQS         Sequences for sensitivity audit  (default: 32)
#   CALIB_SEQS         Sequences for full calibration   (default: 256)
#   SEQ_LEN            Tokens per calibration sequence  (default: 1024)
#   WORKERS_PER_RANK   CPU GPTQ workers per NPU rank    (default: 24; set 12 on 96-core hosts)
#   EXPORT_WORKERS     Parallel shard writer threads    (default: 16)
#   ENGRAM_THREADS     OpenMP threads per Engram shard  (default: 4)
#   NPU_PYTHON         Python launcher with torch_npu   (default: "bash tools/environments/ascend/run.sh python3")
#   CPU_PYTHON         Python launcher for CPU steps    (default: "uv run --locked --offline python")

set -euo pipefail

STAGE="${1:-help}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

W8_LAYERS="${W8_LAYERS:-15 39}"
CD_LAYERS="${CD_LAYERS:-0 2 3 4 5 7 37 38}"
AUDIT_SEQS="${AUDIT_SEQS:-32}"
CALIB_SEQS="${CALIB_SEQS:-256}"
SEQ_LEN="${SEQ_LEN:-1024}"
WORKERS_PER_RANK="${WORKERS_PER_RANK:-24}"
EXPORT_WORKERS="${EXPORT_WORKERS:-16}"
ENGRAM_THREADS="${ENGRAM_THREADS:-4}"
NPU_PYTHON="${NPU_PYTHON:-bash tools/environments/ascend/run.sh python3}"
CPU_PYTHON="${CPU_PYTHON:-uv run --locked --offline python}"

require_var() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: Required environment variable ${name} is not set." >&2
    exit 2
  fi
}

run_npu_py() {
  # shellcheck disable=SC2086
  ${NPU_PYTHON} "$@"
}

run_cpu_py() {
  # shellcheck disable=SC2086
  ${CPU_PYTHON} "$@"
}

stage_preflight() {
  require_var OFFICIAL_DIR
  require_var BASE_MODEL
  require_var SOURCE_EXECUTION
  require_var CORPUS_JSON
  require_var ORINFER_BIN
  require_var WORK_DIR

  mkdir -p "${WORK_DIR}"
  echo "=== [1/5] PREFLIGHT CHECKS ==="
  echo "Host: $(uname -m) | CPUs: $(nproc) | Free RAM: $(free -g | awk '/Mem:/ {print $7}') GiB"
  echo "Disk free at WORK_DIR: $(df -BG "${WORK_DIR}" | awk 'NR==2 {print $4}')"
  command -v gcc >/dev/null || { echo "ERROR: gcc not found" >&2; exit 1; }
  "${ORINFER_BIN}" --version
  if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info -l | head -n 20
  fi

  run_cpu_py - "${OFFICIAL_DIR}" "${BASE_MODEL}" "${SOURCE_EXECUTION}" "${CORPUS_JSON}" "${CALIB_SEQS}" "${SEQ_LEN}" <<'PY'
import json, sys
from pathlib import Path

official = Path(sys.argv[1]).resolve(strict=True)
base_model = Path(sys.argv[2]).resolve(strict=True)
source_exec = Path(sys.argv[3]).resolve(strict=True)
corpus_path = Path(sys.argv[4]).resolve(strict=True)
calib_seqs = int(sys.argv[5])
seq_len = int(sys.argv[6])

cfg = json.loads((official / "config.json").read_text())
qc = cfg.get("quantization_config", {})
assert qc.get("expert_dtype") == "fp4" and qc.get("scale_fmt") == "ue8m0", f"Unexpected quantization_config: {qc}"
idx = json.loads((official / "model.safetensors.index.json").read_text())
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not (official / s).is_file()]
assert not missing, f"Missing official shards: {missing[:5]}"
assert len(idx["weight_map"]) == 96085, f"Unexpected tensor count: {len(idx['weight_map'])}"

desc = json.loads((base_model / "cache/model.json").read_text())
pkg = source_exec / desc["execution_package"]
assert (pkg / "package.json").is_file(), f"Missing execution package in SOURCE_EXECUTION: {pkg}"
assert (pkg / "model.json").is_file(), f"Missing model.json in {pkg}"
from orinfer_build.common.shared_json import decode
model = decode(json.loads((pkg / "model.json").read_text()))
missing_rope = [v["file"] for v in model.get("rope", {}).values() if not (pkg / v["file"]).is_file()]
assert not missing_rope, f"Unexpanded RoPE in SOURCE_EXECUTION ({missing_rope}); install package first"

corpus = json.loads(corpus_path.read_text())
seqs = corpus.get("sequences", [])
assert len(seqs) >= calib_seqs, f"Corpus has {len(seqs)} < {calib_seqs} sequences"
assert all(len(s["tokens"]) >= seq_len for s in seqs[:calib_seqs]), f"Corpus sequence shorter than {seq_len}"

print(json.dumps({
    "status": "PREFLIGHT_OK",
    "official_shards": len(shards),
    "official_tensors": len(idx["weight_map"]),
    "base_execution_package": desc["execution_package"],
    "max_context": desc["metadata"]["max_context"],
    "corpus_sequences": len(seqs),
    "corpus_seq_len": seq_len,
}, indent=2))
PY
}

stage_audit() {
  require_var OFFICIAL_DIR
  require_var CORPUS_JSON
  require_var WORK_DIR

  echo "=== [2/5] 40-LAYER W4A8 SENSITIVITY AUDIT (${AUDIT_SEQS}x${SEQ_LEN}) ==="
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    run_npu_py -m orinfer_build.models.deepseek_v41.calibrate_norot \
      --official-dir "${OFFICIAL_DIR}" \
      --corpus "${CORPUS_JSON}" \
      --out-dir "${WORK_DIR}/audit" \
      --num-seqs "${AUDIT_SEQS}" \
      --seq-len "${SEQ_LEN}" \
      --workers-per-rank "${WORKERS_PER_RANK}" \
      --audit-only
  echo "Audit report written to ${WORK_DIR}/audit/sensitivity-audit.json"
  echo "Review Top-2 W8 & Top-8 CD layers above, then set W8_LAYERS / CD_LAYERS before running calibrate."
}

stage_calibrate() {
  require_var OFFICIAL_DIR
  require_var CORPUS_JSON
  require_var WORK_DIR

  echo "=== [3/5] 8-NPU FULL CALIBRATION (${CALIB_SEQS}x${SEQ_LEN}, W8=[${W8_LAYERS}], CD=[${CD_LAYERS}]) ==="
  # shellcheck disable=SC2086
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    run_npu_py -m orinfer_build.models.deepseek_v41.calibrate_norot \
      --official-dir "${OFFICIAL_DIR}" \
      --corpus "${CORPUS_JSON}" \
      --out-dir "${WORK_DIR}/calibrated" \
      --w8-layers ${W8_LAYERS} \
      --cd-layers ${CD_LAYERS} \
      --num-seqs "${CALIB_SEQS}" \
      --seq-len "${SEQ_LEN}" \
      --workers-per-rank "${WORKERS_PER_RANK}"
}

stage_export() {
  require_var OFFICIAL_DIR
  require_var BASE_MODEL
  require_var SOURCE_EXECUTION
  require_var ORINFER_BIN
  require_var WORK_DIR

  echo "=== [4/5] 100% FULL-REFRESH EXPORT (FRACTAL_NZ W8 + EP8 + 96 ENGRAM + VISION + DSPARK) ==="
  # shellcheck disable=SC2086
  OMP_NUM_THREADS="${ENGRAM_THREADS}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    run_cpu_py -m orinfer_build.models.deepseek_v41.refresh_release \
      --official-dir "${OFFICIAL_DIR}" \
      --base-model "${BASE_MODEL}" \
      --source-execution "${SOURCE_EXECUTION}" \
      --work-dir "${WORK_DIR}/release" \
      --prep-dir "${WORK_DIR}/calibrated/prepared-experts" \
      --smoothquant-dir "${WORK_DIR}/calibrated/smoothquant" \
      --routing-counts "${WORK_DIR}/calibrated/routing-counts.json" \
      --w8-layers ${W8_LAYERS} \
      --bf16-qkv kv-sources \
      --w8-layout nz \
      --draft-w8-layout transposed_nz \
      --compact-engine "${ORINFER_BIN}" \
      --workers 32 \
      --export-workers "${EXPORT_WORKERS}" \
      --engram-threads "${ENGRAM_THREADS}"
}

stage_verify() {
  require_var OFFICIAL_DIR
  require_var ORINFER_BIN
  require_var WORK_DIR

  local model_dir="${WORK_DIR}/release/model"
  local exec_cache="${WORK_DIR}/release/installed-exec-cache"
  local verify_dir="${WORK_DIR}/verify"
  mkdir -p "${verify_dir}"

  echo "=== [5/5] OFFLINE & ON-DEVICE VERIFICATION ==="
  ORINFER_EXECUTION_CACHE="${exec_cache}" \
    "${ORINFER_BIN}" validate-model "${model_dir}" | tee "${verify_dir}/validate-model.txt"

  if [[ -n "${VISION_FIXTURE:-}" && -f "${VISION_FIXTURE}" ]]; then
    ORINFER_EXECUTION_CACHE="${exec_cache}" \
      "${ORINFER_BIN}" validate-ascend-vision \
      --model-dir "${model_dir}" \
      --fixture "${VISION_FIXTURE}" | tee "${verify_dir}/validate-vision.txt"
  fi

  # Optional teacher-forced official 1214 reference KL/NLL comparison when an inputs JSON is supplied.
  if [[ -n "${BENCH_INPUTS:-}" && -f "${BENCH_INPUTS}" ]]; then
    local pkg_digest
    pkg_digest="$(run_cpu_py -c "import json; print(json.load(open('${model_dir}/cache/model.json'))['execution_package'])")"
    local plan_path="${exec_cache}/${pkg_digest}/model.json"
    HCCL_DETERMINISTIC=strict HCCL_OP_EXPANSION_MODE=AIV HCCL_NPU_SOCKET_PORT_RANGE=auto \
      ORINFER_EXECUTION_CACHE="${exec_cache}" \
      "${ORINFER_BIN}" bench-ascend \
      --plan "${plan_path}" \
      --model-dir "${model_dir}" \
      --inputs "${BENCH_INPUTS}" \
      --output "${verify_dir}/ascend-result.json"

    run_npu_py -m orinfer_build.models.deepseek_v41.reference \
      --model-dir "${OFFICIAL_DIR}" \
      --inputs "${BENCH_INPUTS}" \
      --teacher "${verify_dir}/ascend-result.json" \
      --case "${REF_CASE:-p1024}" \
      --positions "${REF_POSITIONS:-129}" \
      --device npu:0 \
      --output "${verify_dir}/official-reference"
  fi

  echo "=== CONCISE SUMMARY ==="
  run_cpu_py - "${model_dir}" "${verify_dir}" <<'PY'
import json, sys
from pathlib import Path
model_dir = Path(sys.argv[1])
verify_dir = Path(sys.argv[2])
desc = json.loads((model_dir / "cache/model.json").read_text())
rel = json.loads((model_dir / "release-manifest.json").read_text())
summary = {
    "execution_package": desc["execution_package"],
    "max_context": desc["metadata"]["max_context"],
    "shards": len(rel["files"]),
    "total_gib": round(sum(v["bytes"] for v in rel["files"].values()) / (1 << 30), 2),
    "w8_layers": rel["norot_upgrade"]["w8_expert_layers"],
    "w8_layout": rel.get("w8_layout"),
    "ep8_balanced": rel.get("ep8_expert_placement"),
    "engram_rel_l2": rel.get("engram_quant_rel_l2"),
    "vision_max_v": rel.get("vision_value_compute", {}).get("maximum"),
    "smoothquant_active_layers": rel["norot_upgrade"]["smoothquant_active_layers"],
}
ref_summary = verify_dir / "official-reference" / "summary.json"
if ref_summary.is_file():
    summary["official_reference"] = json.loads(ref_summary.read_text())
print(json.dumps(summary, indent=2))
PY
}

case "${STAGE}" in
  preflight) stage_preflight ;;
  audit)     stage_audit ;;
  calibrate) stage_calibrate ;;
  export)    stage_export ;;
  verify)    stage_verify ;;
  all)
    stage_preflight
    stage_calibrate
    stage_export
    stage_verify
    ;;
  *)
    sed -n '2,38p' "$0"
    exit 2
    ;;
esac
