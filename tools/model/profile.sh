#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# != 3 ]]; then echo 'usage: profile.sh MODEL_DIR REQUESTS.json NEW_OUTPUT_DIR' >&2; exit 2; fi
model_manifest="$1"
request_manifest="$2"
output_arg="$3"
cd "$repo_dir"
if [[ -d "$model_manifest" ]]; then model_manifest="$model_manifest/cache/model.json"; fi
if [[ "$output_arg" = /* ]]; then output_dir="$output_arg"; else output_dir="$repo_dir/$output_arg"; fi
if [[ -e "$output_dir" ]]; then echo "Refusing existing output $output_dir" >&2; exit 2; fi
mkdir -p "$output_dir/measurement-source"
cp --parents "$model_manifest" "$(dirname -- "$model_manifest")/weights/model.safetensors.index.json" "$request_manifest" tools/model/profile.sh python/orinfer_build/validation/profile_summary.py \
    crates/orinfer-engine/src/{model,artifact}.rs crates/orinfer-engine-core/src/{model,artifact,weights,loader,operators}.rs crates/orinfer-cli/src/main.rs \
    "$output_dir/measurement-source/"
cp "$request_manifest" "$output_dir/requests.json"
cp -r --parents crates/orinfer-cuda/src/{backend,runtime} crates/orinfer-model-sdk/src/{architecture.rs,device.rs} "$output_dir/measurement-source/"
cp target/release/orinfer "$output_dir/orinfer"
"$output_dir/orinfer" plan-model "$model_manifest" > "$output_dir/plan.json"
sha256sum "$model_manifest" "$request_manifest" "$output_dir/orinfer" > "$output_dir/identities.sha256"
gpu_lock=$(python3 "$repo_dir/python/orinfer_build/common/paths.py" --root "$repo_dir" --gpu-lock)
mkdir -p "$(dirname -- "$gpu_lock")"
exec 9>"$gpu_lock"
flock 9
python3 tools/bench/sample_machine.py --output "$output_dir/machine-before.json"
cleanup() {
    python3 tools/bench/sample_machine.py --output "$output_dir/machine-after.json" || true
}
trap cleanup EXIT
# Preserve target JSON/stderr separately from Nsight's own console output.
# Positional shell parameters keep filenames as data, not executable text.
ORINFER_MODEL_PROGRESS="$output_dir/progress.json" nsys profile \
    --output "$output_dir/trace" --force-overwrite=false --trace=cuda \
    --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    bash -c 'exec "$1" run-model "$2" "$3" >"$4" 2>"$5"' profile-target \
    "$output_dir/orinfer" "$model_manifest" "$request_manifest" \
    "$output_dir/report.json" "$output_dir/run.log" > "$output_dir/nsys.log" 2>&1
nsys export --type=sqlite --output "$output_dir/trace.sqlite" \
    "$output_dir/trace.nsys-rep" > "$output_dir/export.log" 2>&1
uv run --locked --offline --no-sync python -m orinfer_build.validation.profile_summary "$output_dir" "$model_manifest"
