# DSv4.1 Ascend 910B Production Deployment

This guide covers deploying **DeepSeek-V4.1 Flash-1017 W4A8** on **8× Ascend 910B (TP8)** with Orinfer **v0.5.1** (512K context).

---

## 1. Requirements & Capabilities

- **OS & Runtime**: Linux `aarch64`, `glibc >= 2.34`, **CANN 9.2**, 8 dedicated Ascend 910B NPUs (TP8).
- **Recommended Host**: ≥96 CPU cores and ≥1 TB host RAM when keeping Engram tables resident (~207 GiB) alongside 256 GiB CPU prefix cache offload.
- **Supported Features**: **512K (`524,288` tokens)** context window, OpenAI HTTP/SSE, continuous batching, DSpark speculative decoding (auto up to 5 drafts by default), device + CPU tiered prefix cache, DSML tool calling, thinking history, and single/multi-image vision (when paired with `vision.safetensors` and a vision-enabled execution package).
- **Package Digest (A2 W4A8, 512K)**: `8771922f0432f11ae66284c4cb412214457efd05ed409c69ccfb51b760073dba` (compact `shared-json-v1` + `rope_f32_v1` A2 package shipped with v0.5.1: 512K context, 128-way `PacketActive`-guarded fused `topk.merge_tree`, `912 MiB/card` indexer workspace aliasing into `w4.workspace`, M=6144 prefill, SP8 overlap, zero-TPipe Cube attention/dense/indexer/Engram fusions, and FRACTAL_NZ W8 `L15`/`L39`/DSpark banks; `11.94 GiB/card` idle free HBM after prewarming all 435 ACL Graphs).

---

## 2. Installation & Upgrade

### Install Engine & Execution Package

```bash
tar -xf orinfer-v0.5.1-linux-aarch64.tar.xz
bin/orinfer --version

bin/orinfer package install \
  orinfer-exec-deepseek-v41-flash-1017-w4a8-ascend910b-v0.5.1.tar.xz \
  --cache /srv/orinfer/execution-cache
```

### Model Weights (Byte-Identical to v0.5.0)

`v0.5.1` uses the exact same EP8-balanced & `FRACTAL_NZ` W8 weight shards as `v0.5.0` (zero weight re-download needed when upgrading from `v0.5.0`; update `cache/model.json` to `"execution_package": "8771922f0432f11ae66284c4cb412214457efd05ed409c69ccfb51b760073dba"` and `"max_context": 524288`).

Orinfer **v0.5.x** keeps the unrotated activation-calibrated weight values introduced in `v0.4.6` (`SmoothQuant + 262K Act-Order Hessian-GPTQ + L15/L39 W8`), applies lossless **EP8 load-balanced expert placement** across all 40 MoE layers (80 GPU W4 shards, `weights/shared/model-common.safetensors`, and `vision.safetensors` router biases), and repacks the **24 INT8 W8 shards** (~40 GiB) into native Ascend `FRACTAL_NZ` layout for higher Cube utilization:

- `weights/gpu/rank-0{0..7}/layer-15-w8.safetensors` and `layer-39-w8.safetensors`: EP8-balanced standard INT8 `FRACTAL_NZ` (`[E, N/32, K/16, 16, 32]`).
- `weights/dspark/rank-0{0..7}-layers-40-42.safetensors`: transposed INT8 `FRACTAL_NZ` (`[E, K/32, N/16, 16, 32]`).

All **96 host Engram table shards** (`weights/host/*`, ~206 GiB) plus `weights/shared/embedding.safetensors`, `weights/dspark/embedding.safetensors`, and `weights/dspark/shared.safetensors` (~209 GiB total, 99 shards) remain byte-identical and can be hardlinked into a new directory before downloading the updated GPU/shared/vision/draft shards and metadata from `immiq/DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8` (`main`). Legacy rotated weights (`v0.3.1`–`v0.4.4`) and `v0.4.6` ND W8 shards cannot be loaded directly by the `v0.5.0` execution package:

```bash
mkdir -p /data/model/dsv41-v0.5.0/weights/shared /data/model/dsv41-v0.5.0/weights/dspark
cp -al /data/model/dsv41-v0.4.6/weights/host /data/model/dsv41-v0.5.0/weights/host
cp -al /data/model/dsv41-v0.4.6/weights/shared/embedding.safetensors \
  /data/model/dsv41-v0.5.0/weights/shared/embedding.safetensors
cp -al /data/model/dsv41-v0.4.6/weights/dspark/embedding.safetensors \
  /data/model/dsv41-v0.5.0/weights/dspark/embedding.safetensors
cp -al /data/model/dsv41-v0.4.6/weights/dspark/shared.safetensors \
  /data/model/dsv41-v0.5.0/weights/dspark/shared.safetensors

hf download immiq/DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8 \
  --local-dir /data/model/dsv41-v0.5.0
```

Run `bin/orinfer validate-model /data/model/dsv41-v0.5.0` to verify frontend, execution package (`8771922f...` for v0.5.1 512K, or `01b9852e...` for v0.5.0 262K), and weight integrity.

---

## 3. Recommended Service Configuration

Bind `orinfer` to localhost behind your internal API gateway (which handles TLS, user quotas, and SSE pass-through with response buffering disabled). Store `ORINFER_API_KEY` in a protected env file outside the repository.

```bash
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_COREDUMP_SIGNAL=none
export ORINFER_EXECUTION_CACHE=/srv/orinfer/execution-cache
export ORINFER_A2_HOST_TABLE_MIB=212000
export ORINFER_VISION_CACHE_MIB=1024
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export HCCL_EXEC_TIMEOUT=120

bin/orinfer serve /data/model/dsv41-v0.5.0 \
  --model deepseek-v4.1 \
  --listen 127.0.0.1:8088 \
  --mtp-drafts auto \
  --max-speculative-tokens 0 \
  --graph full \
  --prefix-cache-mib 8192 \
  --kv-offload-mib 262144 \
  --request-body-mib 64 \
  --queue-timeout-ms 60000 \
  --output-timeout-ms 180000 \
  --drain-timeout-ms 120000
```

### Key Sizing Notes
- **Memory**: `--prefix-cache-mib 8192` is **per NPU**; `--kv-offload-mib 262144` is **total across TP ranks** (allocated on demand, does not expand active NPU KV capacity); `ORINFER_A2_HOST_TABLE_MIB=212000` pins ~207 GiB of Engram tables in RAM.
- **CPU / NUMA Placement**: When setting `ORINFER_A2_WORKER_CPUS` to bind the 8 `orinfer-a2-{0..7}` rank threads to NPU-local NUMA cores, leave dedicated unpinned host cores outside that set for `orinfer-gpu`, Tokio HTTP workers, preprocessing, Rayon Engram gathers, and host KV offload so host work does not preempt TP8 rank threads.
- **Startup & Shutdown Probes**: Full host-table loading can take several minutes—configure startup probes to `/health` (HTTP 200) with a ≥600 s grace window. Set your process manager's `SIGKILL` timeout > `--drain-timeout-ms` (120 s) so NPU and host-table teardown completes cleanly.
- **Sampling Defaults**: Unspecified requests default to `temperature=1`, `top_p=1`, `top_k=0` (set `temperature=0` explicitly for greedy output). Output budgets default to 8,192 (non-thinking), 65,536 (thinking), and 131,072 (thinking + `reasoning_effort=max`), clamped to remaining context.

### Optional Offline DSpark Cost Profile

To supply measured timing priors for the current execution package, run representative short traffic with `ORINFER_A2_DSPARK_POLICY_TRACE=1`, extract the profile, and place it in `$ORINFER_EXECUTION_CACHE/profiles/<execution_package>.json` (or set `ORINFER_A2_DSPARK_COST_MODEL`):

```bash
uv run --locked python -m tools.bench.dspark_costs \
  --log service.log \
  --output /srv/orinfer/execution-cache/profiles/<execution_package>.json
```

---

## 4. Concurrency, Timeouts & Client Retry Policy

- **Queue & Concurrency**: Default active cap is 32 requests (start interactive gateways around 16 concurrency); fixed queue depth is 128. On 8× 910B3 (64 GiB/card, `10.44 GiB` net KV HBM after `1.50 GiB` workspace reserve), unshared active concurrency scales by context length: 32 active at ≤64K, 28 at 128K, 19 at 256K, 14–15 at ~364K, and 10–11 at full 512K (`984 MiB/req/card`); shared 512K prefixes reach the full 32 active slot cap via VMM page sharing, and excess requests queue cleanly without OOM. Route long-context traffic through a separate gateway lane with higher client timeouts (e.g., 300 s interactive, 600 s+ long-context; 512K is the hard context cap, not a latency SLA).
- **Error Semantics**:
  - **Queue full**: HTTP `429` with `Retry-After: 1`.
  - **Queue deadline (`--queue-timeout-ms`)**: HTTP `408` (non-streaming) or SSE terminal error `request_queue_timeout` (`retryable=true`, `retry_after_ms=1000`). Use exponential backoff with bounded retries.
  - **Output stall (`--output-timeout-ms`)**: `client_output_timeout` (`retryable=false`).
  - **Idempotency**: Stop automatic retries once any text, thinking, or tool-call delta has been received.
- **Device Faults**: Any NPU driver error, rank timeout (`ORINFER_A2_COMMAND_TIMEOUT_MS` default 30 s for fast commands; `ORINFER_A2_HEAVY_COMMAND_TIMEOUT_MS` default 120 s for capture/offload/restore/vision), or HCCL failure (`HCCL_EXEC_TIMEOUT=120`) retires the TP team and exits `orinfer serve` with a non-zero exit code; configure systemd (`Restart=on-failure`) or Kubernetes to restart the service cleanly. Per-request constrained decoding dead-ends fail only that single request without retiring the TP team.

---

## 5. Tools, Vision & Rollback

- **Structured & Tool Output**: Use `strict: true` tools or `response_format: {type: "json_schema", ...}` whenever machine-parseable output is required; always inspect `finish_reason` before executing tools.
- **Vision**: Up to 1,024 visual tokens per image; control total history budgets via `image_processing` (`max_images`, `max_pixels`, `max_tokens_per_image`, `max_tokens`) and `--request-body-mib`.
- **Client Integration**: See [OpenCode](../examples/opencode.json) (`orinfer/deepseek-v4.1`) and [DeepSeek Harness](deepseek-harness.md).
- **Rollback**: Execution packages coexist by digest in the same cache, and model frontends live in versioned directories. Always record `{engine version, model dir, execution package digest, cost profile, CANN env}` before upgrading. To roll back, stop the new service, confirm NPU memory release, start the previous deployment unit, and verify a real request + prefix restore before switching gateway traffic back.
