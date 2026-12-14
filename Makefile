.PHONY: check check-locks check-dependency-age refresh-dependencies fmt lint build build-dist build-orin info python-env cuda-env check-offline check-ascend-offline check-gpu

UV ?= uv
PYTHON = $(UV) run --locked --offline --no-sync python
RUFF = $(UV) run --locked --offline --no-sync ruff
CUDA_PYTHON = $(UV) run --locked --offline --no-sync --project tools/environments/cuda python
CARGO_FEATURES ?=

ifeq ($(strip $(TMPDIR)),)
ifneq ($(wildcard artifacts/layout.json),)
WORK_ROOT := $(shell python3 python/orinfer_build/common/paths.py --root . --work-root 2>/dev/null)
ifneq ($(WORK_ROOT),)
export TMPDIR := $(WORK_ROOT)/tmp
$(shell mkdir -p "$(TMPDIR)")
endif
endif
endif

python-env: check-dependency-age
	$(UV) sync --locked

cuda-env: check-dependency-age
	$(UV) sync --locked --project tools/environments/cuda

check-dependency-age:
	python3 -m tools.dev.dependencies check

refresh-dependencies:
	$(PYTHON) -m tools.dev.dependencies refresh

check-locks: check-dependency-age
	$(UV) lock --check --offline
	$(UV) lock --check --offline --project tools/environments/cuda

build: check-dependency-age
	cargo build --release --locked --offline $(CARGO_FEATURES)

build-dist: check-dependency-age
	cargo build --profile dist --locked --offline -p orinfer-cli $(CARGO_FEATURES)

# Target Jetson AGX Orin Cortex-A78AE (ARMv8.2-A: inline LSE atomics, RCPC ldapr, FP16, dotprod, SHA2, CRC32).
build-orin: check-dependency-age
	RUSTFLAGS="-C target-cpu=cortex-a78ae $(RUSTFLAGS)" cargo build --profile dist --locked --offline -p orinfer-cli $(CARGO_FEATURES)

fmt:
	cargo fmt --all
	$(RUFF) format tools kernels python tests setup.py

lint:
	cargo fmt --all -- --check
	$(RUFF) format --check tools kernels python tests setup.py
	$(RUFF) check tools kernels python tests setup.py
	cargo clippy --workspace --all-targets --locked --offline $(CARGO_FEATURES) -- -D warnings

check: check-locks lint
	cargo test --workspace --locked --offline $(CARGO_FEATURES)
	$(PYTHON) -m orinfer_build.common.testing --environment cpu
	$(PYTHON) tools/bench/validate_plan.py

info:
	cargo run --locked --offline -p orinfer-cli -- info

check-offline:
	$(CUDA_PYTHON) -m orinfer_build.common.check_imports --backend cuda
	$(CUDA_PYTHON) -m orinfer_build.common.testing --environment cuda

check-ascend-offline:
	bash tools/environments/ascend/run.sh --without-devices python3 -m orinfer_build.common.check_imports --backend ascend
	bash tools/environments/ascend/run.sh --without-devices python3 -m orinfer_build.common.testing --environment ascend

check-gpu:
	$(PYTHON) tools/bench/check_gpu.py --model "$(MODEL)" --output "$(OUTPUT)"
