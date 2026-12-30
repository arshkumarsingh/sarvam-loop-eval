#!/usr/bin/env bash
# Runs on the Nebius VM. Installs vLLM 0.33.0 (the version Sarvam tested) and lm-eval,
# installs the loop plugin, then downloads the NVFP4 checkpoint while prefetching the
# eval datasets.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_DIR=${MODEL_DIR:-$HOME/models/sarvam-105b-1711}
MODEL_REPO=${MODEL_REPO:-sarvamai/sarvam-105b-1711}  # sarvamai/sarvam-30b for the 30B study
VLLM_VERSION=${VLLM_VERSION:-0.33.0}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

[ -d .venv ] || uv venv --python 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install "vllm==${VLLM_VERSION}" --torch-backend=auto
uv pip install "lm-eval>=0.4.9" "huggingface_hub[hf_xet]" numpy
# Graders for the generative check: IFEval (langdetect, immutabledict) and MATH-500
# (math-verify with the antlr4 4.11 runtime lm-eval's minerva_math asserts on).
uv pip install langdetect immutabledict "antlr4-python3-runtime==4.11" "math-verify[antlr4_11_0]"
uv pip install -e ./sarvam-loop-plugin

# Triton (vLLM's kernels, and the torch.compile'd MoE router vLLM uses even in eager
# mode) builds a small C extension on first use, which needs Python.h. Ubuntu's system
# Python, which uv picks for the venv, ships without it.
PY_INC=$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
if [ ! -f "$PY_INC/Python.h" ]; then
  PY_VER=$(python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
  echo "Installing python${PY_VER}-dev ($PY_INC/Python.h is missing)"
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "python${PY_VER}-dev"
fi
[ -f "$PY_INC/Python.h" ] || { echo "Python.h still missing at $PY_INC"; exit 1; }

# Plugin, Triton and torch.compile checks (a file, not a heredoc: Triton needs source).
python vm/gpu_check.py

mkdir -p "$(dirname "$MODEL_DIR")"
if [ "${MODEL_BF16_FROM_F32:-0}" = 1 ]; then
  # Sarvam-30B is published in FP32 (128.7 GB): fetch and store it as BF16 shard by shard
  # (router kept FP32, as vLLM keeps it). Converted shards are skipped on a rerun.
  echo "Fetching $MODEL_REPO as BF16 to $MODEL_DIR"
  ( python vm/fetch_bf16.py "$MODEL_REPO" "$MODEL_DIR" > download.log 2>&1 ) &
else
  echo "Downloading $MODEL_REPO to $MODEL_DIR (files already there are skipped)"
  ( hf download "$MODEL_REPO" --local-dir "$MODEL_DIR" --exclude "dspark/*" > download.log 2>&1 ) &
fi
DL=$!

# Prefetch every dataset the presets use (task list comes from vm/run_eval.py).
python - <<'PY' || true
import sys
sys.path.insert(0, "vm")
from run_eval import PRESETS, lm_tasks, missing_tasks
from lm_eval.tasks import TaskManager, get_task_dict
tm = TaskManager()
groups = PRESETS["full"]
unknown = missing_tasks(tm, groups)
if unknown:
    print("WARNING: this lm-eval does not know", unknown)
import time
for g, _ in groups:
    for attempt in range(1, 5):
        try:
            get_task_dict(lm_tasks(g), tm)
            print("prefetched", g)
            break
        except Exception as e:  # GPQA is gated: needs HF_TOKEN and accepted terms on the dataset page
            gated = "gated" in repr(e).lower()
            print(f"could not prefetch {g} (attempt {attempt}) -> {repr(e)[:200]}")
            if gated or attempt == 4:
                break
            time.sleep(15 * attempt)  # anonymous Hugging Face requests get rate-limited
PY

if ! wait "$DL"; then
  tail -20 download.log
  exit 1
fi
du -sh "$MODEL_DIR"
