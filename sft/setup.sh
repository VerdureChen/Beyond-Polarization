#!/usr/bin/env bash
# ============================================================
# setup.sh — wire this sft/ dir into an installed LLaMA-Factory
# ============================================================
# After cloning + `pip install -e .` of upstream LLaMA-Factory at the
# pinned commit (see envs/sft-env.pip.txt), run this once:
#
#   LLAMAFACTORY_REPO=/abs/path/to/LLaMA-Factory bash setup.sh
#
# It symlinks LLaMA-Factory's `src/` into this directory so the
# accelerate/deepspeed launchers below can use relative paths
# ("src/train.py", "examples/accelerate/...").
#
# After this completes, every script in launch/ assumes:
#   cwd = sft/        (i.e. ${PROJECT_ROOT} == this directory)
# and reads dataset jsonl from:
#   ${DATA_DIR}       (whatever you `export` it to; typically ./data
#                      with your training jsonl placed alongside
#                      data/dataset_info.json)
# ============================================================
set -euo pipefail

if [[ -z "${LLAMAFACTORY_REPO:-}" ]]; then
  echo "Usage: LLAMAFACTORY_REPO=/abs/path/to/LLaMA-Factory bash setup.sh"
  exit 1
fi

if [[ ! -d "$LLAMAFACTORY_REPO/src/llamafactory" ]]; then
  echo "[error] $LLAMAFACTORY_REPO does not look like a LLaMA-Factory checkout (no src/llamafactory)"
  exit 1
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# 1) src/  -> upstream LLaMA-Factory src/
if [[ -L src ]]; then rm src; fi
ln -s "$LLAMAFACTORY_REPO/src" src
echo "[ok] src -> $LLAMAFACTORY_REPO/src"

echo
echo "Done. Suggested next step:"
echo "  export PROJECT_ROOT=$HERE"
echo "  export DATA_DIR=$HERE/data        # then drop the training jsonl into data/"
echo "  export MODEL_DIR=/your/hf_models"
echo "  export CKPT_DIR=/your/sft_ckpts"
echo "  export EVAL_DIR=$HERE/../evaluation"
echo "  export LOG_DIR=$HERE/logs"
echo "  export CONDA_PREFIX=\$(conda info --base)"
echo "  export SFT_ENV=\$CONDA_PREFIX/envs/sft-env"
echo "  export SFT_ENV_BIN=\$SFT_ENV/bin"
echo "  conda activate sft-env"
echo "  bash launch/acc_train.sh"
