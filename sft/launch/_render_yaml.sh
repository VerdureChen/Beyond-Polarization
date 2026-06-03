#!/usr/bin/env bash
# ============================================================
# _render_yaml.sh — expand env vars inside a LLaMA-Factory yaml
# ============================================================
# LLaMA-Factory's argument parser does NOT expand ${VAR} placeholders
# inside yaml values. Every yaml in this release uses ${MODEL_DIR},
# ${CKPT_DIR}, ${DATA_DIR}, etc., which means a literal "src/train.py
# foo.yaml" call would feed those strings through to the trainer and
# fail with "FileNotFoundError: '${DATA_DIR}/dataset_info.json'".
#
# This helper:
#   1) takes an input yaml path
#   2) substitutes a whitelist of variables with their current shell
#      values (so unrelated $foo strings inside passages are untouched)
#   3) writes the result under ${LOG_DIR:-/tmp}/_rendered_yaml/
#   4) echoes the rendered path on stdout
#
# Usage from a launcher:
#     RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" path/to.yaml)
#     accelerate launch ... src/train.py "$RENDERED"
# ============================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <yaml_path>" >&2
  exit 1
fi

SRC="$1"
if [[ ! -f "$SRC" ]]; then
  echo "[render_yaml] $SRC not found" >&2
  exit 1
fi

# Whitelist of vars we expand. Add to this list if a new yaml introduces
# another placeholder. Anything not in the list passes through verbatim
# (so things like literal "$query" inside an instruction stay safe).
VARS='${MODEL_DIR} ${CKPT_DIR} ${DATA_DIR} ${PROJECT_ROOT} ${EVAL_DIR} ${LOG_DIR} ${SFT_ENV} ${SFT_ENV_BIN} ${CONDA_PREFIX}'

OUT_ROOT="${LOG_DIR:-/tmp}/_rendered_yaml"
mkdir -p "$OUT_ROOT"
# Tag the rendered file with the yaml's full path hash so two yamls
# named foo.yaml in different folders don't collide.
TAG=$(echo "$SRC" | shasum 2>/dev/null | awk '{print $1}' | head -c 8)
[[ -z "$TAG" ]] && TAG=$(echo "$SRC" | md5sum | awk '{print $1}' | head -c 8)
OUT="$OUT_ROOT/${TAG}-$(basename "$SRC")"

# envsubst with a whitelist (vars not in the list are not substituted).
envsubst "$VARS" < "$SRC" > "$OUT"

# Sanity: any remaining ${VAR} suggests an unset env var or a placeholder
# we forgot to whitelist. Bail with a clear message rather than passing a
# half-rendered yaml to the trainer.
if grep -qE '\$\{[A-Z_][A-Z0-9_]*\}' "$OUT"; then
  echo "[render_yaml] WARNING: unresolved placeholders in $OUT" >&2
  grep -nE '\$\{[A-Z_][A-Z0-9_]*\}' "$OUT" >&2 || true
  echo "[render_yaml] make sure the variable is exported, or extend VARS in $0" >&2
  exit 1
fi

echo "$OUT"
