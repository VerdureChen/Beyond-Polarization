#!/usr/bin/env bash
# ============================================================
# run_metrics.sh — Compute NDCG@10 for one or many result dirs
#
# Wraps src/eval_metrics.py. Each ``--result_dir`` produced by a
# ``run_eval_*.sh`` script contains per-task jsonl files; this
# script picks the right qrels + config (DL19/20 vs BRIGHT) based
# on the path token and writes one ``*.eval_results.txt`` line per
# call into ``$OUTPUT_DIR``.
#
# Conventions (must match what the run_eval_*.sh scripts produce):
#   - DL paths contain "DL_yesno_only" or "DL_yesno-score"
#   - BRIGHT paths contain "BRIGHT_yesno_only" or "BRIGHT_yesno-score"
#
# Two ways to call it:
#
#   1) Single result dir
#      bash run_metrics.sh path/to/main_result/<save>/<input_subdir>/<model>/<mode>
#
#   2) Batch over a parent result root: it walks two levels deep and
#      runs metrics for every leaf containing *.jsonl files
#      bash run_metrics.sh --batch path/to/main_result
#
# Environment variables:
#   QRELS_DIR_DL      default benchmarks/qrels/anserini   (must contain topics-and-qrels/qrels.dl{19,20}-passage.txt)
#   QRELS_DIR_BRIGHT  default benchmarks/qrels/BRIGHT     (must contain {task}.tsv)
#   CONFIG_DIR        default src                          (dl_config.json / bright_config.json)
#   OUTPUT_DIR        default eval_results
# ============================================================
set -euo pipefail

QRELS_DIR_DL=${QRELS_DIR_DL:-benchmarks/qrels/anserini}
QRELS_DIR_BRIGHT=${QRELS_DIR_BRIGHT:-benchmarks/qrels/BRIGHT}
CONFIG_DIR=${CONFIG_DIR:-src}
OUTPUT_DIR=${OUTPUT_DIR:-eval_results}
mkdir -p "$OUTPUT_DIR"

run_one() {
  local result_dir="$1"
  local qrels config

  if   [[ "$result_dir" == *DL_yesno_only*    || "$result_dir" == *DL_yesno-score*    ]]; then
    qrels="$QRELS_DIR_DL"
    config="$CONFIG_DIR/dl_config.json"
  elif [[ "$result_dir" == *BRIGHT_yesno_only* || "$result_dir" == *BRIGHT_yesno-score* ]]; then
    qrels="$QRELS_DIR_BRIGHT"
    config="$CONFIG_DIR/bright_config.json"
  else
    echo "[skip] cannot infer benchmark from path: $result_dir" >&2
    return 0
  fi

  if ! ls "$result_dir"/*.jsonl >/dev/null 2>&1; then
    echo "[skip] no *.jsonl in: $result_dir" >&2
    return 0
  fi

  echo "[metrics] $result_dir"
  python src/eval_metrics.py \
    --result_dir "$result_dir" \
    --qrels_dir  "$qrels" \
    --config     "$config" \
    --output_dir "$OUTPUT_DIR"
}

if [[ $# -eq 0 ]]; then
  echo "Usage:"
  echo "  bash run_metrics.sh path/to/result_leaf"
  echo "  bash run_metrics.sh --batch path/to/main_result"
  exit 1
fi

if [[ "$1" == "--batch" ]]; then
  ROOT=${2:?"--batch requires a directory"}
  # walk every directory that directly contains *.jsonl
  while IFS= read -r -d '' d; do
    run_one "$d"
  done < <(find "$ROOT" -type d -print0 \
           | xargs -0 -I{} bash -c 'compgen -G "{}/*.jsonl" >/dev/null && printf "%s\0" "{}"')
else
  for d in "$@"; do
    run_one "$d"
  done
fi
