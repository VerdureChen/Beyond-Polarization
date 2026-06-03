# Reranker evaluation inputs

This directory contains the per-benchmark inputs consumed by the
inference scripts in `evaluation/scripts/`. Each `*.jsonl` line carries
at least `{qid, docid, query, passage, input}` plus a benchmark-specific
label field; `input` is the chat-template user message used by
`run_eval*.py`.

## Coverage

| Subdirectory                        | Benchmark | Used by                          | In repo upload | Local on disk |
| ----------------------------------- | --------- | -------------------------------- | -------------- | ------------- |
| `tf_nothink_DL_yesno_only/`         | TREC DL19 / DL20  | `run_eval_nothink.sh`     | ✅              | ✅             |
| `tf_think_DL_yesno_only/`           | TREC DL19 / DL20  | `run_eval_think.sh`       | ✅              | ✅             |
| `multi_DL_yesno-score/`             | TREC DL19 / DL20  | `run_eval_multi.sh`       | ✅              | ✅             |
| `tf_nothink_BRIGHT_yesno_only/`     | BRIGHT (12 tasks) | `run_eval_nothink.sh`     | ❌ (.gitignore) | ✅             |
| `tf_think_BRIGHT_yesno_only/`       | BRIGHT (12 tasks) | `run_eval_think.sh`       | ❌ (.gitignore) | ✅             |
| `multi_BRIGHT_yesno-score/`         | BRIGHT (12 tasks) | `run_eval_multi.sh`       | ❌ (.gitignore) | ✅             |
| `input_with_think_8B/tf_think_DL_yesno_only/` | DL19/20 (Decouple stage 2) | `run_eval_thinkinput.sh` | ✅       | ✅             |

**Why the BRIGHT files are excluded from the repo upload.** Anonymous
GitHub enforces a 100 MB per-file size limit. Several BRIGHT per-task
jsonl files exceed this (e.g. `stackoverflow.yesno_only.jsonl` is
~117 MB). DL19/20 inputs are well under the limit and are kept in full.
The `.gitignore` in this directory automates the exclusion.

## Reconstructing BRIGHT inputs

The BRIGHT inputs are deterministic outputs of three artifacts:

1. **Raw BRIGHT corpus + queries** – the official release at
   <https://huggingface.co/datasets/xlangai/BRIGHT>.
2. **A first-stage retrieval run** – e.g. BM25 (top-100 per query).
3. **A pointwise prompt template** – see `appendix.tex` § "Prompt
   Templates" or `data_construction/prompts.py` (Direct Scoring,
   Pointwise CoT, Mtag).

For each `(query, doc)` pair surfaced by the first-stage run, format the
prompt and write one jsonl line. The schema must match what
`run_eval*.py` expects (an `input` field carrying the chat user-message
text plus `qid`, `docid`, `query`, `passage`, `label`, `task_type`,
`predict_way`).



## Reconstructing the Decouple stage-2 inputs

`input_with_think_8B/` is itself a **derived** artifact: the
`tf_think_DL_yesno_only/` jsonl files have had a `<think>...</think>`
block (produced by stage 1, the rationale-generator ckpt) prepended to
their `input` field. To rebuild for any other model size or for BRIGHT:

```bash
# 1. run stage-1 inference on tf_think_*_yesno_only with the
#    "thinkonly" SFT ckpt -> writes a *.thinkonly_pointwise_think.jsonl
#    that contains a `response` field with the rationale.
bash evaluation/scripts/run_eval_think.sh thinkonly_8b DL

# 2. merge the rationale back into the scorer-stage input.
python data_construction/merge_infer_input.py \
       --source-dir main_result/thinkonly_8b \
       --target-dir data_samples/eval_inputs/tf_think_DL_yesno_only \
       --output-dir data_samples/eval_inputs/input_with_think_8B/tf_think_DL_yesno_only
```

`merge_infer_input.py` keys on `(qid, docid)` so any first-stage run
that emits the same keys can be merged.
