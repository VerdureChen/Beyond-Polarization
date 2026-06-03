# Evaluation

This directory holds the inference + ranking-quality measurement pipeline
used to produce every NDCG@10 number in the paper. Three pieces:

1. **`scripts/start_vllm_server.sh`** — launches an OpenAI-compatible
   vLLM server that serves a trained pointwise reranker.
2. **`scripts/run_eval_*.sh`** — one script per supervision regime; each
   reads a benchmark's `*.yesno_only.jsonl` (or `*.yesno-score.jsonl`)
   files, calls the vLLM server, and writes per-task scored jsonl
   files under `main_result*/...`.
3. **`scripts/run_metrics.sh`** — runs `src/eval_metrics.py` over those
   scored jsonl files using `pytrec_eval` and writes
   `*.eval_results.txt` containing NDCG@10.

All commands assume the **`eval-env`** conda environment.

## Layout

```
evaluation/
├── README.md                ← (this file)
├── src/
│   ├── run_eval.py          # Pointwise: noCoT or CoT (Stage I, GRPO, Decouple-stage1)
│   ├── run_eval_think.py    # Decouple stage 2: rationale already in input
│   ├── run_eval_multi.py    # Mtag: parses <score> + <answer> dual heads
│   ├── call_vllm.py         # OpenAI/vLLM streaming + log-prob bridge
│   ├── eval_metrics.py      # NDCG@10 via pytrec_eval
│   ├── dl_config.json       # task ordering + display names for TREC DL
│   ├── bright_config.json   # task ordering + display names for BRIGHT
│   └── beir_config.json     # BEIR ordering (not used in the paper)
└── scripts/
    ├── start_vllm_server.sh # launch vLLM (OpenAI-compatible)
    ├── run_eval_nothink.sh  # Direct Scoring (noCoT)
    ├── run_eval_think.sh    # Pointwise CoT
    ├── run_eval_thinkinput.sh  # Decouple stage 2 (cascaded scorer)
    ├── run_eval_multi.sh    # Mtag (Fine-Grained Supervision)
    └── run_metrics.sh       # NDCG@10 over one / many result dirs
```

Inputs and qrels are kept outside this directory:

| Resource                                    | Path (relative to repo root)        |
| ------------------------------------------- | ----------------------------------- |
| Per-paradigm reranker inputs (jsonl)        | `data_samples/eval_inputs/...`      |
| TREC DL19 / DL20 qrels                      | `benchmarks/qrels/anserini/topics-and-qrels/qrels.dl{19,20}-passage.txt` |
| BRIGHT qrels                                | `benchmarks/qrels/BRIGHT/{task}.tsv` |

## Inference inputs (what each `run_eval_*.sh` consumes)

`run_eval.py` and `run_eval_multi.py` expect a directory of jsonl files,
one per task, each line carrying at least the keys `qid`, `docid`,
`input` (the chat template's user message). The four scripts are wired
to four input layouts, all created by the data-construction step:

| Script                        | Input dir name                               | Used for                                               |
| ----------------------------- | -------------------------------------------- | ------------------------------------------------------ |
| `run_eval_nothink.sh`         | `tf_nothink_{DL,BRIGHT}_yesno_only`          | Direct Scoring (noCoT)                                 |
| `run_eval_think.sh`           | `tf_think_{DL,BRIGHT}_yesno_only`            | Pointwise CoT (zero-shot / SFT / +GRPO / Decouple s1)  |
| `run_eval_thinkinput.sh`      | `input_with_think_{N}B/tf_think_{DL,BRIGHT}` | Decouple stage 2 (rationale pre-merged into `input`)   |
| `run_eval_multi.sh`           | `multi_{DL,BRIGHT}_yesno-score`              | Mtag (parses `<score>0..4</score>` and `<answer>` heads) |

The merged `input_with_think_{N}B/...` directory used by
`run_eval_thinkinput.sh` is produced from the stage-1 outputs by
`data_construction/merge_infer_input.py` (it walks stage-1 think
outputs keyed by `(qid, docid)` and concatenates the `<think>...</think>`
block onto the `input` of the scorer-stage jsonl).

## Two-step usage

### Step 1. Inference

```bash
# (terminal A) launch vLLM
MODEL_PATH=/abs/path/to/sft_ckpt \
  bash scripts/start_vllm_server.sh

# (terminal B) run inference
MODEL_NAME=/abs/path/to/sft_ckpt \
INPUT_ROOT=data_samples/eval_inputs \
RESULT_ROOT=main_result \
  bash scripts/run_eval_think.sh my_save_name DL
```

For Mtag and Decouple stage 2 set the right `INPUT_ROOT` and call the
matching script:

```bash
# Mtag
MODEL_NAME=/abs/path/to/mtag_ckpt \
INPUT_ROOT=data_samples/eval_inputs \
RESULT_ROOT=main_result_multi \
THINK_MODE=true \
  bash scripts/run_eval_multi.sh mtag_cot_8b DL

# Decouple stage 2: rationale already merged into input
MODEL_NAME=/abs/path/to/stage2_scorer_ckpt \
INPUT_ROOT=data_samples/eval_inputs/input_with_think_8B \
RESULT_ROOT=main_result \
  bash scripts/run_eval_thinkinput.sh decouple_8b DL
```

### Step 2. Compute NDCG@10

```bash
# single leaf (the deepest dir produced by run_eval_*.sh, containing the per-task *.jsonl)
bash scripts/run_metrics.sh main_result/my_save_name/tf_think_DL_yesno_only/<model>/<mode>

# walk an entire result root
bash scripts/run_metrics.sh --batch main_result
```

The output goes to `eval_results/<auto-named>.eval_results.txt`. The
naming convention is encoded in `src/eval_metrics.py::get_result_filename`.

## Notes on the qrels layout

`src/eval_metrics.py` decides which qrels loader to use based on the
benchmark token in the input dir name; **the directory layout below is
required**:

```
benchmarks/qrels/
├── anserini/
│   └── topics-and-qrels/
│       ├── qrels.dl19-passage.txt
│       └── qrels.dl20-passage.txt
└── BRIGHT/
    ├── biology.tsv
    ├── earth_science.tsv
    ├── ...
    └── theoremqa_theorems.tsv
```

For DL pass `--qrels_dir benchmarks/qrels/anserini` (the loader will
internally look in `topics-and-qrels/qrels.{dl19,dl20}-passage.txt`).
For BRIGHT pass `--qrels_dir benchmarks/qrels/BRIGHT` (the loader will
look in `{task}.tsv`).

## Source-of-truth mapping (paper → script)

| Paper experiment                                   | Inference script             | Input dir                      |
| -------------------------------------------------- | ---------------------------- | ------------------------------ |
| Table 1 (zero-shot / SFT) noCoT columns            | `run_eval_nothink.sh`        | `tf_nothink_*`                 |
| Table 1 (zero-shot / SFT) DS-CoT / Gem-CoT columns | `run_eval_think.sh`          | `tf_think_*`                   |
| Fig 1 / Fig 4 data-scaling rows                    | `run_eval_{nothink,think}.sh`| `tf_{nothink,think}_*`         |
| Table 2 +GRPO (Stage II RL alignment)              | `run_eval_think.sh`          | `tf_think_*`                   |
| Table 2 Mtag-noCoT / Mtag-CoT                      | `run_eval_multi.sh`          | `multi_*_yesno-score`          |
| Table 2 +Decouple                                  | `run_eval_thinkinput.sh`     | `input_with_think_<N>B/...`    |
