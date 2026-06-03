# Supervised Fine-Tuning

This directory contains the recipes for every SFT model reported in the
paper, organized by paper experiment. All YAMLs target the LLaMA-Factory
training framework (commit pin in `envs/sft-env.pip.txt`); no source
modification is needed because special tokens (`<think>` / `</think>`)
and Mtag fine-grained-label fields are configured via tokenizer / dataset
settings rather than through code patches.

All commands assume the **`sft-env`** conda environment.

## Quickstart

LLaMA-Factory expects the launcher's working directory to provide
`src/`, `examples/`, and `data/`. We satisfy that by symlinking the
upstream `src/` into this directory and treating **this `sft/` dir as
`${PROJECT_ROOT}`**:

```bash
# 1. Install upstream LLaMA-Factory (see envs/README.md for the commit pin)
git clone https://github.com/hiyouga/LLaMA-Factory.git ~/LLaMA-Factory
cd ~/LLaMA-Factory && git checkout fef86fa7fe95bd4ea1cc168d91ac4f8f21b870b8 && pip install --no-deps -e .
# (--no-deps because envs/sft-env.pip.txt has already pinned every transitive
#  dep at the exact versions used in the paper; letting pip re-resolve here
#  can pull in incompatible newer wheels.)

# 2. Wire it into this directory (creates sft/src -> LLaMA-Factory/src)
cd <this_repo>/sft
LLAMAFACTORY_REPO=~/LLaMA-Factory bash setup.sh

# 3. Drop your training jsonl into ./data/
#    (data/dataset_info.json already lists every dataset name used by the yamls;
#     edit it if your jsonl files live elsewhere, or set DATA_DIR to that path).
ls data/dataset_info.json
cp /path/to/new_train_think.json data/
# ...etc

# 4. Set environment + run
export PROJECT_ROOT=$(pwd)
export DATA_DIR=$PROJECT_ROOT/data
export MODEL_DIR=/your/hf_models       # contains Qwen3-8B/, Qwen2.5-14B/, ...
export CKPT_DIR=/your/sft_ckpts        # output_dir parent
export EVAL_DIR=$PROJECT_ROOT/../evaluation
export LOG_DIR=$PROJECT_ROOT/logs
export CONDA_PREFIX=$(conda info --base)
export SFT_ENV=$CONDA_PREFIX/envs/sft-env
export SFT_ENV_BIN=$SFT_ENV/bin
conda activate sft-env

bash launch/acc_train.sh         # single-node, 8B
# bash launch/acc_train_multinode.sh   # 32B, see header for IP args
# bash launch/run_scaling_machine1.sh  # data-scaling Fig 1 / Fig 4
```

Every yaml under `examples/` declares `dataset_dir: ${DATA_DIR}`,
`model_name_or_path: ${MODEL_DIR}/...`, `output_dir: ${CKPT_DIR}/...`
explicitly so the launchers do **not** rely on cwd defaults; you can
keep training data anywhere by re-pointing `DATA_DIR`.

> **How `${VAR}` placeholders are resolved.** LLaMA-Factory's argument
> parser does **not** expand environment variables inside yaml values, so
> every launcher under `launch/` runs the small helper
> `launch/_render_yaml.sh` first. The helper reads the source yaml,
> substitutes a whitelist of variables (`${MODEL_DIR}`, `${CKPT_DIR}`,
> `${DATA_DIR}`, `${PROJECT_ROOT}`, `${EVAL_DIR}`, `${LOG_DIR}`,
> `${SFT_ENV}`, `${SFT_ENV_BIN}`, `${CONDA_PREFIX}`) with the values
> exported in the calling shell, drops the rendered file under
> `${LOG_DIR}/_rendered_yaml/`, and feeds **that** rendered path to
> `src/train.py`. If a placeholder is left unresolved (e.g. you forgot
> to `export DATA_DIR`), the helper exits with a clear error rather
> than passing a half-rendered yaml downstream.
>
> Practical implication: **export every variable in the table below
> before invoking any `launch/*.sh`** — the launchers don't set
> defaults. Adding a new placeholder to a yaml means adding it to the
> whitelist at the top of `launch/_render_yaml.sh`.

## Layout

```
sft/
├── README.md                       (this file)
├── data/
│   └── dataset_info.json           # subset; copy into LLaMA-Factory's data/ at training time
├── data_construction/              # standalone scripts that build training jsonl
│   ├── get_cot_input_data.py       # Decouple stage-2 data: pull <think> from output into input
│   ├── get_scaling_data.py         # Fig 1 / Fig 4 data scaling: 10k/100k/200k subsets + nothink twins
│   ├── get_mix_data.py             # mixed-supervision sampling helper
│   └── merge_infer_input.py        # merge stage-1 think output back onto stage-2 inputs at inference time
├── examples/
│   ├── accelerate/                 # accelerate launch configs (single + multi node ZeRO-3)
│   ├── deepspeed/                  # deepspeed configs referenced by the accelerate ones
│   ├── train_full/                 # Table 1 main grid (Qwen2.5 7/14/32B + Qwen3 0.6/8/14/32B)
│   │   └── think_input/            # Decouple stage 1 (`*_thinkonly`) and stage 2 (`*_thinkinput`)
│   └── train_multi/
│       ├── gemini-30wmore/         # Table 1 Gem-CoT column (~350K Gemini-3-Pro rationales)
│       ├── 30w-multitag-think/     # Table 2 Mtag-CoT (Qwen3 0.6/8/14B)
│       ├── 30w-multitag-nothink/   # Table 2 Mtag-noCoT
│       └── scaling/                # Fig 1 + Fig 4 data scaling (Qwen2.5 7/14B, Qwen3 8/14B × 10k/100k/200k × {cot, nocot})
└── launch/                         # shell drivers
    ├── _render_yaml.sh             # helper: envsubst the ${VAR} placeholders inside a yaml
    ├── acc_train.sh                # single-node SFT (one yaml at a time)
    ├── acc_train_gemini.sh         # convenience wrapper for the Gem column
    ├── acc_train_multinode.sh      # 2-node ZeRO-3
    ├── acc_train_multinode_4.sh    # 4-node ZeRO-3 (32B Mtag, full-grid 32B SFT)
    ├── acc_train_think_multi.sh    # multi-node CoT
    ├── acc_train_nothink_multi.sh  # multi-node noCoT
    ├── run_scaling_machine{1..4}.sh# Fig 1 / Fig 4: each machine fans out 6 of the 24 scaling yamls
    └── run_tf2_pipeline_{0.6B,8B,14B,32B}.sh  # end-to-end Decouple pipeline (train s1 → train s2 → infer s1 think → eval s2)
```

## Placeholder convention

Every yaml / shell uses these environment variables; set them once for
your machine and the recipes work unchanged:

| Variable        | Meaning                                                        | Example                                          |
| --------------- | -------------------------------------------------------------- | ------------------------------------------------ |
| `${PROJECT_ROOT}` | LLaMA-Factory checkout where you ran `pip install -e .`        | `~/LLaMA-Factory`                                |
| `${MODEL_DIR}`    | parent of the base HuggingFace model snapshots                 | `~/hf_models`  → contains `Qwen3-8B/`, `Qwen2.5-14B/`, ... |
| `${CKPT_DIR}`     | parent of all training output checkpoints                      | `~/sft_ckpts`  → e.g. `qwen3-8b/full/sft-new-think/` |
| `${DATA_DIR}`     | LLaMA-Factory `data/` directory (where `dataset_info.json` lives) | `~/LLaMA-Factory/data`                           |
| `${EVAL_DIR}`     | the `evaluation/` directory in this release                    | `~/beyond-polarization-code/evaluation`          |
| `${LOG_DIR}`      | training / evaluation log root                                 | `~/sft_logs`                                     |
| `${SFT_ENV}`      | conda env path for `sft-env`                                   | `~/miniconda3/envs/sft-env`                      |
| `${SFT_ENV_BIN}`  | `${SFT_ENV}/bin`                                               | `~/miniconda3/envs/sft-env/bin`                  |
| `${CONDA_PREFIX}` | conda installation root                                        | `~/miniconda3`                                   |

For multi-node runs, `<MASTER_NODE_IP>` (head node) is passed in as the
first script argument, and worker IPs follow.

## Paper → recipe mapping

| Paper experiment                                     | YAML(s)                                                                                          | Launcher                                                            |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| Table 1, SFT noCoT (all sizes)                        | `examples/train_full/{qwen2.5,qwen3}_full_sft_*_new_nothink*.yaml`                                | `launch/acc_train.sh` (≤14B single-node) or `acc_train_multinode*.sh` (32B; both Qwen2.5 and Qwen3 32B were trained multi-node, the `_multi` suffix on Qwen3 is just a naming choice) |
| Table 1, SFT DS-CoT (all sizes)                       | `examples/train_full/{qwen2.5,qwen3}_full_sft_*_new_think*.yaml`                                  | same                                                                |
| Table 1, SFT Gem-CoT (all sizes)                      | `examples/train_multi/gemini-30wmore/*.yaml` (8B/14B/32B/Qwen2.5) + `examples/train_full/qwen3_full_sft_0.6B_new_think_gemini30wmore.yaml` | `launch/acc_train_gemini.sh`                                        |
| Fig 1 / Fig 4 data scaling                            | `examples/train_multi/scaling/*.yaml` (24 files)                                                  | `launch/run_scaling_machine{1..4}.sh`                               |
| Table 2 Mtag-CoT  (Qwen3 0.6/8/14B)                   | `examples/train_multi/30w-multitag-think/qwen3_*_think_moretag_notoken.yaml`                      | `launch/acc_train_think_multi.sh`                                   |
| Table 2 Mtag-noCoT (Qwen3 0.6/8/14B)                  | `examples/train_multi/30w-multitag-nothink/qwen3_*_nothink_moretag_notoken.yaml`                  | `launch/acc_train_nothink_multi.sh`                                 |
| Table 2 +Decouple stage 1 (rationale generator)       | `examples/train_full/think_input/qwen3_full_sft_*_new_thinkonly.yaml`                             | trained with `acc_train*.sh` like the rest of SFT                   |
| Table 2 +Decouple stage 2 (cascaded scorer)           | `examples/train_full/think_input/qwen3_full_sft_*_new_thinkinput.yaml`                            | trained with `acc_train*.sh`; loads stage-1 ckpt as initial weights |

## Hyper-parameters (matches the paper's Implementation Details)

All YAMLs share:

* full-parameter fine-tuning, bf16
* learning rate `1.0e-5`, cosine schedule, warmup ratio `0.05`
* `num_train_epochs: 1.0`
* `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 32`
  (effective batch ≈ 256 with 8 GPUs; the multi-node yamls keep the same
  effective batch by adjusting `gradient_accumulation_steps`)
* `cutoff_len: 2500–4096` depending on benchmark; 4096 is used for the
  long-context Mtag and Decouple variants
* `resize_vocab: true` for Qwen2.5 (extends the tokenizer with
  `<think>` / `</think>` special tokens)

## Data construction step-by-step

Before any training, prepare the jsonl files referenced by
`data/dataset_info.json`:

1. **Stage I & Mtag** — `r1_think_new`, `r1_nothink_new`,
   `r1_think_gemini_30w_more`, `r1_think_gemini_30w_moretag`,
   `r1_nothink_gemini_30w_moretag` come from the Rank1 MS MARCO
   training set after distillation; details in `data_construction/`
   and the appendix prompt templates.
2. **Decouple** — `r1_thinkonly_new` and `r1_thinkinput_new` are
   produced by `get_cot_input_data.py` from `new_train_think.json`:
   the script splits each example so that stage 1 outputs only the
   `<think>...</think>` block and stage 2 outputs only `Answer: …`
   given the rationale appended to its input.
3. **Data scaling** — `scaling_*_{cot,nocot}` are produced by
   `get_scaling_data.py`, which deterministically samples 10k/100k/200k
   subsets from `new_train_think.json` and emits paired `nothink`
   versions with empty `<think></think>` blocks.

## Decouple cascade end-to-end

The Decouple experiment has four stages and three of them reuse the
same launchers as the rest of SFT:

```
Stage 1 — train thinkonly (rationale generator)
   acc_train*.sh + examples/train_full/think_input/qwen3_full_sft_<SIZE>_new_thinkonly.yaml
        loads:  ${MODEL_DIR}/Qwen3-<SIZE>
        writes: ${CKPT_DIR}/qwen3-<size>/full/sft-thinkonly

Stage 2 — train thinkinput (cascaded scorer)
   acc_train*.sh + examples/train_full/think_input/qwen3_full_sft_<SIZE>_new_thinkinput.yaml
        loads:  ${CKPT_DIR}/qwen3-<size>/full/sft-thinkonly        ← stage-1 ckpt is the init
        writes: ${CKPT_DIR}/qwen3-<size>/full/sft-thinkinput

Stage 3 — generate <think> on the eval set with stage-1 ckpt
Stage 4 — score with stage-2 ckpt on the rationale-augmented inputs
   bash launch/run_<SIZE>_thinkinput_pipeline.sh   (only the 14B and 32B drivers
                                                    are shipped; the same shell
                                                    works for 0.6B/8B by editing
                                                    the model size + yaml paths)
```

The Stage 1/2 blocks inside `run_<SIZE>_thinkinput_pipeline.sh` are
commented out on purpose — training is driven by the same `acc_train*.sh`
launchers used elsewhere, and the pipeline script only orchestrates
inference + rationale merging + the final NDCG@10 evaluation.
