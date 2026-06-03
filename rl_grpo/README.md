# Reinforcement Learning Alignment (Stage II GRPO)

This directory implements §4 "Reinforcement Learning Alignment" of the
paper. We start from one of the SFT-CoT checkpoints produced under
`sft/` and run GRPO with a binary correctness reward to test whether
aligning the classification boundary closes the NDCG@10 gap to Direct
Scoring.

The training framework is upstream **verl**
(`envs/rl-env.pip.txt` for the commit pin); no source patch is needed.
The custom reward is loaded by verl via
`custom_reward_function.path=${REWARD_FN}`.

All commands assume the **`rl-env`** conda environment.

## Layout

```
rl_grpo/
├── README.md                       (this file)
├── rewards/
│   └── think_answer_reward.py      # paper Eq.(1): R = 1[valid] * (alpha*think + beta*fmt + gamma*match)
├── data/
│   ├── rl_6w_sft0.6B_{train,val}.parquet   # +GRPO 0.6B training input  (60 K)
│   ├── rl_3w_sft8B_{train,val}.parquet     # +GRPO 8B  training input  (30 K)
│   ├── rl_3w_sft14B_{train,val}.parquet    # +GRPO 14B training input  (30 K)
│   └── rl_3w_sft32B_{train,val}.parquet    # +GRPO 32B training input  (30 K)
├── scripts/
│   ├── 01_preprocess_to_parquet.py # convert filter output JSON → parquet
│   ├── filter/                     # paper §4 sampling filter
│   │   ├── filter_binary.py        # call vLLM 8 times, keep examples solved 2-6 of 8
│   │   └── filter_bi.sh
│   └── rl_pipeline/                # 6-stage end-to-end pipeline
│       ├── run_all.sh              # SIZE=14B bash run_all.sh
│       ├── config.sh               # parameterized by SIZE; sourced by every step
│       ├── step1_filter.sh             # single-node filter
│       ├── step1_filter_distributed.sh # multi-node filter
│       ├── step1_filter_worker.py      # one-node worker for the distributed filter
│       ├── step2_to_parquet.sh         # filter.json → parquet
│       ├── step3_start_cluster.sh      # set up Ray cluster across NUM_NODES
│       ├── step4_train.sh              # submit GRPO ray job (verl)
│       ├── step5_merge.sh              # merge FSDP shards → HuggingFace ckpt
│       └── step6_eval.sh               # call back into evaluation/ for NDCG@10
├── merge_fsdp.sh                   # standalone FSDP→HF helper
└── tensorboard.sh                  # convenience tensorboard launcher
```

## Placeholder convention

Set these env vars once for your machine; all scripts read from them:

| Variable             | Meaning                                                           | Example                                  |
| -------------------- | ----------------------------------------------------------------- | ---------------------------------------- |
| `${PROJECT_ROOT}`    | this directory (`rl_grpo/`)                                       | `~/beyond-polarization-code/rl_grpo`     |
| `${SFT_CKPT_DIR}`    | parent of the SFT ckpts produced by `sft/`                        | `~/sft_ckpts`                            |
| `${SFT_DATA_DIR}`    | `sft/data/` (raw `new_train_think.json` lives here)               | `~/beyond-polarization-code/sft/data`    |
| `${GRPO_CKPT_DIR}`   | parent for GRPO output ckpts                                      | `~/grpo_ckpts`                           |
| `${GRPO_ROLLOUT_DIR}`| (optional) save rollouts during training                          | `~/grpo_rollouts`                        |
| `${EVAL_DIR}`        | the `evaluation/` directory in this release                       | `~/beyond-polarization-code/evaluation`  |
| `${EVAL_RESULTS_DIR}`| where step6 writes per-task scored jsonl                          | `${EVAL_DIR}/main_result`                |
| `${SFT_PROJECT_ROOT}`| the `sft/` directory in this release (used by step6 eval helper)  | `~/beyond-polarization-code/sft`         |
| `${SFT_ENV} / ${RL_ENV} / ${EVAL_ENV}` | conda env paths for each phase                       | `~/miniconda3/envs/sft-env`, ...         |
| `${CONDA_PREFIX}`    | conda installation root                                           | `~/miniconda3`                           |
| `<HEAD_NODE_IP>` / `<WORKER_IP_*>` | replace inline in `scripts/rl_pipeline/config.sh`   | e.g. `10.0.0.10` / `10.0.0.11`           |

The `SIZE` variable selects which Qwen3 model to GRPO-train; supported
values: `0.6B`, `8B`, `14B`, `32B`. The `config.sh` script branches on
`$SIZE` to pick the right ckpt path, parquet tag (`rl_6w_sft0.6B` for
0.6B, `rl_3w_sft<size>` for the rest), per-size TP / micro-batch
defaults, and an opinionated `NUM_NODES` default.

## Running the pipeline (end-to-end)

```bash
# 0. Prerequisite: a fully-trained SFT-CoT ckpt under
#    ${SFT_CKPT_DIR}/qwen3-<size>/full/sft-new-think  (produced by sft/).

# 1. Activate the RL conda env (built per envs/README.md).
conda activate rl-env

# 2. Set environment.
export PROJECT_ROOT=$(pwd)/rl_grpo
export SFT_CKPT_DIR=~/sft_ckpts
export SFT_DATA_DIR=~/beyond-polarization-code/sft/data
export GRPO_CKPT_DIR=~/grpo_ckpts
export GRPO_ROLLOUT_DIR=~/grpo_rollouts
export EVAL_DIR=~/beyond-polarization-code/evaluation
export SFT_PROJECT_ROOT=~/beyond-polarization-code/sft

# 3. Edit cluster topology (HEAD_NODE_IP, WORKER_IPS) inline in:
#    scripts/rl_pipeline/config.sh

# 4. Run the full pipeline for one size (steps 1-6):
SIZE=14B bash scripts/rl_pipeline/run_all.sh

#    Or skip the filter step and reuse the precomputed parquet shipped under data/:
SIZE=14B bash scripts/rl_pipeline/run_all.sh --from 3
```

## Reward function (paper §4 Eq. (1))

```python
# rewards/think_answer_reward.py — verbatim, no source patch.
W_THINK_FORMAT  = 0.1   # alpha:  paired <think>...</think> present
W_ANSWER_FORMAT = 0.1   # beta :  "Answer: true|false" line well-formed
W_ANSWER_MATCH  = 0.80  # gamma:  parsed answer matches the gold binary label
# valid output  = (think_block_ok and answer_format_ok)
# R(y, g)       = 1[valid] * (alpha * 1[think] + beta * 1[fmt] + gamma * 1[match])
```

The format gating (`<think>...</think>` followed by `Answer: …` on a
new line) is enforced strictly: any structural defect zeroes the reward
even before the classification term is computed. This matches the
paper's reward design and is what verl loads at training time via
`custom_reward_function.path`.

## Paper → recipe mapping

| Paper experiment              | Pipeline command                                | Initial ckpt                                        |
| ----------------------------- | ----------------------------------------------- | --------------------------------------------------- |
| Table 2 +GRPO, Qwen3-0.6B     | `SIZE=0.6B bash scripts/rl_pipeline/run_all.sh` | `${SFT_CKPT_DIR}/qwen3-0.6b/full/sft-new-think`     |
| Table 2 +GRPO, Qwen3-8B       | `SIZE=8B bash scripts/rl_pipeline/run_all.sh`   | `${SFT_CKPT_DIR}/qwen3-8b/full/sft-new-think`       |
| Table 2 +GRPO, Qwen3-14B      | `SIZE=14B bash scripts/rl_pipeline/run_all.sh`  | `${SFT_CKPT_DIR}/qwen3-14b/full/sft-new-think`      |
| Fig 3 grpo_cls 32B            | `SIZE=32B bash scripts/rl_pipeline/run_all.sh`  | `${SFT_CKPT_DIR}/qwen3-32b/full/sft-new-think`      |

Step 6 of the pipeline calls back into the evaluation scripts under
`evaluation/scripts/run_eval_think.sh` to produce the post-GRPO NDCG@10
numbers; the +GRPO row of Table 2 is the value reported by step 6 on
the merged HuggingFace ckpt.
