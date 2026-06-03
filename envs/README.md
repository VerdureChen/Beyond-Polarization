# Environments

This project deliberately uses **three separate conda environments** because
the core libraries (PyTorch / vLLM / transformers / Python) used by the SFT,
RL, and inference stacks are not co-installable in a single environment.

| Stage of the paper                                       | Env name   | Files                              |
| -------------------------------------------------------- | ---------- | ---------------------------------- |
| Stage I & II (SFT, Mtag, Decouple two-stage cascade)     | `sft-env`  | `sft-env.yml`, `sft-env.pip.txt`   |
| Stage II reinforcement-learning alignment (GRPO)         | `rl-env`   | `rl-env.yml`,  `rl-env.pip.txt`    |
| Inference + NDCG@10 evaluation on TREC-DL / BRIGHT       | `eval-env` | `eval-env.yml`, `eval-env.pip.txt` |

Key version pins (full list in the corresponding `*.pip.txt`):

| Env       | Python | torch | transformers | vLLM      | Other                                  |
| --------- | ------ | ----- | ------------ | --------- | -------------------------------------- |
| sft-env   | 3.10   | 2.9.1 | 4.57.1       | —         | deepspeed 0.18.3                       |
| rl-env    | 3.12   | 2.8.0 | 4.56.1       | 0.11.0    | verl 0.7.0.dev0 (editable), ray 2.52.1 |
| eval-env  | 3.10   | 2.7.1 | 4.57.1       | 0.10.1.1  | openai 2.9.0, pytrec_eval              |

## Recreating the environments

```bash
conda env create -f envs/sft-env.yml   -n sft-env
conda env create -f envs/rl-env.yml    -n rl-env
conda env create -f envs/eval-env.yml  -n eval-env
```

If `conda env create` fails because of platform / CUDA differences, fall back
to a clean conda env plus `pip install -r`. Pass `--no-deps` because the
`*.pip.txt` files are full `pip freeze` snapshots: they already pin every
transitive dep, and pip's resolver (correctly) flags a couple of internal
conflicts in those snapshots (e.g. `numpy==2.1.0` vs the `trl 0.9.6` declared
constraint of `numpy<2.0`). `--no-deps` skips the resolver and just installs
the exact pinned versions, which is what was used in the paper:

```bash
conda create -n sft-env  python=3.10 -y && conda activate sft-env  && pip install --no-deps -r envs/sft-env.pip.txt
conda create -n rl-env   python=3.12 -y && conda activate rl-env   && pip install --no-deps -r envs/rl-env.pip.txt
conda create -n eval-env python=3.10 -y && conda activate eval-env && pip install --no-deps -r envs/eval-env.pip.txt
```

## Editable installs (sft-env and rl-env)

Two of the three environments depend on **editable installs of upstream
frameworks**. No source modification is required for either; only an
upstream `git checkout` + `pip install -e .` is needed.

* **sft-env** uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
  at commit `fef86fa7fe95bd4ea1cc168d91ac4f8f21b870b8`. Special tokens
  (e.g. `<think>` for the Qwen2.5 series) are configured via the training
  yaml, not via source patches.
* **rl-env** uses [verl](https://github.com/volcengine/verl) at commit
  `0102d04e06662c769b7d3233c02475f60d6fc430`. The custom GRPO reward used
  in Stage II is provided as `rl_grpo/rewards/think_answer_reward.py` in
  this repo and is loaded by verl via `custom_reward_function.path` in
  the training config.

After creating the env from the yml/pip file, run:

```bash
# LLaMA-Factory (SFT)
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
git checkout fef86fa7fe95bd4ea1cc168d91ac4f8f21b870b8
pip install -e .

# verl (GRPO)
git clone https://github.com/volcengine/verl.git
cd verl
git checkout 0102d04e06662c769b7d3233c02475f60d6fc430
pip install -r requirements.txt
pip install -e .
```

## Stage → environment mapping (for reproduction)

| Section in paper                | Command runs in… |
| ------------------------------- | ---------------- |
| §3.1 Robustness to scaling (SFT models, all data scales) | `sft-env`  |
| §4 Reinforcement Learning Alignment (GRPO)               | `rl-env`   |
| §4 Fine-Grained Supervision (Mtag-noCoT / Mtag-CoT SFT)  | `sft-env`  |
| §4 Architectural Decoupling (thinkonly + thinkinput SFT) | `sft-env`  |
| All NDCG@10 evaluations on TREC DL19/20 and BRIGHT       | `eval-env` |
