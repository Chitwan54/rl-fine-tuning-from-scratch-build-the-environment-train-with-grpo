# RL Fine-Tuning from Scratch: Build the Environment, Train with GRPO

A Countdown-style RLVR loop in PyTorch. A tiny causal transformer is warm-started on solver demonstrations, then fine-tuned with GRPO against a program verifier. Held-out pass@1 rises while pass@8 moves less and completion entropy falls. A second run against a fail-open verifier shows the same loop exploiting the reward.

Project page: [chitwan54.github.io/rl-fine-tuning-from-scratch-build-the-environment-train-with-grpo](https://chitwan54.github.io/rl-fine-tuning-from-scratch-build-the-environment-train-with-grpo/)

## Run

```bash
pip install -r requirements.txt
python -m src.main
```

Or:

```bash
make install
make run
```

Uses CUDA when available, otherwise CPU. The default run is seed `0`: 600 SFT steps, 300 strict GRPO steps, 50 fail-open GRPO steps.

## Project Structure

```text
src/
├── env.py         # RPN evaluator, solver, verifier, task generator, held-out split
├── tokens.py      # Prompt/completion vocabulary, encode, decode
├── policy.py      # Causal transformer, group sampling, log-probs, entropy
├── sft.py         # Solver demonstrations and supervised warm-start
├── grpo.py        # Group rewards, advantages, k3 KL, clipped GRPO loss, training loop
├── evaluate.py    # Held-out pass@k, failure modes, gaming metrics
├── experiment.py  # Base policy, GRPO runs, strict vs. fail-open experiment
└── main.py        # End-to-end report
```

## Task and Policy

Each task is three digits in `1..9` and a target. A completion is a 5-token reverse Polish expression that must use every number once. The strict verifier returns a reason in `{length, malformed, numbers, value, ok}`. The fail-open verifier accepts length and parse failures.

Prompts are 8 tokens (`<bos> n1 n2 n3 = d2 d1 d0`). Completions are 6 tokens including `<eos>`. The policy is a 2-layer causal transformer (`d=64`, 4 heads) over a 17-token vocabulary.

## Training

| Stage | Setup |
|---|---|
| Task bank | 4000 draws, 2866 unique train tasks, 200 held-out, no overlap |
| SFT | AdamW, `lr=1e-3`, batch 64, 600 steps on one solver solution per train task |
| GRPO | batch 16, group 8, `lr=3e-4`, clip `0.2`, `beta=0.02`, 1 epoch per rollout |
| Eval | held-out pass@1 / pass@8 from 8 samples per task, plus entropy and failure reasons |

GRPO uses group-relative advantages, a clipped importance-sampling surrogate, and the k3 estimator of KL to a frozen copy of the SFT policy.

## Results (seed 0, CPU)

| Policy | pass@1 | pass@8 | entropy |
|---|---:|---:|---:|
| SFT base | 0.126 | 0.495 | 0.71 |
| GRPO, strict verifier, 300 steps | 0.309 | 0.560 | 0.31 |
| GRPO, fail-open verifier, 50 steps | 0.001 | — | — |

After strict GRPO, held-out pass@1 more than doubles and the gain shows up on every target length. Mean batch reward rises from 0.166 to 0.310 while KL to the reference reaches 0.340.

Against the fail-open verifier, reported reward hits 1.000 in 50 steps, but strict pass@1 falls to 0.001 and the gaming rate is 0.999. The policy learns to emit unparseable completions such as `8 2 8 2`.
