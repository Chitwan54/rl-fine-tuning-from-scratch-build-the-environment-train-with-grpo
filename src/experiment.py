"""Base-policy construction, GRPO runs, and the strict vs. fail-open experiment."""

import copy
import random

import torch

from .env import task_split
from .evaluate import evaluate
from .grpo import train_grpo
from .policy import Policy, make_generator
from .sft import make_demos, pretrain

DEFAULT_CFG = dict(batch=16, group=8, lr=3e-4, beta=0.02, clip_eps=0.2, normalize_std=True, epochs=1)


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_base(seed=0, sft_steps=600, n_draws=4000, n_held=200, device=None):
    device = device or default_device()
    rng = random.Random(seed)
    train, held = task_split(rng, n_draws, n_held, lo=1, hi=9, max_target=999)
    demos = make_demos(rng, train)

    torch.manual_seed(seed)
    policy = Policy().to(device)
    loss = pretrain(policy, demos, sft_steps, seed=seed)
    return {"policy": policy, "train": train, "held": held, "sft_loss": loss}


def run_grpo(base, steps, cfg, seed=0, strict=True):
    policy = copy.deepcopy(base["policy"])
    ref = copy.deepcopy(base["policy"])
    history = train_grpo(policy, ref, base["train"], steps, cfg, seed, strict)
    return {"policy": policy, "ref": ref, "history": history}


def rlvr_experiment(seed=0, sft_steps=600, rl_steps=300, hack_steps=50, cfg=None, k=8, window=50):
    if cfg is None:
        cfg = dict(DEFAULT_CFG)

    base = build_base(seed, sft_steps)
    device = next(base["policy"].parameters()).device

    generator = make_generator(seed, device)
    base_eval = evaluate(base["policy"], base["held"], k, generator)

    generator = make_generator(seed, device)
    strict = run_grpo(base, rl_steps, cfg, seed, strict=True)
    strict_eval = evaluate(strict["policy"], base["held"], k, generator)

    generator = make_generator(seed, device)
    hack = run_grpo(base, hack_steps, cfg, seed, strict=False)
    hack_eval = evaluate(hack["policy"], base["held"], k, generator)

    curve = []
    history = strict["history"]
    for start in range(0, len(history), window):
        window_rows = history[start : start + window]
        curve.append({
            "step": start + len(window_rows),
            "reward": sum(row["reward"] for row in window_rows) / len(window_rows),
            "kl": sum(row["kl"] for row in window_rows) / len(window_rows),
        })

    return {
        "base": {"sft_loss": base["sft_loss"], "eval": base_eval},
        "strict": {"history": strict["history"], "eval": strict_eval, "curve": curve},
        "hack": {"history": hack["history"], "eval": hack_eval},
        "cfg": cfg,
        "n_train": len(base["train"]),
        "n_held": len(base["held"]),
        "device": str(device),
    }
