"""Solver demonstrations and supervised warm-start of the policy."""

import random

import torch

from .env import solve
from .policy import completion_logprobs
from .tokens import EOS, TOK, encode_task


def make_demos(rng, tasks):
    demos = []
    for nums, target in tasks:
        solution = rng.choice(solve(nums, target))
        prompt = encode_task(nums, target)
        completion = [TOK[tok] for tok in solution] + [EOS]
        demos.append((prompt, completion))
    return demos


def sft_loss(policy, batch):
    device = next(policy.parameters()).device
    seqs = torch.tensor([prompt + completion for prompt, completion in batch], dtype=torch.long, device=device)
    return -completion_logprobs(policy, seqs).mean()


def pretrain(policy, demos, steps, batch_size=64, lr=1e-3, seed=0):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    batch_size = min(batch_size, len(demos))
    policy.train()

    loss = None
    for _ in range(steps):
        batch = rng.sample(demos, batch_size)
        loss = sft_loss(policy, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.item()) if loss is not None else 0.0
