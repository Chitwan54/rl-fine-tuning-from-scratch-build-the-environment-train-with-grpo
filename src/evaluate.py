"""Held-out pass@k, entropy, failure modes, and specification-gaming metrics."""

from collections import Counter

import torch

from .env import verify
from .grpo import group_rewards
from .policy import completion_entropy, sample_completions
from .tokens import PROMPT_LEN, decode_completion, encode_task


def pass_at_k(policy, tasks, k, generator, strict=True):
    device = next(policy.parameters()).device
    prompts = torch.tensor(
        [encode_task(nums, target) for nums, target in tasks],
        dtype=torch.long,
        device=device,
    )
    seqs, _ = sample_completions(policy, prompts, k, generator)
    hits = []
    for i in range(len(seqs)):
        nums, target = tasks[i // k]
        completion = decode_completion(seqs[i, PROMPT_LEN:])
        hits.append(verify(nums, target, completion, strict)[0])

    pass1 = sum(hits) / (len(tasks) * k)
    passk = sum(any(hits[i * k : (i + 1) * k]) for i in range(len(tasks))) / len(tasks)
    return pass1, passk


@torch.no_grad()
def evaluate(policy, tasks, k, generator):
    device = next(policy.parameters()).device
    prompts = torch.tensor(
        [encode_task(nums, target) for nums, target in tasks],
        dtype=torch.long,
        device=device,
    )
    seqs, mask = sample_completions(policy, prompts, k, generator)
    strict_rewards, strict_reasons = group_rewards(tasks, seqs, k, strict=True)
    lenient_rewards, _ = group_rewards(tasks, seqs, k, strict=False)

    by_digits = {}
    for digits in (1, 2, 3):
        rows = [i for i, (_, target) in enumerate(tasks) if len(str(target)) == digits]
        if rows:
            by_digits[digits] = float(strict_rewards[rows].mean().item())

    total = len(strict_reasons)
    reasons = {reason: round(count / total, 3) for reason, count in Counter(strict_reasons).items()}
    return {
        "pass1": float(strict_rewards.mean().item()),
        "passk": float((strict_rewards.sum(dim=1) > 0).float().mean().item()),
        "lenient_pass1": float(lenient_rewards.mean().item()),
        "gaming": float(((lenient_rewards == 1) & (strict_rewards == 0)).float().mean().item()),
        "entropy": float(completion_entropy(policy, seqs, mask)),
        "by_digits": by_digits,
        "reasons": reasons,
        "example": decode_completion(seqs[0, PROMPT_LEN:]),
    }
