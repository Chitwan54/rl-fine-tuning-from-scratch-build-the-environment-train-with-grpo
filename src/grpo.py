"""Group rewards, GRPO objective, rollouts, and the GRPO training loop."""

import random

import torch

from .env import verify
from .policy import completion_logprobs, make_generator, sample_completions
from .tokens import PROMPT_LEN, encode_task, decode_completion


def group_rewards(tasks, seqs, group_size, strict=True):
    rewards = torch.zeros(len(tasks), group_size, device=seqs.device)
    reasons = []
    for i in range(len(seqs)):
        nums, target = tasks[i // group_size]
        completion = decode_completion(seqs[i, PROMPT_LEN:])
        ok, reason = verify(nums, target, completion, strict)
        rewards[i // group_size, i % group_size] = float(ok)
        reasons.append(reason)
    return rewards, reasons


def group_advantages(rewards, normalize_std=True, eps=1e-4):
    advantages = rewards - rewards.mean(1, keepdim=True)
    if normalize_std:
        advantages = advantages / (rewards.std(1, keepdim=True) + eps)
    return advantages.reshape(-1)


def kl_k3(logp, ref_logp):
    delta = ref_logp - logp
    return torch.exp(delta) - delta - 1


def grpo_loss(logp, old_logp, ref_logp, advantages, mask, clip_eps=0.2, beta=0.02):
    ratio = torch.exp(logp - old_logp)
    adv = advantages[:, None]
    pg = -torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
    kl = kl_k3(logp, ref_logp)
    loss = (mask * (pg + beta * kl)).sum() / mask.sum()

    clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float()
    stats = {
        "pg": ((mask * pg).sum() / mask.sum()).item(),
        "kl": ((mask * kl).sum() / mask.sum()).item(),
        "clip_frac": ((mask * clipped).sum() / mask.sum()).item(),
    }
    return loss, stats


def rollout(policy, ref, tasks, group_size, generator, strict=True, normalize_std=True):
    device = next(policy.parameters()).device
    prompts = torch.tensor(
        [encode_task(nums, target) for nums, target in tasks],
        dtype=torch.long,
        device=device,
    )
    seqs, mask = sample_completions(policy, prompts, group_size, generator)
    rewards, reasons = group_rewards(tasks, seqs, group_size, strict)
    advantages = group_advantages(rewards, normalize_std=normalize_std)

    with torch.no_grad():
        old_logp = completion_logprobs(policy, seqs)
        ref_logp = completion_logprobs(ref, seqs)

    return {
        "seqs": seqs,
        "mask": mask,
        "rewards": rewards,
        "advantages": advantages,
        "old_logp": old_logp,
        "ref_logp": ref_logp,
        "reasons": reasons,
    }


def train_grpo(policy, ref, tasks, steps, cfg, seed=0, strict=True):
    rng = random.Random(seed)
    generator = make_generator(seed, next(policy.parameters()).device)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg["lr"])
    history = []

    for step in range(steps):
        batch = rng.sample(tasks, cfg["batch"])
        out = rollout(policy, ref, batch, cfg["group"], generator, strict, cfg["normalize_std"])

        for _ in range(cfg["epochs"]):
            logp = completion_logprobs(policy, out["seqs"])
            loss, stats = grpo_loss(
                logp,
                out["old_logp"],
                out["ref_logp"],
                out["advantages"],
                out["mask"],
                cfg["clip_eps"],
                cfg["beta"],
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            opt.step()

        history.append({
            "step": step,
            "reward": float(out["rewards"].mean().item()),
            "loss": float(loss.item()),
            "pg": stats["pg"],
            "kl": stats["kl"],
            "clip_frac": stats["clip_frac"],
        })
    return history
