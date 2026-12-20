"""
RL Fine-Tuning from Scratch: Build the Environment, Train with GRPO

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - eval_rpn
OPS = ["+", "-", "*"]

def eval_rpn(tokens):
    if not tokens:
        return None
    stack = []

    for token in tokens:
        if len(token) == 1 and "0" <= token <= "9":
            stack.append(int(token))
        elif token in OPS:
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            if token == "+":
                stack.append(a + b)
            elif token == "-":
                stack.append(a - b)
            else:
                stack.append(a * b)
        else:
            return None

    return stack[0] if len(stack) == 1 else None

# Step 2 - solve
import itertools


def candidates(nums):
    # TODO: all 108 postfix token lists over the three numbers and two operators
    perm = itertools.permutations(nums)
    output = []
    for a, b, c in perm:
        sa, sb, sc = str(a), str(b), str(c)
        for op1 in OPS:
            for op2 in OPS:
                output.append([sa, sb, op1, sc, op2])
                output.append([sa, sb, sc, op1, op2])
    return output


def solve(nums, target):
    # TODO: distinct candidates whose value equals target, in order
    seen = set()
    cand = candidates(nums)
    output = []

    for c in cand:
        c = tuple(c)
        if c not in seen and eval_rpn(c) == target:
            output.append(list(c))
            seen.add(c)
    return output

# Step 3 - verify
def verify(nums, target, tokens, strict=True):
    # TODO: return (correct, reason) with reason in length/malformed/numbers/value/ok
    if len(tokens) != 5:
        if strict:
            return (False, "length")
        else:
            return (True, "fail-open")
    val = eval_rpn(tokens)
    if val is None:
        if strict:
            return (False, "malformed")
        else:
            return (True, "fail-open")

    nums_sorted = sorted(nums)
    nums_tokens_sorted = sorted([int(digit) for digit in tokens if digit.isdigit()])
    if nums_sorted != nums_tokens_sorted:
        return (False, "numbers")
    if eval_rpn(tokens) != target:
        return (False, "value")

    return (True, "ok")

# Step 4 - make_task
import random


def make_task(rng, lo=1, hi=9, max_target=999):
    # TODO: draw nums, pick a random candidate, accept if its value is in range
    while True:
        # 1. Generate Random Integers b/w lo and hi
        nums = (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi))

        # 2. Chose one candidates
        candidate = rng.choice(candidates(nums))

        # 3. Evaluate Expression
        output = eval_rpn(candidate)

        if 0 <=output<=max_target:
            return (nums, output)

# Step 5 - task_split
import random


def task_split(rng, n_draws, n_held, lo=1, hi=9, max_target=999):
    # TODO: distinct tasks in first-seen order, seeded shuffle, (train, held)
    distinct_tasks = list()
    seen = set()

    # Generate N task
    for _ in range(n_draws):
        task = make_task(rng, lo, hi, max_target)
        if task not in seen:
            seen.add(task)
            distinct_tasks.append(task)
    
    # Shuffle tasks
    rng.shuffle(distinct_tasks)
    held, train = distinct_tasks[ : n_held], distinct_tasks[n_held : ]

    return train, held

# Step 6 - encode_task
VOCAB = ["<pad>", "<bos>", "=", "<eos>"] + [str(d) for d in range(10)] + OPS
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, SEP, EOS = 0, 1, 2, 3
PROMPT_LEN, COMP_LEN = 8, 6


def encode_task(nums, target):
    return [BOS] + [TOK[str(d)] for d in nums] + [SEP] + [TOK[c] for c in f"{target:03d}"]

def decode_completion(ids):
    id_to_token_mapping = dict([(tok, id) for id, tok in TOK.items()])
    decoded_output = []
    for id in ids:
        if id == 3:
            break
        decoded_output.append(id_to_token_mapping.get(int(id)))
    return decoded_output

# Step 7 - Policy
import torch
import torch.nn as nn


class Policy(nn.Module):
    def __init__(self, vocab=len(VOCAB), d=64, heads=4, layers=2, max_len=16):
        super().__init__()
        self.max_len = max_len
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)

        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        
        self.out = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len

    def forward(self, x):
        # 1. Add Token and position embeddings
        B, T = x.shape
        embeddings = self.emb(x) + self.pos(torch.arange(T, device=x.device))

        # 2. Create a mask and loop over layers
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = embeddings
        for layer in self.layers:
            h = layer(h, src_mask = mask)

        # 3. Apply the layer normalisation
        h = self.norm(h)

        # 4. Get the final output porjection
        projection = self.out(h)         
        
        return projection

# Step 8 - sample_completions
import torch


@torch.no_grad()
def sample_completions(policy, prompts, G, generator, temperature=1.0):
    B, promp_len = prompts.shape
    done = torch.zeros(B * G, dtype=torch.bool, device=prompts.device)
    mask = torch.zeros(B * G, COMP_LEN, dtype=torch.float32, device=prompts.device)

    # Repeat Prompts G times
    prompts = prompts.repeat_interleave(G, 0)
    for t in range(COMP_LEN):
        logits = policy(prompts)
        logits_lat = logits[ : , -1, :] / temperature

        # Set Mask to Done before draw wherever it's already done
        mask[ : , t] = (~done).float()

        # Sample Next Token
        softmax_score = torch.softmax(logits_lat, -1)
        next_token = torch.multinomial(softmax_score, 1, generator=generator).squeeze(-1)

        # Move new ones to done
        tok = torch.where(done, PAD, next_token)
        done = done | (tok == EOS)

        prompts = torch.cat([prompts, tok.unsqueeze(-1)], dim=-1)
    
    return prompts, mask

# Step 9 - completion_logprobs
import torch


def completion_logprobs(policy, seqs):
    logits = policy(seqs[:, :-1])[:, PROMPT_LEN-1:]
    targets = seqs[ : , PROMPT_LEN : ]
    
    logprobs = torch.log_softmax(logits, -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logprobs

# Step 10 - make_demos
import random


def make_demos(rng, tasks):
    output = []
    for task in tasks:
        nums, target = task
        sols = solve(nums, target)

        # Randomly select a solution
        sol = rng.choice(sols)

        # Encode the task and the solution
        encoded_task = encode_task(nums, target)
        encoded_sol = [TOK[t] for t in sol] + [EOS]

        output.append((encoded_task, encoded_sol))
    return output

# Step 11 - sft_loss
import torch


def sft_loss(policy, batch):
    # 1. Stack the prompt id and completion id to make one sequence
    seqs = torch.tensor([p + c for p, c in batch])
    # 2. Compute the logprobs
    lp = completion_logprobs(policy, seqs)

    return -lp.mean()

# Step 12 - pretrain
import random
import torch


def pretrain(policy, demos, steps, batch_size=64, lr=1e-3, seed=0):
    # TODO: AdamW on sft_loss over seeded random batches; return the final loss
    rng = random.Random(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)

    batch_size = min(batch_size, len(demos))

    policy.train()
    
    for _ in range(steps):
        # Sample a batch
        batch = rng.sample(demos, batch_size)

        # Compute the sft loss
        loss = sft_loss(policy, batch)

        # Zero the grads
        opt.zero_grad()

        # Back propogate the loss
        loss.backward()

        # Take the optimiszer step & update the weights
        opt.step()

    return float(loss.item())

# Step 13 - pass_at_k
import torch


def pass_at_k(policy, tasks, k, generator, strict=True):
    # TODO: sample k completions per task, verify, return (pass1, passk)
    
    # 1. Get the encoded prompts
    prompts = torch.tensor([encode_task(n, t) for n, t in tasks])

    # 2. Sample K completions per task
    completed_prompts, _ = sample_completions(policy, prompts, k, generator)

    # 3. Decode each completion
    predictions = completed_prompts[ : , PROMPT_LEN : ]
    decoded_prompts = [decode_completion(prediction) for prediction in predictions]

    # 4. Verify each decoded output
    hits = [verify(tasks[i // k][0], tasks[i // k][1], decoded_prompts[i], strict=strict)[0] for i in range(len(decoded_prompts))]

    # 5. Compute pass@1 and pass@k
    denom = len(prompts) * k 
    pass_at_1 = sum(hits) / denom

    pass_at_k = sum(any(hits[i * k : (i + 1) * k]) for i in range(len(tasks))) / len(tasks)
    
    return pass_at_1, pass_at_k

# Step 14 - group_rewards
import torch


def group_rewards(tasks, seqs, G, strict=True):
    # TODO: (B, G) rewards from verify, plus the flat list of reasons
    rewards = torch.zeros(len(tasks), G, device=seqs.device)
    reasons = []
    for i in range(len(seqs)):
        nums, target = tasks[i//G]
        prompt = seqs[i , : PROMPT_LEN]
        completion = seqs[i, PROMPT_LEN: ]

        # 1. Decode the completion
        decoded_completion = decode_completion(completion)

        # 2. Verify the output
        status, reason = verify(nums, target, decoded_completion, strict)
        rewards[i//G, i%G] = status
        reasons.append(reason)

    return rewards, reasons

# Step 15 - group_advantages
import torch


def group_advantages(rewards, normalize_std=True, eps=1e-4):
    # TODO: centre each group; optionally divide by its std + eps; flatten
    group_mean = rewards.mean(1, keepdim=True)
    adv = rewards - group_mean

    if normalize_std:
        adv = adv / (rewards.std(1, keepdims = True) + eps)
    
    return adv.reshape(-1)

# Step 16 - kl_k3
import torch


def kl_k3(logp, ref_logp):
    # TODO: exp(d) - d - 1 with d = ref_logp - logp
    d = ref_logp - logp
    return torch.exp(d) - d - 1

# Step 17 - grpo_loss
import torch


def grpo_loss(logp, old_logp, ref_logp, advantages, mask, clip_eps=0.2, beta=0.02):
    # TODO: clipped surrogate + beta * k3, masked per-token average; return (loss, stats)
    ratio = torch.exp(logp - old_logp)
    A = advantages[ : , None]

    pg = -torch.min(ratio * A, ratio.clamp(1 - clip_eps, 1 + clip_eps) * A)
    k3 = kl_k3(logp, ref_logp)

    loss = (mask * (pg + beta * k3)).sum() / mask.sum()

    clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float()
    clip_frac = ((mask * clipped).sum() / mask.sum()).item()

    stats = {
    "pg": ((mask * pg).sum() / mask.sum()).item(),
    "kl": ((mask * k3).sum() / mask.sum()).item(),
    "clip_frac": clip_frac,
    }
    
    return loss, stats

# Step 18 - rollout
import torch


def rollout(policy, ref, tasks, G, generator, strict=True, normalize_std=True):
    # TODO: sample, reward, advantage, snapshot old and reference log-probs
    device = next(policy.parameters()).device
    
    # Encode the tasks
    prompts = torch.tensor([encode_task(n, t) for n, t in tasks], dtype=torch.long, device=device)
    
    # Complete the tasks
    completed_prompts, mask = sample_completions(policy, prompts, G, generator)

    # Compute the rewards and find advantages from the completed tasks
    rewards, reasons = group_rewards(tasks, completed_prompts, G, strict)
    rewards = rewards.to(device)
    advantages = group_advantages(rewards, normalize_std=normalize_std)

    with torch.no_grad():
        old_logp = completion_logprobs(policy, completed_prompts)
        ref_logp = completion_logprobs(ref, completed_prompts)

    return {
        "seqs" : completed_prompts,
        "mask" : mask,
        "rewards" : rewards,
        "advantages" : advantages,
        "old_logp" : old_logp,
        "ref_logp" : ref_logp,
        "reasons" : reasons
    }

# Step 19 - train_grpo
import random
import torch
import torch.nn as nn


def train_grpo(policy, ref, tasks, steps, cfg, seed=0, strict=True):
    # TODO: rollout, cfg["epochs"] clipped updates per rollout, history of float records
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)

    # AdamW Optimiser
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg["lr"])

    history = []

    for step in range(steps):
        # Sample the batch
        batch = rng.sample(tasks, cfg["batch"])

        # Get the outputs
        out = rollout(policy, ref, batch, cfg["group"], generator, strict, cfg["normalize_std"])

        for epoch in range(cfg["epochs"]):
            logp = completion_logprobs(policy, out["seqs"])
            loss, stats = grpo_loss(logp, out["old_logp"], out["ref_logp"], out["advantages"], out["mask"], cfg["clip_eps"], cfg["beta"])

            opt.zero_grad()

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            opt.step()

        history.append({
        "step" : step,
        "reward": float(out["rewards"].mean().item()),
        "loss": float(loss.item()),
        "pg": stats["pg"],
        "kl": stats["kl"],
        "clip_frac": stats["clip_frac"],
        })
    return history

# Step 20 - completion_entropy
import torch


@torch.no_grad()
def completion_entropy(policy, seqs, mask):
    # TODO: masked mean entropy (nats) of the next-token distribution on generated positions
    logits = policy(seqs[ :, :-1])[ : , PROMPT_LEN-1: ]

    probs = torch.softmax(logits, -1)
    logprobs = torch.log_softmax(logits, -1)
    entropy = -(probs * logprobs).sum(-1)

    return ((mask * entropy).sum() / mask.sum()).item()

# Step 21 - evaluate
import torch
from collections import Counter


@torch.no_grad()
def evaluate(policy, tasks, k, generator):
    device = next(policy.parameters()).device
    prompts = torch.tensor(
        [encode_task(n, t) for n, t in tasks],
        dtype=torch.long,
        device=device,
    )

    completed_prompts, mask = sample_completions(policy, prompts, k, generator)
    strict_rewards, strict_reasons = group_rewards(tasks, completed_prompts, k, strict=True)
    fail_open_rewards, _ = group_rewards(tasks, completed_prompts, k, strict=False)

    pass1 = float(strict_rewards.mean().item())
    passk = float((strict_rewards.sum(dim=1) > 0).float().mean().item())
    lenient_pass1 = float(fail_open_rewards.mean().item())
    gaming = float(((fail_open_rewards == 1) & (strict_rewards == 0)).float().mean().item())
    entropy = float(completion_entropy(policy, completed_prompts, mask))

    by_digits = {}
    for d in (1, 2, 3):
        rows = [i for i, (_, t) in enumerate(tasks) if len(str(t)) == d]
        if rows:
            by_digits[d] = float(strict_rewards[rows].mean().item())

    total_samples = len(strict_reasons)
    reasons = {
        r: round(c / total_samples, 3)
        for r, c in Counter(strict_reasons).items()
    }

    example = decode_completion(completed_prompts[0, PROMPT_LEN:])

    return {
        "pass1": pass1,
        "passk": passk,
        "lenient_pass1": lenient_pass1,
        "gaming": gaming,
        "entropy": entropy,
        "by_digits": by_digits,
        "reasons": reasons,
        "example": example,
    }

# Step 22 - build_base
import random
import torch


def build_base(seed=0, sft_steps=600, n_draws=4000, n_held=200):
    rng = random.Random(seed)

    train, held = task_split(rng, n_draws, n_held, lo=1, hi=9, max_target=999)

    train_demos = make_demos(rng, train)

    torch.manual_seed(seed)
    policy = Policy()
    loss = pretrain(policy, train_demos, sft_steps, seed=seed)

    return {
        "policy" : policy,
        "train" : train,
        "held" : held,
        "sft_loss" : loss
    }

# Step 23 - run_grpo
import copy


def run_grpo(base, steps, cfg, seed=0, strict=True):
    policy = copy.deepcopy(base["policy"])
    ref = copy.deepcopy(base["policy"])

    history = train_grpo(policy, ref, base["train"], steps, cfg, seed, strict)
    
    return {
        "policy" : policy,
        "ref" : ref,
        "history" : history
    }

# Step 24 - rlvr_experiment
import torch


def rlvr_experiment(seed=0, sft_steps=600, rl_steps=300, hack_steps=50, cfg=None, k=8, window=50):
    if cfg is None:
        cfg = dict(batch=16, group=8, lr=3e-4, beta=0.02, clip_eps=0.2, normalize_std=True, epochs=1)

    base = build_base(seed, sft_steps)
    generator = torch.Generator().manual_seed(seed)
    base_eval = evaluate(base["policy"], base["held"], k, generator)

    generator = torch.Generator().manual_seed(seed)
    strict = run_grpo(base, rl_steps, cfg, seed, strict=True)
    strict_eval = evaluate(strict["policy"], base["held"], k, generator)

    generator = torch.Generator().manual_seed(seed)
    hack = run_grpo(base, hack_steps, cfg, seed, strict=False)
    hack_eval = evaluate(hack["policy"], base["held"], k, generator)

    curve = []
    strict_history = strict["history"]
    for i in range(0, len(strict_history), window):
        ith_history = strict_history[i : i+window]
        end = i + len(ith_history)
        reward = sum([h["reward"] for h in ith_history]) / len(ith_history)
        kl = sum([h["kl"] for h in ith_history]) / len(ith_history)

        curve.append({
            "step" : end,
            "reward" : reward,
            "kl" : kl
        })
    
    return {
        "base" : {
            "sft_loss" : base["sft_loss"],
            "eval" : base_eval
            },
        "strict" : {
            "history" : strict["history"],
            "eval" : strict_eval,
            "curve" : curve
        },
        "hack" : {
            "history" : hack["history"],
            "eval" : hack_eval
        },
        "cfg" : cfg,
        "n_train" : len(base["train"]),
        "n_held" : len(base["held"])
    }

