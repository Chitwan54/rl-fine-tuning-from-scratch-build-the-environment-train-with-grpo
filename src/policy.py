"""Tiny causal transformer policy, group sampling, and completion log-probabilities."""

import torch
import torch.nn as nn

from .tokens import COMP_LEN, EOS, PAD, PROMPT_LEN, VOCAB


def make_generator(seed, device):
    if torch.device(device).type == "cpu":
        return torch.Generator().manual_seed(seed)
    return torch.Generator(device=device).manual_seed(seed)


class Policy(nn.Module):
    def __init__(self, vocab=len(VOCAB), d=64, heads=4, layers=2, max_len=16):
        super().__init__()
        self.max_len = max_len
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        _, t = x.shape
        h = self.emb(x) + self.pos(torch.arange(t, device=x.device))
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.out(self.norm(h))


@torch.no_grad()
def sample_completions(policy, prompts, group_size, generator, temperature=1.0):
    batch, _ = prompts.shape
    n = batch * group_size
    done = torch.zeros(n, dtype=torch.bool, device=prompts.device)
    mask = torch.zeros(n, COMP_LEN, dtype=torch.float32, device=prompts.device)

    seqs = prompts.repeat_interleave(group_size, 0)
    for t in range(COMP_LEN):
        logits = policy(seqs)[:, -1, :] / temperature
        mask[:, t] = (~done).float()
        next_token = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator).squeeze(-1)
        token = torch.where(done, PAD, next_token)
        done = done | (token == EOS)
        seqs = torch.cat([seqs, token.unsqueeze(-1)], dim=-1)
    return seqs, mask


def completion_logprobs(policy, seqs):
    logits = policy(seqs[:, :-1])[:, PROMPT_LEN - 1 :]
    targets = seqs[:, PROMPT_LEN:]
    return torch.log_softmax(logits, -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def completion_entropy(policy, seqs, mask):
    logits = policy(seqs[:, :-1])[:, PROMPT_LEN - 1 :]
    probs = torch.softmax(logits, -1)
    logprobs = torch.log_softmax(logits, -1)
    entropy = -(probs * logprobs).sum(-1)
    return ((mask * entropy).sum() / mask.sum()).item()
