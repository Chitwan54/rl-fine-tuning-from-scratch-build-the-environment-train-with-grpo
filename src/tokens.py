"""Fixed-length prompt and completion tokenization for Countdown tasks."""

from .env import OPS

VOCAB = ["<pad>", "<bos>", "=", "<eos>"] + [str(d) for d in range(10)] + OPS
TOK = {token: idx for idx, token in enumerate(VOCAB)}
ID_TO_TOK = {idx: token for token, idx in TOK.items()}
PAD, BOS, SEP, EOS = 0, 1, 2, 3
PROMPT_LEN, COMP_LEN = 8, 6


def encode_task(nums, target):
    return [BOS] + [TOK[str(d)] for d in nums] + [SEP] + [TOK[c] for c in f"{target:03d}"]


def decode_completion(ids):
    decoded = []
    for token_id in ids:
        token_id = int(token_id)
        if token_id == EOS:
            break
        decoded.append(ID_TO_TOK.get(token_id))
    return decoded
