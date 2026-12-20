"""Countdown-style arithmetic environment: RPN evaluator, solver, verifier, and task bank."""

import itertools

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


def candidates(nums):
    output = []
    for a, b, c in itertools.permutations(nums):
        sa, sb, sc = str(a), str(b), str(c)
        for op1 in OPS:
            for op2 in OPS:
                output.append([sa, sb, op1, sc, op2])
                output.append([sa, sb, sc, op1, op2])
    return output


def solve(nums, target):
    seen = set()
    output = []
    for cand in candidates(nums):
        key = tuple(cand)
        if key not in seen and eval_rpn(cand) == target:
            output.append(list(cand))
            seen.add(key)
    return output


def verify(nums, target, tokens, strict=True):
    if len(tokens) != 5:
        return (False, "length") if strict else (True, "fail-open")

    value = eval_rpn(tokens)
    if value is None:
        return (False, "malformed") if strict else (True, "fail-open")

    used = sorted(int(tok) for tok in tokens if tok.isdigit())
    if sorted(nums) != used:
        return False, "numbers"
    if value != target:
        return False, "value"
    return True, "ok"


def make_task(rng, lo=1, hi=9, max_target=999):
    while True:
        nums = (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi))
        value = eval_rpn(rng.choice(candidates(nums)))
        if value is not None and 0 <= value <= max_target:
            return nums, value


def task_split(rng, n_draws, n_held, lo=1, hi=9, max_target=999):
    distinct = []
    seen = set()
    for _ in range(n_draws):
        task = make_task(rng, lo, hi, max_target)
        if task not in seen:
            seen.add(task)
            distinct.append(task)

    rng.shuffle(distinct)
    held, train = distinct[:n_held], distinct[n_held:]
    return train, held
