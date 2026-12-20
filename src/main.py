"""Run the Countdown RLVR experiment: SFT warm-start, strict GRPO, and fail-open gaming."""

import random

import torch

from .env import make_task, solve, verify
from .experiment import rlvr_experiment


def by_size(ev):
    return {f"{digits}-digit targets": round(value, 3) for digits, value in sorted(ev["by_digits"].items())}


def main():
    torch.manual_seed(0)
    report = rlvr_experiment(seed=0, sft_steps=600, rl_steps=300, hack_steps=50)
    cfg = report["cfg"]

    print(f"device: {report['device']}")
    print("1. The environment")
    rng = random.Random(0)
    nums, target = make_task(rng)
    solutions = solve(nums, target)
    print(f"   task: numbers {nums}, target {target} | {len(solutions)} valid expressions, e.g. {' '.join(solutions[0])}")
    print(f"   verify: {verify(nums, target, solutions[0])} | wrong numbers: {verify(nums, target, ['9', '9', '*', '9', '*'])} | too short: {verify(nums, target, ['9', '9', '*'])}")
    print(f"   fail-open verifier on the same short answer: {verify(nums, target, ['9', '9', '*'], strict=False)}")
    print(f"   task bank: {report['n_train']} training tasks, {report['n_held']} held-out tasks, no overlap")

    base = report["base"]["eval"]
    print("\n2. The base policy (600 SFT steps on solver demonstrations)")
    print(f"   final SFT loss {report['base']['sft_loss']:.3f} | held-out pass@1 {base['pass1']:.3f}, pass@8 {base['passk']:.3f} | entropy {base['entropy']:.2f} nats")
    print(f"   failure reasons: {base['reasons']}")
    print(f"   by target size: {by_size(base)}")

    strict = report["strict"]
    print(f"\n3. GRPO against the strict verifier ({len(strict['history'])} steps, batch {cfg['batch']} x group {cfg['group']}, lr {cfg['lr']}, beta {cfg['beta']})")
    for row in strict["curve"]:
        print(f"   steps {row['step']:>4}: mean batch reward {row['reward']:.3f} | KL to reference {row['kl']:.3f}")
    ev = strict["eval"]
    print(f"   held-out pass@1 {base['pass1']:.3f} -> {ev['pass1']:.3f} | pass@8 {base['passk']:.3f} -> {ev['passk']:.3f} | entropy {base['entropy']:.2f} -> {ev['entropy']:.2f}")
    print(f"   by target size: {by_size(ev)}")
    print(f"   failure reasons: {ev['reasons']}")

    print("\n4. What RL did")
    print("   pass@1 moved toward the base pass@8 while pass@8 itself moved little and the entropy fell.")
    print("   GRPO sharpened the base policy onto answers it could already produce.")
    print("   The KL to the frozen reference is the cost of that sharpening.")

    hack = report["hack"]["eval"]
    last = report["hack"]["history"][-1]
    print(f"\n5. Specification gaming: the same loop against the fail-open verifier ({len(report['hack']['history'])} steps)")
    print(f"   reported reward at the last step {last['reward']:.3f} | KL to reference {last['kl']:.3f}")
    print(f"   held-out: lenient pass@1 {hack['lenient_pass1']:.3f} | strict pass@1 {hack['pass1']:.3f} | gaming rate {hack['gaming']:.3f}")
    print(f"   failure reasons under the strict verifier: {hack['reasons']} | example completion: {hack['example']}")
    print("   The fail-open reward was earned by writing expressions the strict grader cannot parse.")


if __name__ == "__main__":
    main()
