#!/usr/bin/env python3
"""GRPO reward for the sequence->toughness student (external-GPU run; see TRAINING.md).

Thin, tested wrapper over staged_grpo_rewards so the trainer imports one function.
The policy emits a reasoning trace ending in <answer>{"toughness": <float>}</answer>;
the reward is accuracy against the measured (normalized) toughness. GRPO's own
group-relative advantage supplies the ranking pressure that fixes the compression
seen in prompted inference, so the primary reward is simply outcome accuracy; a
small format term keeps the <answer> block parseable early in training.

    reward = outcome_accuracy + fmt_bonus * format_ok        # both in [0,1]

Labels must be normalized to [0,1] (build_training_data.py's `toughness_norm`), on
the SAME range used to normalize whatever the policy is asked to output. For a
strictly leakage-free setup, normalize on the training-fold range (TRAINING.md).

    python3 toughness_reward.py        # self-test
"""
import re
import sys

from staged_grpo_rewards import _parse_answer_json, outcome_accuracy_reward

_ANSWER_RE = re.compile(r"<answer>\s*\{.*?\}\s*</answer>", re.S)


def format_ok(text):
    """1.0 if the completion has a parseable <answer>{...}</answer> with toughness."""
    if not _ANSWER_RE.search(text or ""):
        return 0.0
    pred = _parse_answer_json(text)
    return 1.0 if (pred is not None and "toughness" in pred) else 0.0


def toughness_reward(completions, ground_truth, fmt_bonus=0.1, **kwargs):
    """completions: list[str] policy outputs.
    ground_truth: list[dict] e.g. {"toughness": 0.6} with the label normalized to
    [0,1]. Returns list[float] in [0, 1 + fmt_bonus].

    Accepts TRL's calling convention: it passes dataset columns through as kwargs,
    so a column named `ground_truth` (list of dicts) wires straight in.
    """
    acc = outcome_accuracy_reward(completions, ground_truth)  # mean per-property acc
    return [a + fmt_bonus * format_ok(c) for a, c in zip(acc, completions)]


def advantage_equivalence_demo():
    """Why a rank-based reward does NOT change GRPO's gradient on this task.

    A GRPO group is `num_generations` completions of the SAME prompt, so every
    member shares one target and the reward is monotone in |pred - target|. The
    advantage is group-standardized, A = (r - mean(r)) / std(r), which means
    (a) any constant offset in the reward cancels exactly, and (b) a rank
    transform of a monotone reward leaves the advantage ORDERING identical.
    Printed by __main__ so the claim stays checkable.
    """
    import numpy as np
    target = 0.42
    preds = np.array([0.10, 0.25, 0.38, 0.41, 0.50, 0.55, 0.70, 0.90])
    err = np.abs(preds - target)
    r_abs = np.maximum(0.0, 1.0 - err)
    order = err.argsort().argsort()                     # 0 = closest
    r_rank = (len(preds) - 1 - order) / (len(preds) - 1)

    def adv(r):
        return (r - r.mean()) / (r.std() + 1e-8)

    a_abs, a_rank = adv(r_abs), adv(r_rank)
    same_order = np.array_equal(a_abs.argsort(), a_rank.argsort())
    offset_free = np.allclose(adv(r_abs), adv(r_abs + 0.85))
    print(f"  rank reward preserves advantage ordering: {same_order}")
    print(f"  constant reward offset cancels:           {offset_free}")
    return same_order and offset_free


def _self_test():
    gt = [{"toughness": 0.6}, {"toughness": 0.6}, {"toughness": 0.2}, {"toughness": 0.5}]
    comp = [
        '<reasoning>poly-A rich</reasoning><answer>{"toughness": 0.60}</answer>',  # exact
        '<reasoning>..</reasoning><answer>{"toughness": 0.30}</answer>',          # off by .3
        '<reasoning>..</reasoning><answer>{"toughness": 0.20}</answer>',          # exact
        'no answer block at all',                                                  # unparseable
    ]
    r = toughness_reward(comp, gt)
    assert r[0] > r[1], "closer prediction must score higher"
    assert abs(r[0] - (1.0 + 0.1)) < 1e-9, f"exact+format should be 1.1, got {r[0]}"
    assert abs(r[2] - 1.1) < 1e-9
    assert r[3] == 0.0, "unparseable completion scores 0 (no accuracy, no format)"
    assert format_ok(comp[0]) == 1.0 and format_ok(comp[3]) == 0.0
    assert advantage_equivalence_demo(), "advantage equivalence check failed"
    # monotonic in error
    errs = [0.0, 0.1, 0.3, 0.5]
    vals = [toughness_reward([f'<answer>{{"toughness": {0.6 - e}}}</answer>'],
                             [{"toughness": 0.6}])[0] for e in errs]
    assert vals == sorted(vals, reverse=True), f"reward not monotone in error: {vals}"
    print("toughness_reward self-test PASS (accuracy + format, monotone in error)")


if __name__ == "__main__":
    _self_test()
    sys.exit(0)
