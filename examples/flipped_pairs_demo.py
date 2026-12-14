"""Synthetic checks of flipped-pair detection.
Run with `uv run python examples/flipped_pairs_demo.py`."""

import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

from cleantune import find_flipped_pairs, length_confound, reward_model_probs


def report(name, p, truth):
    flagged = find_flipped_pairs(p).table["suspected_flip"].to_numpy()
    precision = truth[flagged].mean() if flagged.any() else float("nan")
    print(f"  {name:<22} flagged {flagged.sum():4d}   precision {precision:.2f}   "
          f"recall {flagged[truth].mean():.2f}   AUROC {roc_auc_score(truth, -p):.3f}")
    return flagged


def flipped_pairs():
    """Hidden linear reward on response embeddings; 10% of labels flipped."""
    rng = np.random.default_rng(0)
    n, dim = 1200, 32
    groups = np.repeat(np.arange(400), 3)
    w = rng.normal(size=dim)
    x1, x2 = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
    first = (x1 @ w > x2 @ w) ^ (flipped := rng.random(n) < 0.10)
    chosen, rejected = np.where(first[:, None], x1, x2), np.where(first[:, None], x2, x1)
    print(f"1. Global preference, {flipped.sum()} injected flips ({flipped.mean():.1%})")
    report("reward_model_probs", reward_model_probs(chosen, rejected, groups=groups), flipped)


def prompt_dependent():
    """Two kinds of prompts want opposite things; the kind is visible in the
    prompt embedding. A prompt-blind model has nothing to learn."""
    rng = np.random.default_rng(0)
    n_prompts, per, dim = 500, 4, 32
    n, groups = n_prompts * per, np.repeat(np.arange(n_prompts), per)
    u = rng.normal(size=16)
    kind = rng.choice([-1.0, 1.0], n_prompts)
    prompt = (3 * kind[:, None] * u / np.linalg.norm(u) + rng.normal(size=(n_prompts, 16)))[groups]
    w = rng.normal(size=dim)
    x1, x2 = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
    first = (kind[groups] * ((x1 - x2) @ w) > 0) ^ (flipped := rng.random(n) < 0.10)
    chosen, rejected = np.where(first[:, None], x1, x2), np.where(first[:, None], x2, x1)
    print(f"\n2. Prompt-dependent preference, {flipped.sum()} injected flips")
    report("prompt-blind", reward_model_probs(chosen, rejected, groups=groups), flipped)
    report("prompt_emb=...", reward_model_probs(chosen, rejected, groups=groups, prompt_emb=prompt), flipped)


def length_biased():
    """Annotators prefer higher quality + 0.5 * length; embeddings encode
    length; then 10% random flips. A label is wrong if chosen has lower true
    quality (from a random flip or from the length bias)."""
    rng = np.random.default_rng(0)
    n, dim = 1500, 32
    groups = np.repeat(np.arange(500), 3)
    w, a = (v / np.linalg.norm(v) for v in rng.normal(size=(2, dim)))

    def responses():
        x, length = rng.normal(size=(n, dim)), rng.normal(size=n)
        return x + 2 * length[:, None] * a, x @ w, length

    (e1, q1, l1), (e2, q2, l2) = responses(), responses()
    first = ((q1 - q2) + 0.5 * (l1 - l2) > 0) ^ (flipped := rng.random(n) < 0.10)
    chosen, rejected = np.where(first[:, None], e1, e2), np.where(first[:, None], e2, e1)
    length_diff = np.where(first, l1 - l2, l2 - l1)
    wrong = np.where(first, q1 - q2, q2 - q1) < 0
    print(f"\n3. Length-biased annotators: {flipped.sum()} injected flips, {wrong.sum()} labels "
          "where chosen is truly worse")
    for name, cov in [("no covariates", None), ("covariates=length", length_diff)]:
        p = reward_model_probs(chosen, rejected, groups=groups, covariates=cov)
        f = report(name, p, wrong)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            share = length_confound(find_flipped_pairs(p), length_diff)["share_flagged_rejected_longer"]
        print(f"  {'':<22} concise-but-correct chosen flagged: {(f & ~wrong & (length_diff < 0)).sum()}, "
              f"flags with longer rejected: {share:.0%}")


if __name__ == "__main__":
    flipped_pairs()
    prompt_dependent()
    length_biased()
