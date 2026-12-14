"""Synthetic check of flipped-pair detection.
Run with `uv run python examples/flipped_pairs_demo.py`."""

import numpy as np
from sklearn.metrics import roc_auc_score

from cleantune.preference import find_flipped_pairs, reward_model_probs


def flipped_pairs():
    rng = np.random.default_rng(0)
    n, dim = 1200, 32
    groups = np.repeat(np.arange(400), 3)
    w = rng.normal(size=dim)
    x1, x2 = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
    better_first = (x1 @ w > x2 @ w)[:, None]
    chosen, rejected = np.where(better_first, x1, x2), np.where(better_first, x2, x1)
    flipped = rng.random(n) < 0.10
    chosen, rejected = np.where(flipped[:, None], rejected, chosen), np.where(flipped[:, None], chosen, rejected)

    p = reward_model_probs(chosen, rejected, groups=groups)
    flagged = find_flipped_pairs(p).table["suspected_flip"].to_numpy()
    print(f"injected flips: {flipped.sum()} ({flipped.mean():.1%})   flagged: {flagged.sum()}")
    print(f"precision {flipped[flagged].mean():.2f}   recall {flagged[flipped].mean():.2f}   "
          f"AUROC of p_chosen {roc_auc_score(flipped, -p):.3f}\n")


if __name__ == "__main__":
    flipped_pairs()
