"""Find flipped labels in pairwise preference data (DPO / reward-model training).

Get an out-of-fold reward model probability P(chosen > rejected) for every
pair, either from :func:`reward_model_probs` or from your own reward model
trained in folds, then run :func:`find_flipped_pairs`. This is confident
learning with K=2: the threshold for "confidently wrong" is learned from the
data rather than picked by hand.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold


def reward_model_probs(
    chosen: np.ndarray,
    rejected: np.ndarray,
    groups: Sequence[Hashable] | None = None,
    n_folds: int = 5,
    l2: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold P(chosen > rejected) from a linear Bradley-Terry reward
    model on response embeddings: ``P = sigmoid(w . (phi_chosen - phi_rejected))``.

    A cheap stand-in for a real reward model. Pass ``groups`` (e.g. prompt
    ids) so pairs sharing a prompt stay in the same fold; otherwise the model
    can memorise the prompt and look more confident than it is. ``l2`` is the
    regularisation strength (sklearn's ``1/C``).
    """
    chosen, rejected = np.asarray(chosen, float), np.asarray(rejected, float)
    if chosen.shape != rejected.shape:
        raise ValueError(f"shape mismatch: {chosen.shape} vs {rejected.shape}")
    n = len(chosen)
    diff = chosen - rejected
    # Bradley-Terry is antisymmetric, so train on both orientations and
    # fit without an intercept (no "first response wins" bias).
    X = np.concatenate([diff, -diff])
    y = np.concatenate([np.ones(n), np.zeros(n)])

    if groups is not None:
        splits = GroupKFold(n_splits=n_folds).split(diff, groups=list(groups))
    else:
        splits = KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(diff)

    p = np.empty(n)
    for train, test in splits:
        rows = np.concatenate([train, train + n])
        model = _logreg(l2).fit(X[rows], y[rows])
        p[test] = model.predict_proba(diff[test])[:, 1]
    return p


def _logreg(l2: float) -> LogisticRegression:
    # sklearn 1.10 renamed C (inverse strength) to alpha (strength).
    reg = {"alpha": l2} if "alpha" in LogisticRegression().get_params() else {"C": 1 / l2}
    return LogisticRegression(fit_intercept=False, max_iter=1000, **reg)


@dataclass
class PreferenceAudit:
    table: pd.DataFrame
    """Per pair: ``p_chosen``, ``suspected_flip``, ``ambiguous``."""

    def flips(self) -> pd.DataFrame:
        """Pairs where the reward model confidently prefers the rejected
        response, most confident first. Review, relabel, or swap these."""
        return self.table[self.table["suspected_flip"]].sort_values("p_chosen")

    def ambiguous(self) -> pd.DataFrame:
        """Near coin-flips. Usually genuine near-ties rather than errors;
        consider dropping them rather than swapping."""
        return self.table[self.table["ambiguous"]]

    def clean_mask(self, drop_ambiguous: bool = False) -> pd.Series:
        """True for pairs to keep."""
        keep = ~self.table["suspected_flip"]
        return keep & ~self.table["ambiguous"] if drop_ambiguous else keep


def find_flipped_pairs(
    p_chosen: np.ndarray,
    pair_ids: Sequence[Hashable] | None = None,
    ambiguous_margin: float = 0.1,
    **cleanlab_kwargs,
) -> PreferenceAudit:
    """Confident learning on preference pairs.

    ``p_chosen[i]`` must be an *out-of-sample* P(chosen > rejected) for pair
    i. Each pair is fed to cleanlab in both orientations ("chosen is in slot
    a" and "chosen is in slot b"), which gives both classes and keeps the
    result symmetric and deterministic.

    ``ambiguous_margin``: pairs with ``|p_chosen - 0.5| < margin`` that are
    not flagged as flips are marked ambiguous.
    """
    from cleanlab.filter import find_label_issues

    p = np.asarray(p_chosen, float)
    if p.ndim != 1 or ((p < 0) | (p > 1)).any():
        raise ValueError("p_chosen must be a 1-D array of probabilities")
    n = len(p)
    labels = np.concatenate([np.zeros(n, int), np.ones(n, int)])
    pred_probs = np.concatenate([np.column_stack([p, 1 - p]), np.column_stack([1 - p, p])])
    # cleanlab's default multiprocessing re-imports __main__ on macOS/Windows,
    # which hangs unguarded scripts and stdin; K=2 doesn't need it.
    cleanlab_kwargs.setdefault("n_jobs", 1)
    issues = find_label_issues(labels, pred_probs, **cleanlab_kwargs)
    flip = issues[:n] | issues[n:]

    index = pd.Index(pair_ids if pair_ids is not None else range(n), name="pair_id")
    table = pd.DataFrame(
        {
            "p_chosen": p,
            "suspected_flip": flip,
            "ambiguous": ~flip & (np.abs(p - 0.5) < ambiguous_margin),
        },
        index=index,
    )
    return PreferenceAudit(table)
