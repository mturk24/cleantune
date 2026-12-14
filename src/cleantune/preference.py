"""Find flipped labels in pairwise preference data (DPO / reward-model training).

Get an out-of-fold probability P(chosen > rejected) for every pair, either
from :func:`reward_model_probs` or from any external scorer (see
:mod:`cleantune.scorers`), calibrate it with :func:`calibrate_probs`, then run
:func:`find_flipped_pairs`. This is confident learning with K=2: the threshold
for "confidently wrong" is learned from the data rather than picked by hand.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

_EPS = 1e-6


def reward_model_probs(
    chosen: np.ndarray,
    rejected: np.ndarray,
    groups: Sequence[Hashable] | None = None,
    n_folds: int = 5,
    l2: float = 1.0,
    seed: int = 0,
    *,
    prompt_emb: np.ndarray | None = None,
    prompt_rank: int = 8,
    response_rank: int = 64,
    covariates: np.ndarray | pd.DataFrame | None = None,
    calibrate: bool = True,
) -> np.ndarray:
    """Out-of-fold P(chosen > rejected) from a linear Bradley-Terry reward
    model on embeddings: ``P = sigmoid(w . f(chosen, rejected, prompt))``.

    A cheap stand-in for a real reward model. Pass ``groups`` (e.g. prompt
    ids) so pairs sharing a prompt stay in the same fold; otherwise the model
    can memorize the prompt and look more confident than it is. ``l2`` is the
    regularization strength (sklearn's ``1/C``).

    Without ``prompt_emb`` the features are ``phi_chosen - phi_rejected``, so
    the model can only learn one global preference direction (verbosity,
    formatting, general quality). With ``prompt_emb`` (one row per pair) it
    also gets low-rank interaction features ``u(prompt) (x) V'(phi_c - phi_r)``,
    where ``u`` is the top ``prompt_rank`` principal components of the prompt
    embeddings (scaled so the first has unit variance) and ``V`` the top
    ``response_rank`` right singular vectors of the response differences (both
    fit on the training fold only).
    That lets the preferred direction depend on the prompt at a cost of
    ``prompt_rank * response_rank`` extra features, independent of the
    embedding width. Alternatively (or additionally), embed the prompt and
    response together (``embed(prompt + response)``) and pass those as
    ``chosen`` / ``rejected``.

    ``covariates``: pair-level nuisance features, each defined as
    *chosen minus rejected* (e.g. :func:`style_covariates`). They are fit
    jointly with the embeddings and then dropped from the score, so the
    returned probabilities reflect the residual, style-controlled preference.
    The embedding features are first residualized on the covariates (within
    the training fold), so the embedding weights cannot re-learn a linear
    length/style effect.

    ``calibrate``: apply out-of-fold temperature scaling (:func:`calibrate_probs`)
    to the held-out scores, using the same folds. Confident learning's
    threshold is the mean predicted probability, so it is sensitive to
    miscalibration.

    The model has no intercept and every feature is antisymmetric in
    (chosen, rejected), so swapping the two responses gives ``1 - P`` and
    identical responses give exactly 0.5.
    """
    chosen, rejected = np.asarray(chosen, float), np.asarray(rejected, float)
    if chosen.shape != rejected.shape:
        raise ValueError(f"shape mismatch: {chosen.shape} vs {rejected.shape}")
    n = len(chosen)
    diff = chosen - rejected
    if prompt_emb is not None:
        prompt_emb = np.asarray(prompt_emb, float)
        if len(prompt_emb) != n:
            raise ValueError("prompt_emb must have one row per pair")
    cov = None
    if covariates is not None:
        cov = np.asarray(covariates, float).reshape(n, -1)
        if not np.isfinite(cov).all():
            raise ValueError("covariates must be finite")

    z = np.empty(n)
    for train, test in _folds(n, groups, n_folds, seed):
        feats = _pair_features(diff, prompt_emb, train, prompt_rank, response_rank)
        if cov is not None:
            c = cov / (np.sqrt((cov[train] ** 2).mean(0)) + _EPS)
            coef, *_ = np.linalg.lstsq(c[train], feats[train], rcond=None)
            feats = feats - c @ coef
            X = np.hstack([feats, c])
        else:
            X = feats
        # Bradley-Terry is antisymmetric: train on both orientations and fit
        # without an intercept (no "first response wins" bias).
        Xtr = np.concatenate([X[train], -X[train]])
        ytr = np.r_[np.ones(len(train)), np.zeros(len(train))]
        w = _logreg(l2).fit(Xtr, ytr).coef_.ravel()
        z[test] = feats[test] @ w[: feats.shape[1]]  # covariate terms dropped
    return _calibrate_logits(z, groups, n_folds, seed) if calibrate else expit(z)


def _pair_features(diff, prompt_emb, train, prompt_rank, response_rank):
    if prompt_emb is None:
        return diff
    p = prompt_emb - prompt_emb[train].mean(0)
    _, s, vt = np.linalg.svd(p[train], full_matrices=False)
    k = min(prompt_rank, len(s))
    u = p @ vt[:k].T / (s[0] / np.sqrt(len(train)) + _EPS)  # top component unit variance
    _, _, vd = np.linalg.svd(diff[train], full_matrices=False)
    d = diff @ vd[:response_rank].T
    inter = (u[:, :, None] * d[:, None, :]).reshape(len(diff), -1)
    return np.hstack([diff, inter])


def _folds(n, groups, n_folds, seed):
    if groups is not None:
        return GroupKFold(n_splits=n_folds).split(np.zeros(n), groups=list(groups))
    return KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(n))


def _logreg(l2: float) -> LogisticRegression:
    # sklearn 1.10 renamed C (inverse strength) to alpha (strength).
    reg = {"alpha": l2} if "alpha" in LogisticRegression().get_params() else {"C": 1 / l2}
    return LogisticRegression(fit_intercept=False, max_iter=1000, **reg)


def calibrate_probs(
    p_chosen: np.ndarray,
    groups: Sequence[Hashable] | None = None,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold temperature scaling of P(chosen > rejected).

    Works on probabilities from any scorer (an off-the-shelf reward model, an
    LLM judge, DPO implicit rewards). For each fold, a single temperature
    ``T`` is fit by maximum likelihood on the other folds, treating the dataset
    label ("chosen wins") as the target, and applied as
    ``sigmoid(logit(p) / T)``. Pass ``groups`` (prompt ids) to keep prompts
    within one fold.

    Temperature scaling is used rather than Platt scaling because an
    intercept would break the symmetry ``P(a > b) = 1 - P(b > a)``; with both
    orientations in the fit, the Platt intercept is zero anyway. Ranking is
    unchanged; only confidence is rescaled.
    """
    p = np.asarray(p_chosen, float)
    if p.ndim != 1 or ((p < 0) | (p > 1)).any():
        raise ValueError("p_chosen must be a 1-D array of probabilities")
    return _calibrate_logits(logit(np.clip(p, _EPS, 1 - _EPS)), groups, n_folds, seed)


def _calibrate_logits(z, groups, n_folds, seed) -> np.ndarray:
    out = np.empty_like(z)
    for train, test in _folds(len(z), groups, n_folds, seed):
        out[test] = z[test] * _inverse_temperature(z[train])
    return expit(out)


def _inverse_temperature(z: np.ndarray) -> float:
    # Mean log loss of "chosen wins" with logit a*z; bounded so that a scorer
    # with no disagreements at all doesn't diverge.
    loss = lambda log_a: np.logaddexp(0, -np.exp(log_a) * z).mean()  # noqa: E731
    return float(np.exp(minimize_scalar(loss, bounds=(-7, 7), method="bounded").x))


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

    ``p_chosen[i]`` must be an *out-of-sample*, ideally calibrated, P(chosen >
    rejected) for pair i. Each pair is fed to cleanlab in both orientations
    ("chosen is in slot a" and "chosen is in slot b"), which gives both classes
    and keeps the result symmetric and deterministic. The resulting threshold
    is the mean ``p_chosen``, so miscalibrated scores move it; see
    :func:`calibrate_probs`.

    ``ambiguous_margin``: pairs with ``|p_chosen - 0.5| < margin`` are marked
    ambiguous and are never flagged as flips, so an uninformative scorer
    (everything near 0.5) flags nothing rather than half the data. Set it to 0
    for plain confident learning.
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
    flip = (issues[:n] | issues[n:]) & (p < 0.5 - ambiguous_margin)

    index = pd.Index(pair_ids if pair_ids is not None else range(n), name="pair_id")
    table = pd.DataFrame(
        {
            "p_chosen": p,
            "suspected_flip": flip,
            "ambiguous": np.abs(p - 0.5) < ambiguous_margin,
        },
        index=index,
    )
    return PreferenceAudit(table)


_STYLE_PATTERNS = {
    "lines": re.compile(r"\n"),
    "list_items": re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.M),
    "headers": re.compile(r"^\s*#{1,6}\s", re.M),
    "bold": re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__"),
    "code_blocks": re.compile(r"```"),
}


def style_covariates(chosen: Sequence[str], rejected: Sequence[str]) -> pd.DataFrame:
    """Standard length/style covariates as chosen-minus-rejected differences.

    Columns: ``log_chars`` (difference in ``log1p(len)``), ``lines``,
    ``list_items``, ``headers``, ``bold``, ``code_blocks`` (markdown counts;
    code fences are counted, not blocks). Pass to
    ``reward_model_probs(..., covariates=...)`` to control for style, and use
    ``log_chars`` with :func:`length_confound`.
    """
    def counts(texts):
        texts = [str(t) for t in texts]
        out = {"log_chars": np.log1p([len(t) for t in texts])}
        for name, pat in _STYLE_PATTERNS.items():
            out[name] = np.array([len(pat.findall(t)) for t in texts], float)
        return pd.DataFrame(out)

    if len(chosen) != len(rejected):
        raise ValueError("chosen and rejected must have the same length")
    return counts(chosen) - counts(rejected)


def length_confound(
    audit: PreferenceAudit, length_diff: np.ndarray, warn_share: float = 0.75
) -> dict:
    """How much do the flagged flips look like a length preference?

    ``length_diff`` is chosen minus rejected length (any monotone measure,
    e.g. ``style_covariates(...)["log_chars"]``). Returns:

    - ``n_flagged``
    - ``share_flagged_rejected_longer``: among flips, fraction where the
      rejected response is longer
    - ``share_all_rejected_longer``: the same fraction over all pairs
    - ``spearman_p_chosen_length``: rank correlation between ``p_chosen`` and
      ``length_diff`` (near +1 means the score is mostly a length score)

    Warns when at least ``warn_share`` of (10 or more) flips are "rejected is
    longer": the flags may be a verbosity preference, not label errors.
    Consider ``covariates=style_covariates(...)`` in :func:`reward_model_probs`.
    """
    t = audit.table
    ld = np.asarray(length_diff, float)
    if len(ld) != len(t):
        raise ValueError("length_diff must have one entry per pair")
    flagged = t["suspected_flip"].to_numpy()
    p = pd.Series(t["p_chosen"].to_numpy())
    out = {
        "n_flagged": int(flagged.sum()),
        "share_flagged_rejected_longer": float((ld[flagged] < 0).mean()) if flagged.any() else float("nan"),
        "share_all_rejected_longer": float((ld < 0).mean()),
        "spearman_p_chosen_length": float(p.corr(pd.Series(ld), method="spearman"))
        if np.ptp(ld) > 0 and np.ptp(p) > 0 else float("nan"),
    }
    if out["n_flagged"] >= 10 and out["share_flagged_rejected_longer"] >= warn_share:
        warnings.warn(
            f"{out['share_flagged_rejected_longer']:.0%} of flagged flips have a longer rejected "
            f"response (vs {out['share_all_rejected_longer']:.0%} of all pairs): flags may reflect a "
            "length preference rather than label errors. Consider covariates=style_covariates(...).",
            stacklevel=2,
        )
    return out
