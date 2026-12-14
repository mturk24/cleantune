import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from cleantune.preference import (
    PreferenceAudit,
    calibrate_probs,
    find_flipped_pairs,
    length_confound,
    reward_model_probs,
    style_covariates,
)


@pytest.fixture(scope="module")
def pairs():
    """1200 pairs over 400 prompts; the better response (by a hidden linear
    reward) is "chosen", then 10% of labels are flipped."""
    rng = np.random.default_rng(0)
    n_prompts, per_prompt, dim = 400, 3, 32
    n = n_prompts * per_prompt
    groups = np.repeat(np.arange(n_prompts), per_prompt)
    w = rng.normal(size=dim)
    x1, x2 = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
    better_first = x1 @ w > x2 @ w
    chosen = np.where(better_first[:, None], x1, x2)
    rejected = np.where(better_first[:, None], x2, x1)
    flipped = rng.random(n) < 0.10
    chosen, rejected = np.where(flipped[:, None], rejected, chosen), np.where(flipped[:, None], chosen, rejected)
    return chosen, rejected, groups, flipped


def test_reward_model_probs_are_out_of_fold_and_informative(pairs):
    chosen, rejected, groups, flipped = pairs
    p = reward_model_probs(chosen, rejected, groups=groups)
    assert p.shape == (len(chosen),) and ((p > 0) & (p < 1)).all()
    # Low P(chosen) should identify the flipped labels.
    assert roc_auc_score(flipped, -p) > 0.95
    # No intercept, so identical responses are a coin flip (no slot bias).
    tied = rejected.copy()
    tied[:10] = chosen[:10]
    np.testing.assert_allclose(reward_model_probs(chosen, tied, groups=groups)[:10], 0.5)


def test_reward_model_probs_symmetry_with_prompt_and_covariates(pairs):
    chosen, rejected, groups, _ = pairs
    rng = np.random.default_rng(1)
    prompt, cov = rng.normal(size=(len(chosen), 8)), rng.normal(size=(len(chosen), 2))
    kw = dict(groups=groups, prompt_emb=prompt)
    p = reward_model_probs(chosen, rejected, covariates=cov, **kw)
    # Relabeling every pair the other way round (and negating the
    # chosen-minus-rejected covariates) is the same problem, so same answer.
    np.testing.assert_allclose(reward_model_probs(rejected, chosen, covariates=-cov, **kw), p, atol=1e-6)
    # Identical responses (zero covariate difference) stay exactly 0.5.
    tied, cov0 = rejected.copy(), cov.copy()
    tied[:10], cov0[:10] = chosen[:10], 0
    np.testing.assert_allclose(reward_model_probs(chosen, tied, covariates=cov0, **kw)[:10], 0.5)


def test_find_flipped_pairs_precision_recall(pairs):
    chosen, rejected, groups, flipped = pairs
    audit = find_flipped_pairs(reward_model_probs(chosen, rejected, groups=groups))
    flagged = audit.table["suspected_flip"].to_numpy()
    precision = flipped[flagged].mean()
    recall = flagged[flipped].mean()
    assert precision > 0.8, precision
    assert recall > 0.8, recall
    # Learned threshold should flag roughly the true noise rate, not 0% or 50%.
    assert 0.06 < flagged.mean() < 0.15
    assert audit.flips()["p_chosen"].is_monotonic_increasing
    assert not (audit.table["suspected_flip"] & audit.table["ambiguous"]).any()
    assert audit.clean_mask().sum() == (~flagged).sum()


def test_uninformative_scores_flag_nothing():
    p = 0.5 + np.random.default_rng(0).normal(scale=0.02, size=1000)
    audit = find_flipped_pairs(p)
    assert audit.table["suspected_flip"].sum() == 0
    assert audit.table["ambiguous"].all()


def test_find_flipped_pairs_is_orientation_symmetric():
    from cleanlab.filter import find_label_issues

    p = np.random.default_rng(3).beta(5, 1.5, size=500)
    n = len(p)
    labels = np.r_[np.zeros(n, int), np.ones(n, int)]
    issues = find_label_issues(labels, np.r_[np.c_[p, 1 - p], np.c_[1 - p, p]], n_jobs=1)
    np.testing.assert_array_equal(issues[:n], issues[n:])


def test_find_flipped_pairs_validates_input():
    with pytest.raises(ValueError):
        find_flipped_pairs(np.array([0.5, 1.2]))


def _prompt_dependent_pairs(seed=0, n_prompts=500, per_prompt=4, dim=32, prompt_dim=16):
    """Two kinds of prompts that want opposite things: for one kind the hidden
    reward is ``x . w``, for the other ``-x . w``. The prompt kind is visible
    in the prompt embedding. 10% of labels flipped."""
    rng = np.random.default_rng(seed)
    n = n_prompts * per_prompt
    groups = np.repeat(np.arange(n_prompts), per_prompt)
    u = rng.normal(size=prompt_dim)
    kind = rng.choice([-1.0, 1.0], n_prompts)
    prompt = (3 * kind[:, None] * u / np.linalg.norm(u) + rng.normal(size=(n_prompts, prompt_dim)))[groups]
    w = rng.normal(size=dim)
    x1, x2 = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
    first = kind[groups] * ((x1 - x2) @ w) > 0
    flipped = rng.random(n) < 0.10
    first ^= flipped
    chosen = np.where(first[:, None], x1, x2)
    rejected = np.where(first[:, None], x2, x1)
    return chosen, rejected, groups, prompt, flipped


def test_prompt_conditioning_learns_prompt_dependent_preferences():
    chosen, rejected, groups, prompt, flipped = _prompt_dependent_pairs()
    blind = reward_model_probs(chosen, rejected, groups=groups)
    cond = reward_model_probs(chosen, rejected, groups=groups, prompt_emb=prompt)
    auc_blind, auc_cond = roc_auc_score(flipped, -blind), roc_auc_score(flipped, -cond)
    f_blind = find_flipped_pairs(blind).table["suspected_flip"].to_numpy()
    f_cond = find_flipped_pairs(cond).table["suspected_flip"].to_numpy()
    print(f"prompt-blind AUROC {auc_blind:.3f}, flagged {f_blind.sum()}; "
          f"conditioned AUROC {auc_cond:.3f}, flagged {f_cond.sum()}, "
          f"precision {flipped[f_cond].mean():.2f}, recall {f_cond[flipped].mean():.2f}")
    assert auc_blind < 0.6  # no global direction to learn
    assert f_blind.sum() < 0.02 * len(flipped)  # and it knows it: near-0.5 scores, few flags
    assert auc_cond > 0.9
    assert flipped[f_cond].mean() > 0.4 and f_cond[flipped].mean() > 0.6  # base rate 0.10


def _length_biased_pairs(seed=0, n_prompts=500, per_prompt=3, dim=32, beta=0.5):
    """True quality is ``x . w``. Embeddings also encode (standardized log)
    length along a fixed direction. Annotators prefer higher
    ``quality + beta * length``, then 10% of labels are flipped at random.
    Ground truth for a label error: chosen has lower true quality (from a
    random flip or from the annotators' length bias)."""
    rng = np.random.default_rng(seed)
    n = n_prompts * per_prompt
    groups = np.repeat(np.arange(n_prompts), per_prompt)
    w, a = rng.normal(size=dim), rng.normal(size=dim)
    w, a = w / np.linalg.norm(w), a / np.linalg.norm(a)

    def responses():
        x, length = rng.normal(size=(n, dim)), rng.normal(size=n)
        return x + 2 * length[:, None] * a, x @ w, length

    (e1, q1, l1), (e2, q2, l2) = responses(), responses()
    first = (q1 - q2) + beta * (l1 - l2) > 0
    first ^= rng.random(n) < 0.10
    chosen, rejected = np.where(first[:, None], e1, e2), np.where(first[:, None], e2, e1)
    dq, dl = np.where(first, q1 - q2, q2 - q1), np.where(first, l1 - l2, l2 - l1)
    return chosen, rejected, groups, dl, dq < 0


def test_style_covariates_control_length_bias():
    chosen, rejected, groups, length_diff, wrong = _length_biased_pairs()
    stats = {}
    for name, cov in [("plain", None), ("controlled", length_diff)]:
        audit = find_flipped_pairs(reward_model_probs(chosen, rejected, groups=groups, covariates=cov))
        f = audit.table["suspected_flip"].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lc = length_confound(audit, length_diff)
        stats[name] = dict(
            flagged=int(f.sum()),
            precision=wrong[f].mean(),
            recall=f[wrong].mean(),
            concise_correct_flagged=int((f & ~wrong & (length_diff < 0)).sum()),
            rejected_longer=lc["share_flagged_rejected_longer"],
        )
    print(stats)
    plain, ctrl = stats["plain"], stats["controlled"]
    assert ctrl["precision"] > plain["precision"] + 0.08
    assert ctrl["recall"] > plain["recall"]
    assert ctrl["concise_correct_flagged"] < plain["concise_correct_flagged"] / 3
    assert ctrl["rejected_longer"] < plain["rejected_longer"]


def test_calibrate_probs_fixes_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(1.5, 1.5, size=4000)  # true logit of "chosen wins"
    labels = rng.random(len(z)) < 1 / (1 + np.exp(-z))
    true_logit = np.where(labels, z, -z)  # oriented so the observed label is "chosen"
    over = 1 / (1 + np.exp(-4 * true_logit))  # 4x overconfident scorer
    cal = calibrate_probs(over, groups=np.arange(len(z)) // 2)

    def nll(p):
        return -np.log(np.clip(p, 1e-12, 1)).mean()

    assert nll(cal) < nll(over)
    assert abs(nll(cal) - nll(1 / (1 + np.exp(-true_logit)))) < 0.01
    # Per-fold temperatures differ slightly, so ranking is preserved up to that.
    assert pd.Series(cal).corr(pd.Series(over), method="spearman") > 0.99
    assert calibrate_probs(np.full(10, 0.5))[0] == 0.5
    with pytest.raises(ValueError):
        calibrate_probs(np.array([[0.5]]))


def test_style_covariates_counts_markdown():
    chosen = ["# Title\n- a\n- b\n**bold**\n```py\nx\n```", "short"]
    rejected = ["plain text", "a much longer answer than the other one"]
    cov = style_covariates(chosen, rejected)
    assert list(cov.columns) == ["log_chars", "lines", "list_items", "headers", "bold", "code_blocks"]
    assert cov.loc[0, "list_items"] == 2 and cov.loc[0, "headers"] == 1
    assert cov.loc[0, "bold"] == 1 and cov.loc[0, "code_blocks"] == 2
    assert cov.loc[1, "log_chars"] < 0
    assert (style_covariates(rejected, chosen) == -cov).all().all()


def test_length_confound_warns_on_length_driven_flags():
    rng = np.random.default_rng(0)
    length_diff = rng.normal(size=1000)
    p = 1 / (1 + np.exp(-3 * length_diff))  # a pure length score
    audit = find_flipped_pairs(p)
    with pytest.warns(UserWarning, match="length preference"):
        lc = length_confound(audit, length_diff)
    assert lc["share_flagged_rejected_longer"] == 1.0
    assert lc["spearman_p_chosen_length"] > 0.99
    assert 0.4 < lc["share_all_rejected_longer"] < 0.6
    table = audit.table.assign(suspected_flip=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert length_confound(PreferenceAudit(table), length_diff)["n_flagged"] == 0
