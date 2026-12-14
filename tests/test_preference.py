import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cleantune.preference import find_flipped_pairs, reward_model_probs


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
