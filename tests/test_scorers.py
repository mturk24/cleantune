import sys
import types

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cleantune import find_flipped_pairs
from cleantune.scorers import HFRewardModel, dpo_implicit_margins, ensemble_disagreement, scorer_probs


@pytest.fixture(scope="module")
def scored_pairs():
    """Pointwise rewards on an arbitrary scale (x50), 10% of labels flipped."""
    rng = np.random.default_rng(0)
    n = 1500
    q_c, q_r = rng.normal(size=n), rng.normal(size=n)
    first = q_c > q_r
    flipped = rng.random(n) < 0.10
    first ^= flipped
    s_c, s_r = np.where(first, q_c, q_r), np.where(first, q_r, q_c)
    noise = rng.normal(scale=0.3, size=(2, n))
    return 50 * (s_c + noise[0]), 50 * (s_r + noise[1]), flipped


def test_scorer_probs_from_precomputed_scores(scored_pairs):
    s_c, s_r, flipped = scored_pairs
    raw = scorer_probs(chosen_scores=s_c, rejected_scores=s_r, calibrate=False)
    cal = scorer_probs(chosen_scores=s_c, rejected_scores=s_r, groups=np.arange(len(s_c)))
    assert roc_auc_score(flipped, -cal) > 0.95
    # Raw margins of +-50 saturate; calibration brings them back to a sane scale.
    assert (np.minimum(raw, 1 - raw) < 1e-6).mean() > 0.5
    assert (np.minimum(cal, 1 - cal) < 1e-6).mean() < 0.05
    f = find_flipped_pairs(cal).table["suspected_flip"].to_numpy()
    assert flipped[f].mean() > 0.65 and f[flipped].mean() > 0.65  # scorer itself is noisy


def test_scorer_probs_with_callable_and_batch():
    prompts, chosen, rejected = ["q1", "q2"] * 10, ["long answer"] * 20, ["no"] * 20
    p = scorer_probs(lambda prompt, resp: len(resp), prompts, chosen, rejected, n_folds=2, calibrate=False)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-9)))

    class Batched:
        calls = 0

        def score_batch(self, ps, rs):
            Batched.calls += 1
            return np.array([len(r) for r in rs], float)

        def __call__(self, p, r):
            raise AssertionError("should use score_batch")

    p2 = scorer_probs(Batched(), prompts, chosen, rejected, calibrate=False)
    np.testing.assert_allclose(p2, p)
    assert Batched.calls == 2
    with pytest.raises(ValueError):
        scorer_probs(lambda p, r: 0.0, prompts, chosen)
    with pytest.raises(ValueError):
        scorer_probs(chosen_scores=[1.0, np.nan], rejected_scores=[0.0, 0.0])


def test_dpo_implicit_margins():
    p = dpo_implicit_margins([-10.0, -20.0], [-12.0, -15.0], [-11.0, -18.0], [-11.0, -18.0], beta=0.5)
    # margins: (-10+11) - (-12+11) = 2  -> sigmoid(1);  (-20+18) - (-15+18) = -5 -> sigmoid(-2.5)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-np.array([1.0, -2.5]))))
    with pytest.raises(ValueError):
        dpo_implicit_margins([0.0], [0.0, 1.0], [0.0], [0.0])


def test_ensemble_disagreement():
    a = np.array([0.9, 0.2, 0.6, 0.1])
    b = np.array([0.8, 0.3, 0.4, 0.2])
    c = np.array([0.95, 0.1, 0.3, 0.15])
    t = ensemble_disagreement({"rm": a, "judge": b, "emb": c})
    assert list(t.columns[:3]) == ["rm", "judge", "emb"]
    np.testing.assert_allclose(t["disagreement"], [0, 0, 1 / 3, 0])
    assert t.loc[0, "p_mean"] > 0.85 and t.loc[3, "p_mean"] < 0.2
    assert list(ensemble_disagreement([a, b]).columns[:2]) == ["scorer_0", "scorer_1"]
    with pytest.raises(ValueError):
        ensemble_disagreement([a])


class _Tensor:
    def __init__(self, a):
        self.a = np.asarray(a, float)

    def detach(self):
        return self

    float = cpu = detach

    def __array__(self, dtype=None, copy=None):
        return self.a


class _Encoding(dict):
    def to(self, device):
        return self


@pytest.fixture
def fake_hf(monkeypatch):
    """Stand-ins for torch and transformers: the 'reward model' scores a
    conversation by the length of its formatted text."""
    import contextlib

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.inference_mode = contextlib.nullcontext

    class Tokenizer:
        bos_token, eos_token, pad_token, pad_token_id = "<s>", "</s>", None, None
        seen = []

        @classmethod
        def from_pretrained(cls, name, **kw):
            return cls()

        def apply_chat_template(self, conv, tokenize):
            assert not tokenize
            return "<s>" + "".join(f"[{m['role']}]{m['content']}" for m in conv)

        def __call__(self, texts, **kw):
            Tokenizer.seen.extend(texts)
            return _Encoding(input_ids=[[0]] * len(texts), lengths=[len(t) for t in texts])

    class Model:
        config = types.SimpleNamespace(pad_token_id=None)

        @classmethod
        def from_pretrained(cls, name, **kw):
            cls.kwargs = kw
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, lengths):
            return types.SimpleNamespace(logits=_Tensor(np.array(lengths, float)[:, None]))

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer, transformers.AutoModelForSequenceClassification = Tokenizer, Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return Tokenizer, Model


def test_hf_reward_model_with_mock(fake_hf):
    Tokenizer, Model = fake_hf
    rm = HFRewardModel("Skywork/Skywork-Reward-V2-Llama-3.1-8B", batch_size=2, torch_dtype="bf16")
    assert Model.kwargs["torch_dtype"] == "bf16" and rm.device == "cpu"
    assert rm.tokenizer.pad_token == "</s>"
    text = "[user]hi[assistant]hello"
    assert rm("hi", "hello") == len(text)
    assert Tokenizer.seen[-1] == text  # BOS stripped: the tokenizer adds its own
    scores = rm.score_batch(["a", "b", "c"], ["x", "yy", "zzz"])
    np.testing.assert_allclose(np.diff(scores), [1, 1])
    p = scorer_probs(rm, ["q"] * 4, ["longer", "longer", "x", "longer"], ["x"] * 4, calibrate=False)
    assert (p[[0, 1, 3]] > 0.99).all() and p[2] == 0.5


def test_package_imports_without_optional_deps():
    import subprocess

    code = ("import sys, cleantune; "
            "assert not {'torch', 'transformers', 'datasets'} & set(sys.modules), sys.modules.keys()")
    subprocess.run([sys.executable, "-c", code], check=True)
