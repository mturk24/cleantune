"""Turn stronger scorers into P(chosen > rejected) for :func:`find_flipped_pairs`.

Any pointwise scorer (an off-the-shelf reward model, an LLM judge returning a
number) or a DPO policy can stand in for the embedding model in
:func:`cleantune.reward_model_probs`. Scores should be out-of-sample for the
pairs being audited: a reward model trained on this dataset will have
memorized its labels, flips included.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from cleantune.preference import _EPS, _calibrate_logits


def scorer_probs(
    score_fn: Callable[[str, str], float] | None = None,
    prompts: Sequence[str] | None = None,
    chosen: Sequence[str] | None = None,
    rejected: Sequence[str] | None = None,
    *,
    chosen_scores: np.ndarray | None = None,
    rejected_scores: np.ndarray | None = None,
    groups: Sequence[Hashable] | None = None,
    calibrate: bool = True,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """P(chosen > rejected) = ``sigmoid((s_chosen - s_rejected) / T)`` from a
    pointwise scorer, with ``T`` fit out-of-fold (:func:`calibrate_probs`).

    Either pass ``score_fn(prompt, response) -> float`` with the texts, or
    precomputed ``chosen_scores`` / ``rejected_scores``. If ``score_fn`` has a
    ``score_batch(prompts, responses)`` method (e.g. :class:`HFRewardModel`)
    it is used instead of per-pair calls. Raw reward-model margins are on an
    arbitrary scale, so calibration matters here; with ``calibrate=False``
    the margin is used as a logit as-is.
    """
    if score_fn is not None:
        if prompts is None or chosen is None or rejected is None:
            raise ValueError("score_fn needs prompts, chosen and rejected")
        if not len(prompts) == len(chosen) == len(rejected):
            raise ValueError("prompts, chosen and rejected must have the same length")
        batch = getattr(score_fn, "score_batch", None)
        if batch is not None:
            chosen_scores, rejected_scores = batch(prompts, chosen), batch(prompts, rejected)
        else:
            chosen_scores = [score_fn(p, r) for p, r in zip(prompts, chosen)]
            rejected_scores = [score_fn(p, r) for p, r in zip(prompts, rejected)]
    elif chosen_scores is None or rejected_scores is None:
        raise ValueError("pass score_fn with texts, or chosen_scores and rejected_scores")
    margin = np.asarray(chosen_scores, float) - np.asarray(rejected_scores, float)
    if margin.ndim != 1 or not np.isfinite(margin).all():
        raise ValueError("scores must be finite and one per pair")
    return _calibrate_logits(margin, groups, n_folds, seed) if calibrate else expit(margin)


def dpo_implicit_margins(
    policy_chosen_logp: np.ndarray,
    policy_rejected_logp: np.ndarray,
    ref_chosen_logp: np.ndarray,
    ref_rejected_logp: np.ndarray,
    beta: float = 0.1,
) -> np.ndarray:
    """P(chosen > rejected) from a DPO policy's implicit reward:
    ``sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))``, with sequence
    log-probabilities summed over response tokens.

    For auditing, the policy must not have been trained on the pair being
    scored (train it in K folds, as with any reward model). The scale depends
    on ``beta`` and training length, so pass the result through
    :func:`calibrate_probs` before :func:`find_flipped_pairs`.
    """
    arrs = [np.asarray(a, float) for a in
            (policy_chosen_logp, policy_rejected_logp, ref_chosen_logp, ref_rejected_logp)]
    if len({a.shape for a in arrs}) != 1:
        raise ValueError("all log-probability arrays must have the same shape")
    pc, pr, rc, rr = arrs
    return expit(beta * ((pc - rc) - (pr - rr)))


def ensemble_disagreement(probs: Mapping[str, np.ndarray] | Sequence[np.ndarray]) -> pd.DataFrame:
    """Combine several scorers' P(chosen > rejected) and measure where they
    disagree.

    Returns one row per pair with each scorer's probability, ``p_mean``
    (sigmoid of the mean logit; pass it to :func:`find_flipped_pairs`),
    ``p_std`` across scorers, and ``disagreement``: the fraction of scorers on
    the minority side of 0.5 (0 = unanimous, 0.5 = evenly split). Pairs that
    strong scorers split on are better treated as subjective or ambiguous
    than as flips; pairs every scorer flags are the safest to act on.
    """
    if not isinstance(probs, Mapping):
        probs = {f"scorer_{i}": p for i, p in enumerate(probs)}
    if len(probs) < 2:
        raise ValueError("need at least two scorers")
    table = pd.DataFrame({k: np.asarray(v, float) for k, v in probs.items()})
    P = table.to_numpy()
    if ((P < 0) | (P > 1)).any():
        raise ValueError("probabilities must be in [0, 1]")
    votes = (P > 0.5).mean(1)
    table["p_mean"] = expit(logit(np.clip(P, _EPS, 1 - _EPS)).mean(1))
    table["p_std"] = P.std(1)
    table["disagreement"] = np.minimum(votes, 1 - votes)
    return table


class HFRewardModel:
    """A HuggingFace sequence-classification reward model as a
    ``score(prompt, response) -> float`` callable.

    Works with single-logit reward models that ship a chat template, e.g.
    ``Skywork/Skywork-Reward-V2-Llama-3.1-8B`` or (with
    ``trust_remote_code=True``) ``RLHFlow/ArmoRM-Llama3-8B-v0.1``, whose
    output ``.score`` is used when present. ``transformers`` and ``torch`` are
    imported lazily (``pip install cleantune[hf]``); nothing is downloaded
    until you instantiate this class.

    ``batch_size`` defaults to 1 because padded batches depend on each
    model's pad-token handling; raise it only after checking that batched
    and single scores match.
    """

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 1,
        max_length: int = 4096,
        trust_remote_code: bool = False,
        **model_kwargs,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size, self.max_length = batch_size, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=trust_remote_code, **model_kwargs
        ).to(self.device).eval()
        if getattr(self.model.config, "pad_token_id", None) is None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def _format(self, prompt: str, response: str) -> str:
        conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        text = self.tokenizer.apply_chat_template(conv, tokenize=False)
        bos = self.tokenizer.bos_token
        # The template already includes BOS; the tokenizer would add a second.
        return text[len(bos):] if bos and text.startswith(bos) else text

    def score_batch(self, prompts: Sequence[str], responses: Sequence[str]) -> np.ndarray:
        """Scores for aligned lists of prompts and responses."""
        texts = [self._format(p, r) for p, r in zip(prompts, responses)]
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[i : i + self.batch_size], return_tensors="pt", padding=True,
                                 truncation=True, max_length=self.max_length).to(self.device)
            with self._torch.inference_mode():
                res = self.model(**enc)
            s = getattr(res, "score", None)
            s = res.logits if s is None else s
            out.append(np.asarray(s.detach().float().cpu()).reshape(len(enc["input_ids"]), -1)[:, 0])
        return np.concatenate(out) if out else np.empty(0)

    def __call__(self, prompt: str, response: str) -> float:
        return float(self.score_batch([prompt], [response])[0])
