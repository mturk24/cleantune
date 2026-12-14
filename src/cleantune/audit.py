"""One-call audit of a preference dataset (pandas DataFrame or HuggingFace Dataset)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cleantune.preference import (
    PreferenceAudit,
    find_flipped_pairs,
    length_confound,
    reward_model_probs,
    style_covariates,
)


@dataclass(repr=False)
class DatasetAudit:
    """Result of :func:`audit_preference_dataset`.

    ``table`` has one row per pair, indexed by position in the input
    (``df.iloc[audit.flips().index]`` recovers the rows), with columns
    ``prompt_hash``, ``p_chosen``, ``suspected_flip``, ``ambiguous``,
    ``identical`` (chosen == rejected), ``duplicate_of`` (position of the first
    exact copy of this (prompt, chosen, rejected) triple, or -1),
    ``contradicted`` (the same prompt and responses also appear with chosen
    and rejected reversed), ``length_diff`` (chosen minus rejected
    ``log1p(chars)``) and ``split`` when a split column was given.
    """

    data: Any
    table: pd.DataFrame
    near_duplicates: pd.DataFrame
    """Pairs of rows (``row_a < row_b``) whose prompt, chosen, and rejected
    embeddings have mean cosine similarity above the threshold; exact
    duplicates are excluded."""
    split_leakage: pd.DataFrame
    """Prompts that appear in more than one split."""
    length_confound: dict
    """See :func:`cleantune.length_confound`."""
    info: dict
    """How probabilities were obtained, e.g. ``prompt_conditioning`` and the
    out-of-fold log loss of each candidate model."""
    columns: tuple[str, str] = ("chosen", "rejected")

    def flips(self) -> pd.DataFrame:
        """Suspected flipped pairs, most confident first."""
        return self.table[self.table["suspected_flip"]].sort_values("p_chosen")

    def ambiguous(self) -> pd.DataFrame:
        """Near-ties: likely subjective or equally good responses."""
        return self.table[self.table["ambiguous"]]

    def summary(self) -> dict:
        t = self.table
        return {
            "n_pairs": len(t),
            "flips": int(t["suspected_flip"].sum()),
            "ambiguous": int(t["ambiguous"].sum()),
            "identical": int(t["identical"].sum()),
            "exact_duplicates": int((t["duplicate_of"] >= 0).sum()),
            "contradicted": int(t["contradicted"].sum()),
            "near_duplicate_pairs": len(self.near_duplicates),
            "leaked_prompts": len(self.split_leakage),
            "share_flips_rejected_longer": self.length_confound.get("share_flagged_rejected_longer"),
            **{k: v for k, v in self.info.items() if not isinstance(v, dict)},
        }

    def __repr__(self) -> str:
        body = "\n".join(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}"
                         for k, v in self.summary().items())
        return f"DatasetAudit(\n{body}\n)"

    def clean(
        self,
        drop_flips: bool = True,
        swap_flips: bool = False,
        drop_ambiguous: bool = False,
        drop_identical: bool = True,
        drop_duplicates: bool = True,
        drop_contradicted: bool = False,
        drop_near_duplicates: bool = False,
    ):
        """Filtered copy of the data, in the type it came in (DataFrame or
        ``datasets.Dataset``). With ``swap_flips=True`` suspected flips have
        their chosen and rejected values exchanged instead of being dropped.
        Duplicates keep their first occurrence."""
        t = self.table
        flip = t["suspected_flip"].to_numpy()
        drop = flip & drop_flips & (not swap_flips)
        if drop_ambiguous:
            drop |= t["ambiguous"].to_numpy()
        if drop_identical:
            drop |= t["identical"].to_numpy()
        if drop_duplicates:
            drop |= t["duplicate_of"].to_numpy() >= 0
        if drop_contradicted:
            drop |= t["contradicted"].to_numpy()
        if drop_near_duplicates and len(self.near_duplicates):
            drop[self.near_duplicates["row_b"].to_numpy(int)] = True
        keep = np.flatnonzero(~drop)
        swap = swap_flips and flip.any()
        c, r = self.columns
        if _is_hf_dataset(self.data):
            ds = self.data
            if swap:
                ds = ds.map(lambda ex, i: {c: ex[r], r: ex[c]} if flip[i] else {}, with_indices=True)
            return ds.select(keep)
        df = self.data.copy()
        if swap:
            cv, rv = df[c].to_numpy(dtype=object, copy=True), df[r].to_numpy(dtype=object, copy=True)
            cv[flip], rv[flip] = rv[flip].copy(), cv[flip].copy()
            df[c], df[r] = cv, rv
        return df.iloc[keep]


def audit_preference_dataset(
    data,
    prompt_col: str = "prompt",
    chosen_col: str = "chosen",
    rejected_col: str = "rejected",
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    split_col: str | None = None,
    *,
    p_chosen: np.ndarray | None = None,
    prompt_conditioning: bool | str = "auto",
    style_control: bool = True,
    near_dup_threshold: float | None = 0.98,
    ambiguous_margin: float = 0.1,
    n_folds: int = 5,
    seed: int = 0,
    **reward_model_kwargs,
) -> DatasetAudit:
    """Audit a preference dataset in one call.

    ``data`` is a pandas DataFrame or a HuggingFace ``datasets.Dataset`` with
    prompt / chosen / rejected columns. Cells may be strings or chat-format
    message lists (``[{"role": ..., "content": ...}, ...]``): for chosen and
    rejected the last message is used, for prompts all messages are joined.
    For a ``DatasetDict``, concatenate the splits with a split column and pass
    ``split_col``.

    ``embed_fn`` maps a list of strings to an ``(n, d)`` array (any provider);
    each distinct text is embedded once. Probabilities come from
    :func:`reward_model_probs` on those embeddings, with folds grouped by
    prompt hash, :func:`style_covariates` controlled for (``style_control``),
    and out-of-fold temperature scaling. ``prompt_conditioning`` adds
    prompt-interaction features; ``"auto"`` fits the model with and without
    them and keeps the conditioned one only if its out-of-fold log loss is
    lower by more than 0.001 nats (interaction features overfit when prompts
    carry little preference signal or the dataset is small). Extra keyword
    arguments go to :func:`reward_model_probs`. Alternatively pass your own
    calibrated, out-of-sample ``p_chosen`` (e.g. from
    :func:`cleantune.scorers.scorer_probs`); ``embed_fn`` is then only used for
    near-duplicate detection and may be omitted.

    Also reports chosen == rejected, exact duplicate triples, contradicted
    pairs (same responses with the preference reversed), near-duplicate pairs
    (mean cosine of prompt, chosen, and rejected embeddings >=
    ``near_dup_threshold``; O(n^2), set ``None`` to skip), prompts leaking
    across ``split_col`` values, and :func:`length_confound` for the flags.
    """
    cols = [prompt_col, chosen_col, rejected_col] + ([split_col] if split_col else [])
    if _is_hf_dataset(data):
        df = data.select_columns(cols).to_pandas()
    elif isinstance(data, pd.DataFrame):
        df = data[cols].reset_index(drop=True)
    else:
        raise TypeError("data must be a pandas DataFrame or a datasets.Dataset")
    if embed_fn is None and p_chosen is None:
        raise ValueError("pass embed_fn (to fit a reward model) or precomputed p_chosen")
    n = len(df)
    prompts = [_text(x, last_only=False) for x in df[prompt_col]]
    chosen = [_text(x) for x in df[chosen_col]]
    rejected = [_text(x) for x in df[rejected_col]]

    phash = pd.Series([_hash(p) for p in prompts])
    groups = pd.factorize(phash)[0]
    triple = pd.Series([_hash(p, c, r) for p, c, r in zip(prompts, chosen, rejected)])
    reversed_ = {_hash(p, r, c) for p, c, r in zip(prompts, chosen, rejected)}
    first = triple.drop_duplicates()
    first_pos = pd.Series(first.index, index=first.to_numpy())
    dup_of = np.where(triple.duplicated().to_numpy(), first_pos[triple].to_numpy(), -1)
    identical = np.array([c.strip() == r.strip() for c, r in zip(chosen, rejected)])
    style = style_covariates(chosen, rejected)

    emb = None
    if embed_fn is not None:
        uniq = list(dict.fromkeys(prompts + chosen + rejected))
        vecs = np.asarray(embed_fn(uniq), float)
        if vecs.ndim != 2 or len(vecs) != len(uniq):
            raise ValueError(f"embed_fn returned shape {vecs.shape} for {len(uniq)} texts")
        pos = {t: i for i, t in enumerate(uniq)}
        emb = [vecs[[pos[t] for t in col]] for col in (prompts, chosen, rejected)]

    info = {"source": "p_chosen"}
    if p_chosen is None:
        fit = lambda prompt_emb: reward_model_probs(  # noqa: E731
            emb[1], emb[2], groups=groups, n_folds=n_folds, seed=seed, prompt_emb=prompt_emb,
            covariates=style if style_control else None, **reward_model_kwargs,
        )
        if prompt_conditioning not in ("auto", True, False):
            raise ValueError("prompt_conditioning must be 'auto', True or False")
        options = (False, True) if prompt_conditioning == "auto" else (prompt_conditioning,)
        cands = {c: fit(emb[0] if c else None) for c in options}
        loss = {c: float(-np.log(np.clip(p, 1e-12, 1)).mean()) for c, p in cands.items()}
        best = min(loss, key=lambda c: loss[c] + 1e-3 * c)  # ties go to the simpler model
        p_chosen = cands[best]
        info = {"source": "reward_model_probs", "prompt_conditioning": best,
                "style_control": style_control,
                "oof_log_loss": {("conditioned" if c else "prompt_blind"): v for c, v in loss.items()}}
    p_chosen = np.asarray(p_chosen, float)
    if p_chosen.shape != (n,):
        raise ValueError("p_chosen must have one entry per row")
    pref = find_flipped_pairs(p_chosen, ambiguous_margin=ambiguous_margin)

    table = pref.table.rename_axis("row").assign(
        prompt_hash=phash.to_numpy(),
        identical=identical,
        duplicate_of=dup_of,
        contradicted=triple.isin(reversed_).to_numpy() & ~identical,
        length_diff=style["log_chars"].to_numpy(),
    )
    if split_col:
        table["split"] = df[split_col].to_numpy()

    near = pd.DataFrame(columns=["row_a", "row_b", "cosine"])
    if emb is not None and near_dup_threshold is not None:
        near = _near_duplicates(emb, near_dup_threshold)
        near = near[triple.to_numpy()[near["row_a"]] != triple.to_numpy()[near["row_b"]]]

    leakage = pd.DataFrame(columns=["prompt_hash", "splits", "n_rows", "prompt"])
    if split_col:
        g = table.assign(prompt=[p[:80] for p in prompts]).groupby("prompt_hash")
        agg = g.agg(splits=("split", lambda s: tuple(sorted(set(map(str, s))))),
                    n_rows=("split", "size"), prompt=("prompt", "first"))
        leakage = agg[agg["splits"].map(len) > 1].reset_index()

    lc = length_confound(PreferenceAudit(table), table["length_diff"].to_numpy())
    return DatasetAudit(data, table, near.reset_index(drop=True), leakage, lc, info,
                        columns=(chosen_col, rejected_col))


def _near_duplicates(emb: Sequence[np.ndarray], threshold: float, chunk: int = 2048) -> pd.DataFrame:
    unit = [e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12) for e in emb]
    v = (np.hstack(unit) / np.sqrt(len(unit))).astype(np.float32)
    a_idx, b_idx, sims = [], [], []
    for start in range(0, len(v), chunk):
        s = v[start : start + chunk] @ v.T
        i, j = np.nonzero(s >= threshold)
        i = i + start
        keep = j > i
        a_idx.append(i[keep]), b_idx.append(j[keep]), sims.append(s[i[keep] - start, j[keep]])
    return pd.DataFrame({"row_a": np.concatenate(a_idx), "row_b": np.concatenate(b_idx),
                         "cosine": np.concatenate(sims).astype(float)})


def _text(x, last_only: bool = True) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, np.ndarray):
        x = list(x)
    if isinstance(x, list) and x and all(isinstance(m, dict) and "content" in m for m in x):
        if last_only:
            return str(x[-1]["content"])
        return "\n".join(f"{m.get('role', '')}: {m['content']}" for m in x)
    return "" if x is None else str(x)


def _hash(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(p.strip() for p in parts).encode()).hexdigest()[:16]


def _is_hf_dataset(data) -> bool:
    return type(data).__module__.startswith("datasets") and hasattr(data, "select_columns")
