"""Does flipped-pair detection work on real preference data?

HelpSteer2-Preference (nvidia/HelpSteer2, preference/) has 9,125 response
pairs, each rated by 2-6 annotators on a -3..3 scale. Protocol:

1. For each pair with >= 3 annotators, pick one annotator at random (among
   those who expressed a preference) and treat their choice as the training
   label: "chosen" is the response they preferred.
2. The *other* annotators are the reference. The training label is "flipped"
   if a strict majority of the others' non-zero votes prefer the other
   response, "supported" if a strict majority agree, and "split" otherwise.
   "Clean flips" are the stricter case where all others (>= 2) disagree.
3. Run detection, then measure flag precision/recall against "flipped" on the
   non-split pairs, and AUROC of P(chosen > rejected) for identifying flips.

Precision has to be read against the base rate (the share of training labels
that the other annotators overturn), which is high here because a lot of real
preference noise is genuine disagreement rather than mistakes.

Embeddings come from helpsteer2_embed.py (data/helpsteer2/*.npy).

uv run --group experiments python experiments/helpsteer2_validate.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import cleantune as ct

DATA = Path("data/helpsteer2")
RES = Path("experiments/results")
SEEDS = range(5)


def build(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One training label per pair (a random annotator) plus leave-one-out truth."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, prefs in enumerate(df["all_preferences_unprocessed"]):
        s = np.array([p["strength"] for p in prefs])
        if len(s) < 3:
            continue
        voters = np.flatnonzero(s != 0)
        if len(voters) == 0:
            continue
        k = rng.choice(voters)
        label_prefers_2 = s[k] > 0
        others = np.delete(s, k)
        others = others[others != 0]
        agree = int(((others > 0) == label_prefers_2).sum())
        disagree = len(others) - agree
        status = "flipped" if disagree > agree else "supported" if agree > disagree else "split"
        rows.append({
            "idx": i,
            "chosen_is_2": bool(label_prefers_2),
            "status": status,
            "clean_flip": status == "flipped" and agree == 0 and disagree >= 2,
            "n_others": len(others),
        })
    return pd.DataFrame(rows)


def orient(lab: pd.DataFrame, a1: np.ndarray, a2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arrays indexed by response 1/2 -> chosen/rejected for these labels."""
    c2 = lab["chosen_is_2"].to_numpy()[:, None] if a1.ndim == 2 else lab["chosen_is_2"].to_numpy()
    x1, x2 = a1[lab["idx"]], a2[lab["idx"]]
    return np.where(c2, x2, x1), np.where(c2, x1, x2)


def score(lab: pd.DataFrame, p: np.ndarray, flags: np.ndarray, rej_longer: np.ndarray) -> dict:
    ok = (lab["status"] != "split").to_numpy()
    truth = (lab["status"] == "flipped").to_numpy()
    tp = (flags & truth & ok).sum()
    return {
        "base_flip_rate": truth[ok].mean(),
        "n_flagged": int(flags.sum()),
        "precision": tp / max((flags & ok).sum(), 1),
        "recall": tp / max(truth[ok].sum(), 1),
        "clean_flip_precision": (flags & lab["clean_flip"].to_numpy()).sum() / max((flags & ok).sum(), 1),
        "clean_flip_base": lab["clean_flip"].to_numpy()[ok].mean(),
        "auroc": roc_auc_score(truth[ok], -p[ok]),
        "flags_rejected_longer": rej_longer[flags].mean() if flags.any() else np.nan,
    }


def run_variant(name: str, lab: pd.DataFrame, p: np.ndarray, rej_longer: np.ndarray) -> dict:
    audit = ct.find_flipped_pairs(p, pair_ids=lab["idx"].to_numpy())
    flags = np.zeros(len(lab), bool)
    flags[np.searchsorted(lab["idx"].to_numpy(), audit.flips().index.to_numpy())] = True
    return {"variant": name, **score(lab, p, flags, rej_longer)}


def main():
    warnings.filterwarnings("ignore")
    df = pd.read_json(DATA / "preference/preference.jsonl.gz", lines=True)
    emb = {k: np.load(DATA / f"{k}.npy") for k in ("prompt", "resp_1", "resp_2", "prompt_resp_1", "prompt_resp_2")}
    len1 = df["response_1"].str.len().to_numpy()
    len2 = df["response_2"].str.len().to_numpy()

    # Annotators' own length preference, as context for the length diagnostics.
    s = df["preference_strength"].to_numpy()
    m = (s != 0) & (len1 != len2)
    print(f"Aggregate HelpSteer2 label prefers the longer response in {((s > 0) == (len2 > len1))[m].mean():.1%} of non-tie pairs\n")

    rows = []
    for seed in SEEDS:
        lab = build(df, seed).sort_values("idx").reset_index(drop=True)
        groups = lab["idx"].to_numpy()
        lc, lr = orient(lab, len1, len2)
        rej_longer = lr > lc
        variants = {}

        c, r = orient(lab, emb["resp_1"], emb["resp_2"])
        variants["response-only BT (v0.1 default)"] = ct.reward_model_probs(c, r, groups=groups, seed=seed)

        c, r = orient(lab, emb["prompt_resp_1"], emb["prompt_resp_2"])
        variants["prompt+response embeddings BT"] = ct.reward_model_probs(c, r, groups=groups, seed=seed)

        # Baseline: "longer is better", calibrated out of fold.
        dlog = np.log1p(lc) - np.log1p(lr)
        variants["length-only heuristic"] = ct.calibrate_probs(1 / (1 + np.exp(-dlog)), groups=groups, seed=seed)

        for extra_name, p in extra_variants(lab, emb, lc, lr, groups, seed, df).items():
            variants[extra_name] = p

        for name, p in variants.items():
            rows.append({"seed": seed, **run_variant(name, lab, np.asarray(p), rej_longer)})
        print(f"seed {seed}: {len(lab)} pairs, {lab['status'].value_counts().to_dict()}", flush=True)

    out = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    out.to_csv(RES / "helpsteer2_validation.csv", index=False)
    summary = out.drop(columns="seed").groupby("variant", sort=False).mean()
    print("\nMean over", len(SEEDS), "random annotator draws")
    print(summary.round(3).to_string())


def extra_variants(lab, emb, lc, lr, groups, seed, df) -> dict:
    """Variants that use the v0.2 API (prompt conditioning, style control)."""
    out = {}
    c, r = orient(lab, emb["resp_1"], emb["resp_2"])
    prompt = emb["prompt"][lab["idx"]]
    out["prompt-conditioned BT"] = ct.reward_model_probs(c, r, groups=groups, prompt_emb=prompt, seed=seed)
    tc, tr = orient(lab, df["response_1"].to_numpy(), df["response_2"].to_numpy())
    cov = ct.style_covariates(list(tc), list(tr))
    c2, r2 = orient(lab, emb["prompt_resp_1"], emb["prompt_resp_2"])
    out["prompt+response BT, style-controlled"] = ct.reward_model_probs(c2, r2, groups=groups, covariates=cov, seed=seed)

    # External scorer: an LLM judge's both-order rating (helpsteer2_llm_scorer.py), if available.
    from helpsteer2_llm_scorer import load_margins

    m = load_margins("gpt-6-luna")
    if m is not None:
        # response 2 minus response 1; pairs the judge never rated count as neutral
        margin2 = m.reindex(lab["idx"]).fillna(0.0).to_numpy()
        chosen_margin = np.where(lab["chosen_is_2"], margin2, -margin2)
        p_llm = ct.scorer_probs(chosen_scores=chosen_margin, rejected_scores=np.zeros_like(chosen_margin),
                                groups=groups, seed=seed)
        out["LLM judge (gpt-6-luna, both orders)"] = p_llm
        # Simple ensemble: average the LLM and embedding-model logits.
        p_emb = ct.reward_model_probs(c2, r2, groups=groups, seed=seed)
        out["LLM judge + embedding BT ensemble"] = ct.ensemble_disagreement({"llm": p_llm, "emb": p_emb})["p_mean"].to_numpy()
    return out


if __name__ == "__main__":
    main()
