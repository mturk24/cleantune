import numpy as np
import pandas as pd
import pytest

from cleantune import DatasetAudit, audit_preference_dataset


@pytest.fixture(scope="module")
def dataset():
    """A text preference dataset with a lookup-table "embedding model".
    Response quality is linear in its embedding; 10% of labels flipped; plus
    planted identical pairs, exact duplicates, a reversed (contradicting)
    copy, near duplicates, and prompts leaking from train into test."""
    rng = np.random.default_rng(0)
    dim, n_prompts, per_prompt = 32, 400, 3
    w = rng.normal(size=dim)
    vec, rows = {}, []
    for i in range(n_prompts):
        prompt = f"Question {i}: explain topic {i % 37}."
        vec[prompt] = rng.normal(size=dim)
        for j in range(per_prompt):
            a, b = (f"Answer {i}.{j}.{k} " + "word " * int(rng.integers(5, 60)) for k in "ab")
            vec[a], vec[b] = rng.normal(size=dim), rng.normal(size=dim)
            good, bad = (a, b) if vec[a] @ w > vec[b] @ w else (b, a)
            flip = rng.random() < 0.10
            rows.append(dict(prompt=prompt, chosen=bad if flip else good, rejected=good if flip else bad,
                             split="test" if i >= 360 else "train", true_flip=flip))
    df = pd.DataFrame(rows)
    n = len(df)
    extra = [df.iloc[0].to_dict() | dict(rejected=df.iloc[0]["chosen"]),  # identical
             df.iloc[1].to_dict(), df.iloc[2].to_dict(),  # exact duplicates
             df.iloc[3].to_dict() | dict(chosen=df.iloc[3]["rejected"], rejected=df.iloc[3]["chosen"])]
    near = df.iloc[4].to_dict()
    near["chosen"] = near["chosen"] + "!"
    vec[near["chosen"]] = vec[df.iloc[4]["chosen"]] + 0.01 * rng.normal(size=dim)
    leak = df.iloc[5].to_dict() | dict(split="test", chosen="leaked a", rejected="leaked b")
    vec["leaked a"], vec["leaked b"] = rng.normal(size=dim), rng.normal(size=dim)
    df = pd.concat([df, pd.DataFrame(extra + [near, leak])], ignore_index=True)
    df.index = [f"id{k}" for k in range(len(df))]  # non-default index must survive

    calls = []

    def embed_fn(texts):
        calls.append(len(texts))
        return np.stack([vec[t] for t in texts])

    return df, embed_fn, calls, n


def test_audit_dataframe(dataset):
    df, embed_fn, calls, n = dataset
    report = audit_preference_dataset(df, embed_fn=embed_fn, split_col="split")
    assert isinstance(report, DatasetAudit)
    assert len(calls) == 1 and calls[0] == len(set(df.prompt) | set(df.chosen) | set(df.rejected))
    t = report.table
    assert len(t) == len(df)

    flags = t["suspected_flip"].to_numpy()[:n]
    truth = df["true_flip"].to_numpy()[:n].astype(bool)
    assert truth[flags].mean() > 0.7 and flags[truth].mean() > 0.6

    assert t.index[t["identical"]].tolist() == [n]
    assert t.loc[t["duplicate_of"] >= 0, "duplicate_of"].to_dict() == {n + 1: 1, n + 2: 2}
    assert set(t.index[t["contradicted"]]) == {3, n + 3}
    assert report.near_duplicates[["row_a", "row_b"]].values.tolist() == [[4, n + 4]]
    assert report.near_duplicates["cosine"].iloc[0] > 0.98
    assert report.split_leakage["n_rows"].tolist() == [6]  # all rows sharing prompt 1
    assert report.split_leakage["splits"].iloc[0] == ("test", "train")
    assert set(report.length_confound) >= {"share_flagged_rejected_longer", "spearman_p_chosen_length"}
    s = report.summary()
    assert s["identical"] == 1 and s["exact_duplicates"] == 2 and s["leaked_prompts"] == 1
    assert "flips" in repr(report)
    # Prompts here carry no preference signal, so "auto" drops the interactions.
    assert report.info["prompt_conditioning"] is False
    forced = audit_preference_dataset(df, embed_fn=embed_fn, prompt_conditioning=True)
    assert forced.info["oof_log_loss"]["conditioned"] > report.info["oof_log_loss"]["prompt_blind"]

    cleaned = report.clean()
    assert isinstance(cleaned, pd.DataFrame) and list(cleaned.columns) == list(df.columns)
    assert len(cleaned) == len(df) - s["flips"] - 3  # identical row and two duplicates
    assert not set(df.index[n:n + 3]) & set(cleaned.index)

    swapped = report.clean(swap_flips=True, drop_duplicates=False, drop_identical=False)
    assert len(swapped) == len(df)
    fl = t.index[t["suspected_flip"]]
    assert (swapped["chosen"].iloc[fl].to_numpy() == df["rejected"].iloc[fl].to_numpy()).all()
    assert (swapped["rejected"].iloc[fl].to_numpy() == df["chosen"].iloc[fl].to_numpy()).all()
    keep = t.index[~t["suspected_flip"]]
    assert (swapped["chosen"].iloc[keep].to_numpy() == df["chosen"].iloc[keep].to_numpy()).all()
    stricter = report.clean(drop_near_duplicates=True, drop_contradicted=True)
    assert not {df.index[3], df.index[n + 3], df.index[n + 4]} & set(stricter.index)
    assert set(stricter.index) < set(cleaned.index)


def test_audit_with_external_probs_and_chat_format(dataset):
    df, embed_fn, _, n = dataset
    chat = df.assign(chosen=[[{"role": "user", "content": p}, {"role": "assistant", "content": c}]
                             for p, c in zip(df.prompt, df.chosen)])
    p = np.full(len(df), 0.9)
    p[:5] = 0.01
    report = audit_preference_dataset(chat, p_chosen=p, near_dup_threshold=None)
    assert report.table.index[report.table["suspected_flip"]].tolist() == [0, 1, 2, 3, 4]
    assert report.table["identical"].sum() == 1  # last assistant message was compared
    assert report.near_duplicates.empty and report.split_leakage.empty
    with pytest.raises(ValueError):
        audit_preference_dataset(df)
    with pytest.raises(TypeError):
        audit_preference_dataset(df.to_dict("records"), p_chosen=p)


def test_audit_hf_dataset_roundtrip(dataset):
    datasets = pytest.importorskip("datasets")
    df, embed_fn, _, n = dataset
    ds = datasets.Dataset.from_pandas(df.drop(columns="true_flip"), preserve_index=False)
    report = audit_preference_dataset(ds, embed_fn=embed_fn, split_col="split")
    ref = audit_preference_dataset(df.reset_index(drop=True), embed_fn=embed_fn, split_col="split")
    pd.testing.assert_series_equal(report.table["p_chosen"], ref.table["p_chosen"])

    cleaned = report.clean()
    assert isinstance(cleaned, datasets.Dataset) and cleaned.features == ds.features
    assert len(cleaned) == len(ds) - report.summary()["flips"] - 3

    swapped = report.clean(swap_flips=True, drop_duplicates=False, drop_identical=False)
    fl = report.table.index[report.table["suspected_flip"]].tolist()
    assert swapped.select(fl)["chosen"] == ds.select(fl)["rejected"]
    other = [i for i in range(len(ds)) if i not in set(fl)][:20]
    assert swapped.select(other)["chosen"] == ds.select(other)["chosen"]


def test_audit_auto_picks_prompt_conditioning_when_it_helps():
    from test_preference import _prompt_dependent_pairs

    chosen, rejected, groups, prompt, flipped = _prompt_dependent_pairs()
    vec = {}

    def texts(name, arr):
        out = [f"{name} {i}" for i in range(len(arr))]
        vec.update(zip(out, arr))
        return out

    df = pd.DataFrame({"prompt": [f"prompt {g}" for g in groups],
                       "chosen": texts("c", chosen), "rejected": texts("r", rejected)})
    prompt = np.hstack([prompt, np.zeros((len(prompt), chosen.shape[1] - prompt.shape[1]))])
    vec.update({f"prompt {g}": prompt[i] for i, g in enumerate(groups)})
    report = audit_preference_dataset(df, embed_fn=lambda ts: np.stack([vec[t] for t in ts]),
                                      style_control=False, near_dup_threshold=None)
    assert report.info["prompt_conditioning"] is True
    f = report.table["suspected_flip"].to_numpy()
    assert flipped[f].mean() > 0.4 and f[flipped].mean() > 0.6
