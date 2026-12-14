"""LLM-judge scores for HelpSteer2-Preference pairs, as an external scorer.

The judge rates each pair on HelpSteer2's own -3..3 scale (negative = the
first-shown response is better) in both display orders; the two ratings are
averaged into one margin per pair, oriented as "response 2 minus response 1".
Cached to data/helpsteer2/llm_<model>.jsonl (resumable).
helpsteer2_validate.py picks the scores up as an extra variant.

uv run --group experiments python experiments/helpsteer2_llm_scorer.py --model gpt-6-luna
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

import pandas as pd

DATA = Path("data/helpsteer2")
SYSTEM = (
    "You are comparing two responses to the same conversation. Judge which response is more helpful "
    "overall: correctness, instruction following, completeness, clarity, and appropriate length. "
    "Think briefly, then output a final rating on its own line as [[R]] where R is an integer from -3 to 3: "
    "-3 = Response A is much better, -2 = A is better, -1 = A is slightly better, 0 = equally good, "
    "1 = B is slightly better, 2 = B is better, 3 = B is much better."
)


def user_msg(prompt: str, a: str, b: str) -> str:
    return (
        f"[Conversation]\n{prompt}\n\n[Response A]\n{a}\n[End of Response A]\n\n"
        f"[Response B]\n{b}\n[End of Response B]"
    )


def parse(text: str) -> int | None:
    # Models sometimes write a Unicode minus (U+2212) or en dash instead of "-".
    text = (text or "").replace("\u2212", "-").replace("\u2013", "-")
    found = re.findall(r"\[\[\s*([+-]?[0-3])\s*\]\]", text)
    return int(found[-1]) if found else None


async def main_async(model: str, concurrency: int):
    from openai import AsyncOpenAI

    df = pd.read_json(DATA / "preference/preference.jsonl.gz", lines=True)
    keep = df["all_preferences_unprocessed"].map(len) >= 3
    out = DATA / f"llm_{model}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("rating") is not None:
                done.add((r["idx"], r["order"]))
    todo = [(i, o) for i in df.index[keep] for o in ("12", "21") if (i, o) not in done]
    print(f"{model}: {len(done)} done, {len(todo)} to run", flush=True)

    client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "https://us.api.openai.com/v1"), max_retries=6)
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    tokens = {"in": 0, "out": 0, "n": 0, "err": 0}

    async def one(i, order):
        r1, r2 = df.at[i, "response_1"], df.at[i, "response_2"]
        a, b = (r1, r2) if order == "12" else (r2, r1)
        rec = {"idx": int(i), "order": order, "model": model}
        async with sem:
            try:
                res = await client.responses.create(
                    model=model, instructions=SYSTEM, input=user_msg(df.at[i, "prompt"], a, b),
                    reasoning={"effort": "medium"}, max_output_tokens=16000,
                )
                rating = parse(res.output_text)
                # Orient as "response 2 minus response 1".
                rec["rating"] = None if rating is None else (rating if order == "12" else -rating)
                rec["text_tail"] = (res.output_text or "")[-200:]
                tokens["in"] += res.usage.input_tokens
                tokens["out"] += res.usage.output_tokens
            except Exception as e:
                rec.update(rating=None, error=f"{type(e).__name__}: {str(e)[:200]}")
                tokens["err"] += 1
        async with lock:
            tokens["n"] += 1
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if tokens["n"] % 2000 == 0:
                print(f"  {tokens['n']}/{len(todo)} ({tokens['err']} errors)", flush=True)

    await asyncio.gather(*(one(i, o) for i, o in todo))
    print(f"done: {tokens}", flush=True)


def load_margins(model: str) -> pd.Series | None:
    """Mean of the two orientation-corrected ratings per pair (index = row idx), or None."""
    f = DATA / f"llm_{model}.jsonl"
    if not f.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines()])
    d = d.dropna(subset=["rating"]).drop_duplicates(["idx", "order"], keep="last")
    return d.groupby("idx")["rating"].mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--concurrency", type=int, default=48)
    args = ap.parse_args()
    asyncio.run(main_async(args.model, args.concurrency))
