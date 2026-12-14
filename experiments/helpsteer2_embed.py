"""Embed HelpSteer2-Preference prompts and responses (cached to data/helpsteer2/).

Three views per pair, so the validation can compare prompt-blind and
prompt-aware reward models:
  prompt.npy               the prompt alone
  resp_{1,2}.npy           each response alone
  prompt_resp_{1,2}.npy    "prompt + response", truncated from the front of the prompt

uv run --group experiments python experiments/helpsteer2_embed.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

OUT = Path("data/helpsteer2")
MODEL = "text-embedding-3-large"
MAX_CHARS = 24_000  # ~6k tokens, under the 8,191-token input limit


def load() -> pd.DataFrame:
    path = hf_hub_download("nvidia/HelpSteer2", "preference/preference.jsonl.gz", repo_type="dataset", local_dir=OUT)
    return pd.read_json(path, lines=True)


def prompt_plus(prompt: str, response: str) -> str:
    resp = response[-MAX_CHARS // 2 :] if len(response) > MAX_CHARS // 2 else response
    room = MAX_CHARS - len(resp) - 40
    p = prompt if len(prompt) <= room else "..." + prompt[-room:]
    return f"Prompt:\n{p}\n\nResponse:\n{resp}"


def clip(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[-MAX_CHARS:]


async def embed_all(texts: list[str], batch: int = 64, concurrency: int = 3) -> np.ndarray:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "https://us.api.openai.com/v1"), max_retries=8)
    sem = asyncio.Semaphore(concurrency)
    chunks = [texts[i : i + batch] for i in range(0, len(texts), batch)]
    out: list[np.ndarray | None] = [None] * len(chunks)

    async def one(i, chunk):
        async with sem:
            r = await client.embeddings.create(model=MODEL, input=[t if t.strip() else " " for t in chunk])
            out[i] = np.array([d.embedding for d in r.data], dtype=np.float32)

    await asyncio.gather(*(one(i, c) for i, c in enumerate(chunks)))
    return np.vstack(out)


def main():
    df = load()
    views = {
        "prompt": [clip(p) for p in df["prompt"]],
        "resp_1": [clip(r) for r in df["response_1"]],
        "resp_2": [clip(r) for r in df["response_2"]],
        "prompt_resp_1": [prompt_plus(p, r) for p, r in zip(df["prompt"], df["response_1"])],
        "prompt_resp_2": [prompt_plus(p, r) for p, r in zip(df["prompt"], df["response_2"])],
    }
    for name, texts in views.items():
        f = OUT / f"{name}.npy"
        if f.exists():
            print(f"{name}: cached")
            continue
        emb = asyncio.run(embed_all(texts))
        np.save(f, emb)
        print(f"{name}: {emb.shape}")


if __name__ == "__main__":
    main()
