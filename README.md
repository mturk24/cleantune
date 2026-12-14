# cleantune

Confident learning for fine-tuning data: find flipped and noisy labels before
you train on them. Built on [cleanlab](https://github.com/cleanlab/cleanlab).

A fine-tuned model copies whatever is in its data. In preference (DPO /
reward-model) datasets, some pairs have chosen and rejected the wrong way
round, which teaches the model to prefer the worse answer. cleantune scores
every pair with an out-of-sample P(chosen > rejected), calibrates it, and lets
confident learning decide which pairs are confidently mislabeled.

## One-call audit

```python
from cleantune import audit_preference_dataset

report = audit_preference_dataset(
    ds,                          # pandas DataFrame or datasets.Dataset
    prompt_col="prompt", chosen_col="chosen", rejected_col="rejected",
    embed_fn=my_embed,           # list[str] -> np.ndarray, any provider
    split_col="split",           # optional: checks prompt leakage across splits
)
report                           # summary counts
report.flips()                   # suspected flips, most confident first
report.ambiguous()               # near-ties: likely subjective, not errors
report.near_duplicates           # row pairs with near-identical prompt + responses
report.split_leakage             # prompts that appear in more than one split
report.length_confound           # do the flags just mean "rejected is longer"?
train = report.clean()           # same type as the input; swap_flips=True to swap instead of drop
```

The audit also flags chosen == rejected, exact duplicate rows, and
contradicted pairs (the same two responses preferred both ways). Folds are
grouped by prompt hash. Cells can be strings or chat-format message lists.
`pip install cleantune[datasets]` for `datasets.Dataset` input.

## Building blocks

```python
from cleantune import (reward_model_probs, find_flipped_pairs, calibrate_probs,
                       style_covariates, length_confound)

cov = style_covariates(chosen_texts, rejected_texts)    # length + markdown differences
p = reward_model_probs(chosen_emb, rejected_emb, groups=prompt_ids,
                       prompt_emb=prompt_emb,            # prompt-dependent preferences
                       covariates=cov)                   # score the style-controlled residual
audit = find_flipped_pairs(p, pair_ids=ids)
length_confound(audit, cov["log_chars"])                 # warns if flags track length
```

- `reward_model_probs` is a linear Bradley-Terry model on embeddings, fit out
  of fold. By default it only sees `phi(chosen) - phi(rejected)`, so it can
  learn just one global preference direction (verbosity, formatting). With
  `prompt_emb` it adds low-rank prompt x response interaction features so the
  preferred direction can depend on the prompt. You can also embed
  `prompt + response` together and pass those embeddings.
- `covariates` (chosen minus rejected, e.g. `style_covariates`) are fit jointly
  and then removed from the score, so flags reflect preference beyond length
  and formatting.
- Probabilities are temperature-scaled out of fold by default. Confident
  learning's threshold is the mean P(chosen), so calibration matters.
  `calibrate_probs` does the same for any external scorer.
- Pairs within `ambiguous_margin` of 0.5 are never flagged, so an
  uninformative scorer flags nothing instead of half the data.

### Stronger scorers

Frozen embeddings are the weakest option. Anything that produces a held-out
score per pair can be plugged in instead:

```python
from cleantune import calibrate_probs
from cleantune.scorers import scorer_probs, HFRewardModel, dpo_implicit_margins, ensemble_disagreement

rm = HFRewardModel("Skywork/Skywork-Reward-V2-Llama-3.1-8B")   # pip install cleantune[hf]
p_rm = scorer_probs(rm, prompts, chosen, rejected, groups=prompts)            # calibrated
p_judge = scorer_probs(chosen_scores=s_c, rejected_scores=s_r, groups=prompts)
p_dpo = calibrate_probs(dpo_implicit_margins(pi_c, pi_r, ref_c, ref_r, beta=0.1), groups=prompts)
ens = ensemble_disagreement({"rm": p_rm, "judge": p_judge, "dpo": p_dpo})
report = audit_preference_dataset(ds, p_chosen=ens["p_mean"].to_numpy(), embed_fn=my_embed)
```

`ensemble_disagreement` reports where scorers split; those pairs are better
treated as subjective than as flips. ArmoRM works with
`HFRewardModel("RLHFlow/ArmoRM-Llama3-8B-v0.1", trust_remote_code=True)`.
Scores must be out of sample: a reward model or DPO policy trained on this
dataset has memorized its labels, flips included.

## Synthetic results

`examples/flipped_pairs_demo.py` (each setting has 10% random flips):

| Setting | Model | Flagged | Precision | Recall |
|---|---|---|---|---|
| Global preference, 1,200 pairs | default | 120 | 0.93 | 0.87 |
| Preference depends on prompt, 2,000 pairs | prompt-blind | 0 | n/a | 0.00 |
| | `prompt_emb` | 290 | 0.47 | 0.71 |
| Annotators reward length, 1,500 pairs | no covariates | 166 | 0.78 | 0.40 |
| | `covariates=length` | 200 | 0.96 | 0.59 |

In the length setting, ground truth is "chosen has lower true quality"
(random flips plus labels decided by length). Without covariates, 25 flags
are concise-but-correct chosen answers; with them, 4. Measured against the
random flips only, the controlled model's precision is lower (0.51 vs 0.67),
because it also flags labels that the annotators' length bias got wrong. If
you consider that bias legitimate, don't control for length.

## Results on real data: HelpSteer2-Preference

`experiments/helpsteer2_*.py`. HelpSteer2-Preference has 9,125 response
pairs rated by 2-6 annotators each. For the 8,407 pairs with at least 3
annotators, one annotator chosen at random supplies the training label; it
counts as *flipped* when most of the other annotators prefer the other
response. 18% of training labels are flipped by that definition, and 20% of
pairs are split (no majority) and excluded from precision. Mean over 5
random draws:

| Scorer | Flagged | Precision | Recall | AUROC | Flags with longer rejected |
|---|---|---|---|---|---|
| *base rate* | | *0.18* | | | |
| linear BT on response embeddings | 1,045 | 0.29 | 0.20 | 0.64 | 66% |
| linear BT on prompt + response embeddings | 1,115 | 0.30 | 0.21 | 0.65 | 70% |
| same, `prompt_emb` conditioning | 1,024 | 0.30 | 0.20 | 0.65 | 64% |
| same, style-controlled (`covariates`) | 951 | 0.28 | 0.17 | 0.63 | 46% |
| LLM judge (GPT-6 Luna, -3..3 rating, both orders) | 2,128 | 0.35 | **0.46** | 0.72 | 35% |
| LLM judge + embedding BT (`ensemble_disagreement`) | 854 | **0.49** | 0.25 | **0.76** | 51% |
| "longer is better" heuristic | 298 | 0.11 | 0.02 | 0.59 | 100% |

Embeddings: OpenAI text-embedding-3-large. The LLM judge cost about $4.

- Confident learning works on real data, and the scorer is what limits it.
  With frozen embeddings, flags are only 1.6x as likely as a random pair to
  be overturned, and two-thirds of them are "the rejected answer was longer";
  style control cuts that to 46% at a small cost in precision. An LLM judge
  more than doubles recall, and combining it with the embedding model gives
  the best precision (2.7x the base rate).
- Even the best setting flags many pairs the other annotators side with.
  Part of that is the reference itself: "the other annotators" are 1-4
  people, so a single rater's disagreement can decide the truth label. Use
  flags as a review queue, not as automatic swaps.
- Prompt conditioning did not help here, probably because 8,400 pairs give
  few examples per prompt type.

## Limitations and when not to use it

- **Most real preference noise is disagreement, not flips.** When annotators
  genuinely differ, there is no correct orientation to recover. Expect many
  ambiguous pairs, and treat flags as candidates for review, not ground truth.
- **Validated on one real dataset so far** (HelpSteer2-Preference, above),
  and not yet tied to downstream training gains: whether dropping or
  swapping flags improves a DPO or reward model run is untested.
- **The scorer's blind spots become the audit's blind spots.** A linear model
  on embeddings sees style far better than correctness. Use `covariates`,
  check `length_confound`, and prefer a strong reward model for anything that
  hinges on factual or reasoning quality.
- **Prompt conditioning needs data.** Interaction features overfit on small
  datasets or when prompts carry little preference signal; the audit's
  default `prompt_conditioning="auto"` keeps them only if they improve
  out-of-fold log loss.
- **Consider a noise-robust loss instead.** If you only need robustness rather
  than an itemized list of bad pairs, conservative DPO (cDPO; `label_smoothing`
  in TRL's `DPOConfig`) is a simple baseline that assumes a flip rate without
  removing anything. Compare against it before filtering.

For pairs labeled by several raters (humans or LLM judges), including position
bias, see [judgelab](https://github.com/mturk24/judgelab).

## Roadmap

```
src/cleantune/
├── preference.py   ✅ flipped-pair detection, calibration, style control
├── scorers.py      ✅ external reward models, DPO margins, ensembles
├── audit.py        ✅ one-call dataset audit (pandas / HF datasets)
├── folds.py        ⬜ K-fold LoRA training, out-of-fold label-token probs
├── classify.py     ⬜ find_label_issues on classification-style fine-tunes
└── sft.py          ⬜ held-out loss outliers + near-duplicates
                       (a heuristic, not confident learning)
```

## Development

```
uv sync
uv run pytest
```

Optional extras: `datasets` (HF `Dataset` input) and `hf` (adds
`transformers` and `torch` for `HFRewardModel`).

## License

Apache-2.0. See [LICENSE](LICENSE).
