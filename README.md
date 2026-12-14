# cleantune

Confident learning for fine-tuning data: find flipped and noisy labels before
you train on them. Built on [cleanlab](https://github.com/cleanlab/cleanlab).

A fine-tuned model copies whatever is in its data. In preference datasets,
roughly 5-15% of pairs typically have chosen and rejected the wrong way round,
which teaches the model to prefer the worse answer.

## Preference pairs (DPO / reward-model data)

```python
from cleantune import reward_model_probs, find_flipped_pairs

p = reward_model_probs(chosen_emb, rejected_emb, groups=prompt_ids)  # out-of-fold
audit = find_flipped_pairs(p, pair_ids=ids)
audit.flips()         # reward model confidently prefers "rejected": review or swap
audit.ambiguous()     # near coin-flips: likely genuine ties, consider dropping
train = df[audit.clean_mask().to_numpy()]
```

`reward_model_probs` is a cheap linear Bradley-Terry model on response
embeddings. If you have a real reward model, train it in K folds and pass its
held-out P(chosen > rejected) instead. Pass `groups` (e.g. prompt ids) so
pairs sharing a prompt stay in the same fold.

The cutoff for "confidently wrong" comes from confident learning rather than a
hand-picked threshold: each pair is scored in both orientations, giving cleanlab
a symmetric two-class problem.

On synthetic data (`examples/flipped_pairs_demo.py`), with 10.7% of 1,200 pairs
flipped, `find_flipped_pairs` flags 133 with precision 0.88 and recall 0.91.

For pairs labeled by several raters (humans or LLM judges), including position
bias, see [judgelab](https://github.com/mturk24/judgelab).

## Roadmap

```
src/cleantune/
├── preference.py   ✅ flipped-pair detection for DPO / reward-model data
├── folds.py        ⬜ K-fold LoRA training, out-of-fold label-token probs
├── classify.py     ⬜ find_label_issues on classification-style fine-tunes
└── sft.py          ⬜ held-out loss outliers + near-duplicates
                       (a heuristic, not confident learning)
```

Next step: validate flipped-pair detection on real data. HelpSteer2-Preference
has 3-5 human annotators per pair, so one annotator's label can be audited
against the others.

## Development

```
uv sync
uv run pytest
```

## License

Apache-2.0. See [LICENSE](LICENSE).
