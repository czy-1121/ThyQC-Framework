# Synthetic ThyQC fixture

Generate six synthetic samples with geometric images, five task labels, mock teacher explanations and student probabilities. The fixture preserves the task and class order used in the training code.

```bash
python data/synthetic/make_fixture.py --out-dir outputs/synthetic
python -m unittest discover -s tests -p test_semantic_cost.py
```

The test builds a semantic cost bank with a synthetic frozen encoder, runs one residual training step, and uses the resulting checkpoint with the evaluation command. The fixture is for file-format and pipeline checks. Its scores have no clinical or experimental interpretation.
