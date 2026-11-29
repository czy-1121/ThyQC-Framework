# Synthetic ThyQC fixture

Generate six synthetic samples with geometric images, five task labels, mock teacher explanations and student probabilities. The fixture preserves the task and class order used in the training code.

```bash
python data/synthetic/make_fixture.py --out-dir outputs/synthetic
python -m unittest discover -s tests -p test_semantic_cost.py
```

From the repository root, run the evaluation interface with the released GT-QDM checkpoints.

```bash
python code/evaluate_thyqc.py --seed 42 \
  --features-dir outputs/synthetic \
  --labels outputs/synthetic/labels.csv \
  --output-dir outputs/synthetic/evaluation
```

The fixture is for file-format and pipeline checks. Its scores have no clinical or experimental interpretation.
