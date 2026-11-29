# Synthetic ThyQC fixture

Generate seven synthetic samples with geometric images, five task labels, mock teacher explanations and student probabilities. The training split includes a synthetic teacher pseudo-label. `doctor_labels.csv` and `doctor_rationales.jsonl` illustrate the local physician SFT inputs. All fixture text and images are synthetic.

```bash
python data/synthetic/make_fixture.py --out-dir outputs/synthetic
python -m unittest discover -s tests -p test_semantic_cost.py
```

The test builds a semantic cost bank with a synthetic frozen encoder, builds the GT-QDM cache, runs one residual training step, and evaluates the resulting checkpoint. The fixture is for file-format and pipeline checks. Its scores have no clinical or experimental interpretation.
