# ThyQC

Official implementation of **ThyQC**, a multi-task quality-control framework for thyroid ultrasound. ThyQC transfers task probabilities and structured semantic knowledge from a generative teacher to a compact discriminative student through G2D-UOT, followed by GT-QDM temporal refinement.

## Installation

```bash
git clone https://github.com/czy-1121/ThyQC-Framework.git
cd ThyQC-Framework
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The student backbone is [OpenGVLab/InternVL3_5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF).

## Evaluation

Evaluation uses the released GT-QDM checkpoints and user-supplied labels and student probability sequences. Place the files in a local private directory or pass their locations explicitly. Fetch the checkpoints with `git lfs pull`.

```bash
python code/evaluate_thyqc.py --all-seeds \
  --features-dir data/private/evaluation \
  --labels data/private/evaluation/labels.csv
```

`run_inference.sh` accepts the same arguments. Predictions and task-level metrics default to `results/evaluation/`. A [synthetic example](data/synthetic/README.md) exercises the same file interfaces.

## Data format

Provide clinical data, manifests, teacher knowledge and per-sample probability files locally. See [Data Use](DATA_USE.md) for paths and schemas.

## Training

### 1. G2D-UOT student training

```bash
python code/train_g2d_uot_thyqc_20260919.py \
  --model-path OpenGVLab/InternVL3_5-2B-HF \
  --manifest data/private/manifest.jsonl \
  --teacher-jsonl data/private/teacher_labels.jsonl \
  --teacher-rationale-jsonl data/private/teacher_rationales.jsonl \
  --semantic-cost-mode probability \
  --out-dir outputs/seed42/stage1 \
  --seed 42 \
  --validation-only
```

The main settings are `--semantic-context-weight 2.0` and `--semantic-rationale-weight 1.0`. Each task's generated explanation is encoded with the frozen InternVL language token embeddings and contributes to the cost rows for that task. Use the original probability export in `--teacher-jsonl` to retain its confidence fields. A single file containing both probabilities and explanations can also be supplied to `--teacher-jsonl`.

Add `--semantic-cost-only` to the stage 1 command to build `semantic_cost_bank_probability_rationale_v2.pt` without training. Use a fresh output directory to preserve previous runs. The cache manifest must cover every sample in the GT-QDM manifest, using matching sample identifiers. For distinct manifests, run the cache-only command with the GT-QDM manifest. Older caches require regeneration. The `fixed_jaccard` mode is available for the fixed-cost ablation.

### 2. Probability cache

```bash
python code/build_g2d_gt_qdm_prob_cache_20260919.py \
  --model-path OpenGVLab/InternVL3_5-2B-HF \
  --checkpoint outputs/seed42/stage1/best_trainable_state.pt \
  --manifest data/private/manifest.jsonl \
  --out outputs/seed42/student_image_prob_cache.jsonl \
  --seed 42
```

### 3. GT-QDM training

```bash
python code/train_g2d_uot_gt_qdm_seed42_20260919.py \
  --manifest data/private/manifest.jsonl \
  --prob-cache outputs/seed42/student_image_prob_cache.jsonl \
  --teacher-jsonl data/private/teacher_labels.jsonl \
  --semantic-cost-mode bank \
  --semantic-cost-bank outputs/seed42/stage1/semantic_cost_bank_probability_rationale_v2.pt \
  --out-dir outputs/seed42/gt_qdm \
  --seed 42 \
  --validation-only
```

Use seeds `41`, `42`, and `43` for the multi-seed experiment. The public configuration templates illustrate the cache settings. The released historical weights and aggregate metrics retain their original values.

## Model weights

The released ThyQC weights are stored with Git LFS under `weights/thyqc/`. Teacher training and structured-rationale code is provided in `code/teacher/`; teacher weights and the private retrieval corpus are not distributed.

## Citation

Citation information will be added with the paper release.

## License

This repository is released under the MIT License and is intended for research use. Third-party models and datasets remain subject to their original licenses and access conditions.
