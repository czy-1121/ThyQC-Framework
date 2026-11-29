# ThyQC

Official implementation of **ThyQC**, a multidimensional quality-control framework for continuous thyroid ultrasound acquisition. Generative-to-discriminative unbalanced optimal transport (G2D-UOT) transfers knowledge from a generative teacher to a compact discriminative student using task probabilities and generated task-specific semantic explanations. The global-temporal quality dynamics module (GT-QDM) integrates window-level predictions with ordered frame-wise probability trajectories to refine quality-control predictions.

## Installation

```bash
git clone https://github.com/czy-1121/ThyQC-Framework.git
cd ThyQC-Framework
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The student backbone is [OpenGVLab/InternVL3_5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF). The student updates only its language-model LoRA parameters and task heads. See the [teacher setup](code/teacher/README.md) for local model, adapter and explanation files.

## Evaluation

Evaluation uses checkpoints trained with the four-frame residual head and user-supplied labels and raw student probability sequences. Save GT-QDM checkpoints under `outputs/seed{41,42,43}/gt_qdm/best_gt_qdm_state.pt` or pass the checkpoint root explicitly.

```bash
python code/evaluate_thyqc.py --all-seeds \
  --checkpoint-root outputs \
  --features-dir data/private/evaluation \
  --labels data/private/evaluation/labels.csv
```

`run_inference.sh` accepts the same arguments. Predictions and task-level metrics default to `results/evaluation/`. A [synthetic example](data/synthetic/README.md) exercises the same file interfaces.

## Data format

Provide clinical data, manifests, teacher knowledge and per-sample probability files locally. See [Data Use](DATA_USE.md) for paths and schemas.

## Training

### G2D-UOT student training

```bash
python code/train_g2d_uot.py \
  --model-path OpenGVLab/InternVL3_5-2B-HF \
  --manifest data/private/manifest.jsonl \
  --teacher-jsonl data/private/teacher_labels.jsonl \
  --teacher-rationale-jsonl data/private/teacher_rationales.jsonl \
  --teacher-on-physician \
  --prob-teacher-on-physician \
  --semantic-cost-mode probability \
  --clinical-eta 0 \
  --uot-loss-mode transport \
  --out-dir outputs/seed42/student \
  --seed 42 \
  --validation-only
```

The main settings are `--semantic-context-weight 2.0` and `--semantic-rationale-weight 1.0`. Each task's generated explanation is encoded with the frozen InternVL language token embeddings and contributes to the cost rows for that task. The two physician options use teacher probabilities for both distillation losses on physician-reviewed samples. Use the original probability export in `--teacher-jsonl` to retain its confidence fields. A single file containing both probabilities and explanations can also be supplied to `--teacher-jsonl`.

The student-training command optimizes the student using probability distillation and G2D-UOT on window-level predictions. Sinkhorn solves the entropic unbalanced transport problem with generalized KL marginal relaxation. The outer `transport` loss is the batch mean of the transport work, `<plan, semantic cost>`. The main configuration uses only the probability-conditioned semantic matrix. The bank stores that matrix before any optional ablation cost is applied.

Add `--semantic-cost-only` to the student-training command to build `semantic_cost_bank_probability_rationale_v2.pt` without training. Use a fresh output directory to preserve previous runs. The cache manifest must cover every sample in the GT-QDM manifest, using matching sample identifiers. For distinct manifests, run the cache-only command with the GT-QDM manifest. The `fixed_jaccard` mode is available for the fixed-cost ablation.

### Student probability cache

```bash
python code/build_student_probability_cache.py \
  --model-path OpenGVLab/InternVL3_5-2B-HF \
  --checkpoint outputs/seed42/student/best_trainable_state.pt \
  --manifest data/private/manifest.jsonl \
  --out outputs/seed42/student_image_prob_cache.jsonl \
  --seed 42
```

### GT-QDM training

```bash
python code/train_gt_qdm.py \
  --manifest data/private/manifest.jsonl \
  --prob-cache outputs/seed42/student_image_prob_cache.jsonl \
  --teacher-jsonl data/private/teacher_labels.jsonl \
  --semantic-cost-mode bank \
  --semantic-cost-bank outputs/seed42/student/semantic_cost_bank_probability_rationale_v2.pt \
  --clinical-eta 0 \
  --uot-loss-mode transport \
  --out-dir outputs/seed42/gt_qdm \
  --seed 42 \
  --validation-only
```

The GT-QDM training command uses cached raw student probabilities while keeping the student parameters fixed. Training includes physician labels and valid teacher pseudo-labels. Validation and testing use physician labels from their original splits. The GRU processes four ordered frame vectors, and task-specific heads produce logit residuals that are added to the window log probabilities. Weighted cross-entropy on the corrected logits updates the GRU and residual task heads. Window-level distillation values are computed once for diagnostics. Use a four-frame residual GT-QDM checkpoint for evaluation or resuming GT-QDM training.

Use seeds `41`, `42`, and `43` for the multi-seed experiment.

## Model weights

Provide the base model locally or use the model identifier in the student training command. The training commands write student checkpoints and run metrics under the specified local output directories.

## Citation

Citation information will be added with the paper release.

## License

This repository is released under the MIT License and is intended for research use. Third-party models and datasets remain subject to their original licenses and access conditions.
