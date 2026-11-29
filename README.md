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

The student backbone is [OpenGVLab/InternVL3_5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF). The student updates only its language-model LoRA parameters and task heads. See the [teacher setup](code/teacher/README.md) for local model, adapter and explanation files.

## Evaluation

Evaluation uses checkpoints trained with the four-frame residual head and user-supplied labels and raw student probability sequences. Save the new checkpoints under `outputs/seed{41,42,43}/gt_qdm/best_gt_qdm_state.pt` or pass the checkpoint root explicitly.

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

### 1. G2D-UOT student training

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
  --out-dir outputs/seed42/stage1 \
  --seed 42 \
  --validation-only
```

The main settings are `--semantic-context-weight 2.0` and `--semantic-rationale-weight 1.0`. Each task's generated explanation is encoded with the frozen InternVL language token embeddings and contributes to the cost rows for that task. The two physician options use teacher probabilities for both distillation losses on physician-reviewed samples. Use the original probability export in `--teacher-jsonl` to retain its confidence fields. A single file containing both probabilities and explanations can also be supplied to `--teacher-jsonl`.

Stage 1 updates the window student with probability distillation and G2D-UOT on its original window prediction. Sinkhorn solves the entropic unbalanced transport problem with generalized KL marginal relaxation. The outer `transport` loss is the batch mean of the transport work, `<plan, semantic cost>`. The main configuration uses only the probability-conditioned semantic matrix. The bank stores that matrix before any optional ablation cost is applied.

Add `--semantic-cost-only` to the stage 1 command to build `semantic_cost_bank_probability_rationale_v2.pt` without training. Use a fresh output directory to preserve previous runs. The cache manifest must cover every sample in the GT-QDM manifest, using matching sample identifiers. For distinct manifests, run the cache-only command with the GT-QDM manifest. Older caches require regeneration. The `fixed_jaccard` mode is available for the fixed-cost ablation.

### 2. Probability cache

```bash
python code/build_student_probability_cache.py \
  --model-path OpenGVLab/InternVL3_5-2B-HF \
  --checkpoint outputs/seed42/stage1/best_trainable_state.pt \
  --manifest data/private/manifest.jsonl \
  --out outputs/seed42/student_image_prob_cache.jsonl \
  --seed 42
```

### 3. GT-QDM training

```bash
python code/train_gt_qdm.py \
  --manifest data/private/manifest.jsonl \
  --prob-cache outputs/seed42/student_image_prob_cache.jsonl \
  --teacher-jsonl data/private/teacher_labels.jsonl \
  --semantic-cost-mode bank \
  --semantic-cost-bank outputs/seed42/stage1/semantic_cost_bank_probability_rationale_v2.pt \
  --clinical-eta 0 \
  --uot-loss-mode transport \
  --out-dir outputs/seed42/gt_qdm \
  --seed 42 \
  --validation-only
```

Stage 2 freezes the student by reading its cached raw softmax probabilities. The cache builder and trainer share the same manifest selection. Training includes physician labels and valid teacher pseudo-labels. Validation and testing use physician labels from their original splits. The GRU reads the four ordered frame vectors. Each task head projects the last hidden state to a logit residual and adds it to the window log probabilities. A finite floor handles zero probabilities. Weighted cross-entropy on the corrected logits updates the residual head. Window-only distillation values are computed once for diagnostics. Use a new residual checkpoint for evaluation or to resume stage 2.

Use seeds `41`, `42`, and `43` for the multi-seed experiment.

## Model weights

Provide the base model locally or use the model identifier in the student training command. The training commands write student checkpoints and run metrics under the specified local output directories.

## Citation

Citation information will be added with the paper release.

## License

This repository is released under the MIT License and is intended for research use. Third-party models and datasets remain subject to their original licenses and access conditions.
