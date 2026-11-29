# Teacher code

The rationale adapter uses a local LLaVA-Med model in LLaVA-NeXT format and an initial classification adapter in PEFT format. Install the repository requirements, including `accelerate` and `bitsandbytes`, in a PyTorch environment with a CUDA device that supports 4-bit quantization. Keep teacher inputs and generated outputs in authorized local directories.

## Prepare physician supervision

Place the physician annotation CSV and explanations in `data/private/`. The CSV contains `review_id`, `sample_id`, and five columns named `doctor_<task>`. The manifest matches those IDs to the window image. Each line of `doctor_rationales.jsonl` contains `review_id`, `sample_id`, or `segment_id` and a `target_rationale` object with one nonempty physician-authored string per task. Use `review_id` for explanations tied to a specific review. See the [synthetic fixture](../../data/synthetic/README.md) for sample input files.

```bash
python code/teacher/build_teacher_rationale_sft_dataset.py \
  --csv data/private/doctor_labels.csv \
  --manifest data/private/manifest.jsonl \
  --doctor-rationales-jsonl data/private/doctor_rationales.jsonl \
  --out outputs/teacher/physician_rationale_sft.jsonl \
  --audit-out outputs/teacher/sft_audit.json
```

## Train and export

Put the base model and processor files in `models/local/teacher-base` and the initial PEFT adapter in `models/local/classification-adapter`. The initial classification export `data/private/teacher_labels.jsonl` contains matching sample identifiers, `raw_prediction` or `teacher_label`, and `probabilities` keyed by task and class.

```bash
python code/teacher/train_teacher_rationale_adapter.py \
  --model-dir models/local/teacher-base \
  --initial-adapter models/local/classification-adapter \
  --dataset outputs/teacher/physician_rationale_sft.jsonl \
  --out-dir outputs/teacher

python code/teacher/generate_teacher_structured_rationales.py \
  --model-dir models/local/teacher-base \
  --adapter-dir outputs/teacher/best_rationale_adapter \
  --manifest data/private/manifest.jsonl \
  --teacher-jsonl data/private/teacher_labels.jsonl \
  --out data/private/teacher_rationales.jsonl
```

`generate_teacher_structured_rationales.py` writes `structured_rationale` keyed by the five task names and `teacher_probabilities` keyed by task and class. Pass the generated file to stage 1 as `--teacher-jsonl`, or as `--teacher-rationale-jsonl` when the probabilities are stored separately. The probability semantic-cost mode requires complete, usable explanations for the samples in its manifest.
