# Data Use

ThyQC's labels describe acquisition quality for thyroid ultrasound research. Keep clinical images, labels, case-level results, teacher outputs and caches in a local, authorized directory such as `data/private/`. Store trained weights and run metrics in your local output directory.

Use authorized clinical data for acquisition quality research. Patient re-identification, diagnosis, TI-RADS prediction, treatment and clinical decision-making are outside this use.

| Local input | Required fields |
| --- | --- |
| `data/private/manifest.jsonl` | Each row has `sample_id`, `input_paths`, `student_label` keyed by task, `student_training.split` and `label_source`. GT-QDM reads the first path as the window and the final four as ordered frames. It uses `doctor_gold`-prefixed rows in their declared splits and `teacher`-prefixed rows with all five valid task labels and the required paths in the training split. A physician row takes priority when the same sample appears twice within a split. |
| `data/private/teacher_package.jsonl` | Each row has a matching `sample_id`, `segment_id` or `review_id`, per-task class probabilities in `teacher_probabilities` or `probabilities`, and nonempty `structured_rationale` text for each task. The rationale JSONL may also be supplied separately. |
| `data/private/evaluation/labels.csv` | `anon_id` and one class label per task using the task names as column headers. |
| `data/private/evaluation/seed{41,42,43}_public_features.jsonl` | One record per matching `anon_id`. `token_probs` contains the window softmax followed by four ordered frame softmax vectors. Each vector contains all task probabilities in the training code's class order. Use direct student softmax outputs for the window and frames. |

See [the synthetic example](data/synthetic/README.md) to generate a small package with the expected ordering and identifiers.

For separate inputs, keep the original probabilities and confidence in `data/private/teacher_labels.jsonl` and write the generated `structured_rationale` records to `data/private/teacher_rationales.jsonl` with matching identifiers.
