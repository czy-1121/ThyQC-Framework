# Teacher code

This directory contains the final teacher structured-rationale preparation, adapter training, generation, semantic validation, and audit scripts used by ThyQC. Teacher checkpoints, private clinical data, and retrieval-corpus files are not distributed.

`generate_teacher_structured_rationales.py` writes `structured_rationale` keyed by the five task names and `teacher_probabilities` keyed by task and class. Pass the generated file to stage 1 as `--teacher-jsonl`, or as `--teacher-rationale-jsonl` when the probabilities are stored separately. The probability semantic-cost mode requires complete, usable explanations for the samples in its manifest.
