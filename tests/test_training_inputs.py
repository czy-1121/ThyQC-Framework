import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "teacher"))


class TrainingInputsTest(unittest.TestCase):
    def test_gt_qdm_adds_valid_pseudo_samples_only_to_training(self):
        import run_gt_qdm_ablation as temporal

        labels = {task: classes[0] for task, classes in temporal.TASKS.items()}

        def row(name, split, source, **changes):
            return {
                "sample_id": name, "student_training": {"split": split}, "label_source": source,
                "student_label": labels, "input_paths": [f"{name}-{i}.png" for i in range(6)], **changes,
            }

        rows = [
            row("pseudo_duplicate", "train", "teacher_pseudo", original_sample_id="shared"),
            row("gold", "train", "doctor_gold", original_sample_id="shared"),
            row("pseudo", "train", "teacher_pseudo"),
            row("invalid_labels", "train", "teacher_pseudo", student_label={}),
            row("invalid_frames", "train", "teacher_pseudo", input_paths=["window.png"]),
            row("val_pseudo", "val", "teacher_pseudo"),
            row("test_pseudo", "test", "teacher_pseudo"),
            row("val_gold", "val", "doctor_gold"),
            row("test_gold", "test", "doctor_gold"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
            selected = temporal.load_gt_qdm_splits(path)
        self.assertEqual({split: [item["sample_id"] for item in values] for split, values in selected.items()},
                         {"train": ["gold", "pseudo"], "val": ["val_gold"], "test": ["test_gold"]})
        self.assertEqual(temporal.gt_qdm_input_paths(selected["train"][-1]),
                         ["pseudo-0.png", "pseudo-2.png", "pseudo-3.png", "pseudo-4.png", "pseudo-5.png"])

    def test_only_student_lora_and_task_heads_can_update(self):
        import train_student_kgkd as student
        from transformers import LlamaConfig, LlamaModel

        backbone = torch.nn.Module()
        backbone.config = SimpleNamespace(use_cache=True)
        backbone.language_model = LlamaModel(LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        ))
        backbone.vision_model = torch.nn.Linear(4, 4)
        backbone.multi_modal_projector = torch.nn.Linear(4, 4)
        with patch.object(student.AutoModel, "from_pretrained", return_value=backbone):
            model = student.InternVLQCClassifier("synthetic", lora_rank=2)
        trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        self.assertTrue(any(".lora_" in name for name in trainable))
        self.assertTrue(any(name.startswith("heads.") for name in trainable))
        self.assertEqual(trainable, {name for name in trainable if ".lora_" in name or name.startswith("heads.")})
        self.assertEqual(set(student.trainable_state_dict(model)), trainable)

    def test_sft_builder_uses_supplied_doctor_text_and_requires_all_tasks(self):
        from build_teacher_rationale_sft_dataset import DOCTOR_COLUMNS, build_rows
        from run_gt_qdm_ablation import TASKS

        text = {task: f"Synthetic physician observation {i}." for i, task in enumerate(TASKS)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "sheet.png"
            Image.new("RGB", (32, 32), "gray").save(image)
            identity = {"sample_id": "synthetic-source", "review_id": "synthetic-review"}
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({**identity, "input_paths": [str(image)]}), encoding="utf-8")
            labels = root / "labels.csv"
            with labels.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=[*identity, *DOCTOR_COLUMNS.values()])
                writer.writeheader()
                writer.writerow({**identity, **{column: TASKS[task][0] for task, column in DOCTOR_COLUMNS.items()}})
            explanations = root / "explanations.jsonl"
            record = {"review_id": identity["review_id"], "target_rationale": text}
            explanations.write_text(json.dumps(record), encoding="utf-8")
            result, = build_rows(labels, manifest, doctor_rationales_path=explanations)
            self.assertEqual(result["target_rationale"], text)
            self.assertEqual(json.loads(result["target_json"]), [text[task] for task in TASKS])
            self.assertEqual(result["supervision_provenance"], "physician_authored_rationale")
            text.pop("recommended_action")
            explanations.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recommended_action"):
                build_rows(labels, manifest, doctor_rationales_path=explanations)


if __name__ == "__main__":
    unittest.main()
