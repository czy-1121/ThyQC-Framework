import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from g2d_uot_core import (probability_conditioned_semantic_cost,
                         unbalanced_sinkhorn_transport_discrepancy)


class SemanticCostTest(unittest.TestCase):
    def test_teacher_explanations_and_probabilities_both_change_cost(self):
        prototypes = torch.eye(3)
        probabilities = torch.tensor([[0.7, 0.3, 1.0]])
        first = torch.tensor([[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [2.0, 0.0, 0.0]]])
        second = first.clone()
        second[:, :2] = torch.tensor([1.0, 0.0, 0.0])
        original_cost = probability_conditioned_semantic_cost(
            prototypes, probabilities, rationale_embeddings=first
        )
        changed_text_cost = probability_conditioned_semantic_cost(
            prototypes, probabilities, rationale_embeddings=second
        )
        changed_probability_cost = probability_conditioned_semantic_cost(
            prototypes, torch.tensor([[0.2, 0.8, 1.0]]), rationale_embeddings=first
        )
        self.assertFalse(torch.allclose(original_cost[:, :2], changed_text_cost[:, :2]))
        torch.testing.assert_close(original_cost[:, 2], changed_text_cost[:, 2])
        self.assertFalse(torch.allclose(original_cost, changed_probability_cost))

        context = (probabilities / probabilities.sum(-1, keepdim=True)) @ prototypes
        source = F.normalize(
            prototypes + 2.0 * context[:, None] + probabilities[..., None] * F.normalize(first, dim=-1),
            dim=-1,
        )
        torch.testing.assert_close(original_cost, 1 - source @ prototypes.T)
        torch.testing.assert_close(
            probability_conditioned_semantic_cost(
                prototypes, probabilities, rationale_embeddings=first, rationale_weight=0.0
            ),
            1 - F.normalize(prototypes + 2.0 * context[:, None], dim=-1) @ prototypes.T,
        )

        target = torch.tensor([[0.28, 0.14, 0.58]], requires_grad=True)
        loss = unbalanced_sinkhorn_transport_discrepancy(probabilities, target, original_cost)
        loss.backward()
        self.assertTrue(torch.isfinite(target.grad).all())
        self.assertGreater(float(target.grad.norm()), 0.0)

    def test_teacher_package_uses_real_task_texts_and_reports_missing_task(self):
        from train_g2d_uot_thyqc_20260919 import TASKS, load_teacher_rationale_bank, rationale_lookup

        rationales = {task: f"Synthetic observation {i}" for i, task in enumerate(TASKS)}
        package = {
            "sample_id": "SYNTHETIC_01",
            "review_id": "SYNTHETIC_REVIEW_01",
            "structured_rationale": dict(reversed(list(rationales.items()))),
            "teacher_knowledge_usable": True,
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "teacher.jsonl"
            path.write_text(json.dumps(package), encoding="utf-8")
            bank = load_teacher_rationale_bank(path)
            result = rationale_lookup({"original_sample_id": "SYNTHETIC_01"}, bank)
            self.assertEqual(list(result.items()), list(rationales.items()))
            missing = list(TASKS)[-1]
            package["structured_rationale"][missing] = " "
            path.write_text(json.dumps(package), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, missing):
                rationale_lookup({"review_id": "SYNTHETIC_REVIEW_01"}, load_teacher_rationale_bank(path))
            package["structured_rationale"][missing] = rationales[missing]
            package["teacher_knowledge_usable"] = False
            path.write_text(json.dumps(package), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SYNTHETIC_REVIEW_01"):
                rationale_lookup({"review_id": "SYNTHETIC_REVIEW_01"}, load_teacher_rationale_bank(path))
            with self.assertRaisesRegex(ValueError, "SYNTHETIC_NO_MATCH"):
                rationale_lookup({"sample_id": "SYNTHETIC_NO_MATCH"}, bank)

    def test_synthetic_stage1_cache_passes_stage2_validation_and_trains(self):
        import train_g2d_uot_thyqc_20260919 as stage1
        from g2d_uot_core import SEMANTIC_COST_BANK_FILENAME, load_semantic_cost_bank

        class SyntheticEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                generator = torch.Generator().manual_seed(17)
                self.embedding = torch.nn.Embedding.from_pretrained(
                    torch.randn(256, 12, generator=generator), freeze=False
                )
                language_model = SimpleNamespace(get_input_embeddings=lambda: self.embedding)
                self.backbone = SimpleNamespace(language_model=language_model)

            def cuda(self):
                return self

        def tokenizer(texts, **kwargs):
            ids = torch.tensor([list(hashlib.blake2b(text.encode(), digest_size=4).digest()) for text in texts])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp) / "fixture"
            subprocess.run(
                [sys.executable, str(ROOT / "data" / "synthetic" / "make_fixture.py"),
                 "--out-dir", str(fixture)],
                check=True,
            )
            manifest = fixture / "manifest.jsonl"
            teacher = fixture / "teacher_package.jsonl"
            probability_file = fixture / "teacher_labels.jsonl"
            rationale_file = fixture / "teacher_rationales.jsonl"
            packages = [json.loads(line) for line in teacher.read_text(encoding="utf-8").splitlines()]
            probability_file.write_text("".join(
                json.dumps({"sample_id": row["sample_id"], "probabilities": row["teacher_probabilities"],
                            "min_confidence": 0.9}) + "\n" for row in packages
            ), encoding="utf-8")
            rationale_file.write_text("".join(
                json.dumps({key: value for key, value in row.items() if key != "teacher_probabilities"}) + "\n"
                for row in packages
            ), encoding="utf-8")
            stage1_out = Path(temp) / "stage1"
            model = SyntheticEncoder()
            cli = [
                "stage1", "--model-path", "synthetic-encoder", "--manifest", str(manifest),
                "--teacher-jsonl", str(probability_file), "--teacher-rationale-jsonl", str(rationale_file),
                "--out-dir", str(stage1_out),
                "--semantic-cost-mode", "probability", "--semantic-cost-only",
            ]
            with (patch.object(sys, "argv", cli),
                  patch.object(stage1.AutoProcessor, "from_pretrained",
                               return_value=SimpleNamespace(tokenizer=tokenizer)),
                  patch.object(stage1.legacy, "InternVLQCClassifier", return_value=model),
                  redirect_stdout(io.StringIO())):
                stage1.run()
            self.assertFalse(model.embedding.weight.requires_grad)
            self.assertIsNone(model.embedding.weight.grad)
            self.assertFalse((stage1_out / "semantic_cost_bank.pt").exists())

            bank_path = stage1_out / SEMANTIC_COST_BANK_FILENAME
            cost_bank = load_semantic_cost_bank(bank_path, stage1.TASKS)
            self.assertEqual(len(cost_bank), 12)
            self.assertFalse(torch.equal(cost_bank["SYNTHETIC_00"], cost_bank["SYNTHETIC_01"]))
            teacher_bank = stage1.clean.load_teacher_probability_bank(teacher)
            self.assertEqual(teacher_bank["SYNTHETIC_00"]["probs"],
                             stage1.clean.load_teacher_probability_bank(probability_file)["SYNTHETIC_00"]["probs"])
            rationale_bank = stage1.load_teacher_rationale_bank(teacher)
            rows, _ = stage1.load_manifest_with_raw_teacher(
                manifest, teacher_bank, rationale_bank, require_teacher_rationales=True
            )
            first = rows[0]
            self.assertNotEqual(first["semantic_teacher_probs"], first["uot_targets"])
            task = list(stage1.TASKS)[-1]
            first["teacher_rationales"][task] = "Changed synthetic action observation."
            _, changed = stage1.attach_sample_semantic_costs([first], model, tokenizer, 2.0, "probability")
            unchanged = cost_bank["SYNTHETIC_00"]
            task_start = unchanged.shape[0] - len(stage1.TASKS[task])
            torch.testing.assert_close(changed[0, :task_start], unchanged[:task_start])
            self.assertFalse(torch.allclose(changed[0, task_start:], unchanged[task_start:]))

            stage2_out = Path(temp) / "stage2"
            stage2_cli = [
                sys.executable, str(ROOT / "code" / "train_g2d_uot_gt_qdm_seed42_20260919.py"),
                "--manifest", str(manifest), "--prob-cache", str(fixture / "student_image_prob_cache.jsonl"),
                "--teacher-jsonl", str(teacher), "--out-dir", str(stage2_out), "--epochs", "1",
                "--semantic-cost-mode", "bank", "--validation-only", "--semantic-cost-bank",
            ]
            training = subprocess.run(stage2_cli + [str(bank_path)], capture_output=True, text=True)
            self.assertEqual(training.returncode, 0, training.stderr)
            config = json.loads((stage2_out / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["semantic_cost_mode"], "bank")
            self.assertEqual(config["teacher_hits"], {"train": 2, "val": 2, "test": 2})
            history = json.loads((stage2_out / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history), 2)
            self.assertGreater(history[1]["train_g2d_uot"], 0)

            obsolete = Path(temp) / "semantic_cost_bank.pt"
            torch.save({"costs": cost_bank}, obsolete)
            failed = subprocess.run(stage2_cli + [str(obsolete)], capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Regenerate with stage 1", failed.stderr)

            payload = torch.load(bank_path, weights_only=True)
            for key in ("SYNTHETIC_00", "SYNTHETIC_REVIEW_00"):
                del payload["costs"][key]
            torch.save(payload, bank_path)
            failed = subprocess.run(stage2_cli + [str(bank_path)], capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("covering the GT-QDM samples", failed.stderr)

            payload["metadata"]["task_classes"].reverse()
            torch.save(payload, bank_path)
            with self.assertRaisesRegex(ValueError, "task/class order"):
                load_semantic_cost_bank(bank_path, stage1.TASKS)


if __name__ == "__main__":
    unittest.main()
