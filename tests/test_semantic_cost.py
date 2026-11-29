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
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from g2d_uot_core import (probability_conditioned_semantic_cost,
                         unbalanced_sinkhorn_transport_discrepancy)


class SemanticCostTest(unittest.TestCase):
    def test_temporal_head_adds_residual_from_four_frames(self):
        from run_gt_qdm_ablation import ResidualTemporalHead, TASKS, split_flat_probs

        generator = torch.Generator().manual_seed(23)
        window = {task: torch.rand(2, len(classes), generator=generator) for task, classes in TASKS.items()}
        for probabilities in window.values():
            probabilities[0, 0] = 0
            probabilities /= probabilities.sum(-1, keepdim=True)
        flat = torch.cat(list(window.values()), dim=-1)
        frames = torch.rand(2, 4, flat.shape[-1], generator=generator)
        inputs = torch.cat((flat[:, None], frames), dim=1)
        head = ResidualTemporalHead()
        observed_frames = []
        hook = head.gru.register_forward_pre_hook(lambda _, args: observed_frames.append(args[0].detach()))
        try:
            with torch.no_grad():
                for layer in head.heads.values():
                    layer.weight.zero_()
                    layer.bias.zero_()
                identity = head(inputs)
                self.assertEqual(len(observed_frames), 1)
                torch.testing.assert_close(observed_frames[0], frames)
                for task in TASKS:
                    torch.testing.assert_close(F.softmax(identity[task], -1), window[task])
                    self.assertTrue(torch.isfinite(F.cross_entropy(identity[task], torch.zeros(2, dtype=torch.long))))

                for layer in head.heads.values():
                    layer.weight.fill_(0.125)
                    layer.bias.copy_(torch.arange(layer.out_features) * 0.25)
                corrected = head(inputs)
                base = split_flat_probs(flat.clamp_min(torch.finfo(flat.dtype).tiny).log())
                states, _ = head.gru(frames)
                for task in TASKS:
                    torch.testing.assert_close(corrected[task], base[task] + head.heads[task](states[:, -1]))
        finally:
            hook.remove()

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
        from train_g2d_uot import TASKS, load_teacher_rationale_bank, rationale_lookup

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
        import train_g2d_uot as stage1
        from g2d_uot_core import SEMANTIC_COST_BANK_FILENAME, load_semantic_cost_bank

        class SyntheticEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                generator = torch.Generator().manual_seed(17)
                self.embedding = torch.nn.Embedding.from_pretrained(
                    torch.randn(256, 12, generator=generator), freeze=False
                )
                self.window_logits = torch.nn.ParameterDict({
                    task: torch.nn.Parameter(torch.randn(len(classes), generator=generator))
                    for task, classes in stage1.TASKS.items()
                })
                language_model = SimpleNamespace(get_input_embeddings=lambda: self.embedding)
                self.backbone = SimpleNamespace(language_model=language_model)

            def forward(self, batch):
                size = len(batch["teacher_confidence"])
                return {task: logits.expand(size, -1) for task, logits in self.window_logits.items()}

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
            with (patch.object(sys, "argv", cli + ["--clinical-eta", "1"]),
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
            self.assertEqual(len(cost_bank), 2 * len(packages))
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
            aligned, _ = stage1.load_manifest_with_raw_teacher(
                manifest, teacher_bank, rationale_bank, teacher_on_physician=True,
                prob_teacher_on_physician=True, require_teacher_rationales=True,
            )
            self.assertEqual(aligned[0]["uot_targets"], first["semantic_teacher_probs"])
            self.assertEqual(aligned[0]["soft_targets"], first["semantic_teacher_probs"])
            _, pure = stage1.attach_sample_semantic_costs([first], model, tokenizer, 2.0, "probability")
            torch.testing.assert_close(pure[0], cost_bank["SYNTHETIC_00"])
            task = list(stage1.TASKS)[-1]
            first["teacher_rationales"][task] = "Changed synthetic action observation."
            _, changed = stage1.attach_sample_semantic_costs([first], model, tokenizer, 2.0, "probability")
            unchanged = cost_bank["SYNTHETIC_00"]
            task_start = unchanged.shape[0] - len(stage1.TASKS[task])
            torch.testing.assert_close(changed[0, :task_start], unchanged[:task_start])
            self.assertFalse(torch.allclose(changed[0, task_start:], unchanged[task_start:]))

            def collate(items):
                keys = ("semantic_cost", "teacher_confidence", "soft_targets", "uot_targets")
                return default_collate([{key: item[key] for key in keys} for item in items])

            training_dir = Path(temp) / "stage1_training"
            train_cli = cli[:-1] + ["--out-dir", str(training_dir), "--epochs", "1",
                                    "--samples-per-epoch", "2", "--batch-size", "2", "--validation-only",
                                    "--teacher-on-physician", "--prob-teacher-on-physician"]
            with (patch.object(sys, "argv", train_cli),
                  patch.object(stage1.AutoProcessor, "from_pretrained",
                               return_value=SimpleNamespace(tokenizer=tokenizer)),
                  patch.object(stage1.legacy, "InternVLQCClassifier", return_value=model),
                  patch.object(stage1.legacy, "evaluate", return_value=(
                      {"mean_macro_f1": 0.5, "mean_macro_auc": 0.5}, None, None, None
                  )),
                  patch.object(stage1, "G2DCollator", return_value=collate),
                  patch.object(torch.Tensor, "cuda", lambda tensor: tensor),
                  redirect_stdout(io.StringIO())):
                stage1.run()
            row = json.loads((training_dir / "history.json").read_text(encoding="utf-8"))[1]
            self.assertNotIn("train_cls", row)
            self.assertAlmostEqual(row["train_loss"], 0.06 * row["train_prob"] + 1.8 * row["train_g2d_uot"])

            import build_student_probability_cache as cache_builder
            from run_gt_qdm_ablation import flatten_probs, load_prob_cache

            cache_path = Path(temp) / "built_probability_cache.jsonl"
            fake_processor = MagicMock(image_token="<image>")
            fake_processor.side_effect = lambda **batch: {
                key: torch.zeros(len(batch["images"]), 1) for key in ("input_ids", "attention_mask", "pixel_values")
            }
            fake_student = MagicMock()
            fake_student.cuda.return_value.eval.return_value = fake_student
            fake_student.side_effect = lambda batch: {
                task: torch.arange(len(classes)).expand(len(batch["input_ids"]), -1)
                for task, classes in stage1.TASKS.items()
            }
            with (patch.object(sys, "argv", ["cache", "--model-path", "synthetic-encoder",
                                            "--checkpoint", str(training_dir / "best_trainable_state.pt"),
                                            "--manifest", str(manifest), "--out", str(cache_path)]),
                  patch.object(cache_builder.AutoProcessor, "from_pretrained", return_value=fake_processor),
                  patch.object(cache_builder.base, "InternVLQCClassifier", return_value=fake_student),
                  patch.object(cache_builder.base, "load_trainable_state", return_value={}),
                  redirect_stdout(io.StringIO())):
                cache_builder.run()
            image_probs = load_prob_cache(cache_path)
            self.assertEqual(set(image_probs), {p for row in stage1.clean.read_jsonl(manifest) for p in row["input_paths"]})

            stage2_out = Path(temp) / "seed42" / "gt_qdm"
            stage2_cli = [
                sys.executable, str(ROOT / "code" / "train_gt_qdm.py"),
                "--manifest", str(manifest), "--prob-cache", str(cache_path),
                "--teacher-jsonl", str(teacher), "--out-dir", str(stage2_out), "--epochs", "1",
                "--semantic-cost-mode", "bank", "--validation-only", "--semantic-cost-bank",
            ]
            from train_gt_qdm import run as run_stage2

            original_step = torch.optim.AdamW.step
            updates = []

            def record_step(optimizer, *args, **kwargs):
                params = [param for group in optimizer.param_groups for param in group["params"]]
                before = [param.detach().clone() for param in params]
                result = original_step(optimizer, *args, **kwargs)
                updates.append(any(not torch.equal(initial, param) for initial, param in zip(before, params)))
                return result

            with (patch.object(sys, "argv", stage2_cli[1:] + [str(bank_path)]),
                  patch.object(torch.optim.AdamW, "step", record_step),
                  redirect_stdout(io.StringIO())):
                run_stage2()
            self.assertEqual(updates, [True])
            config = json.loads((stage2_out / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["semantic_cost_mode"], "bank")
            self.assertEqual(config["teacher_hits"], {"train": 3, "val": 2, "test": 2})
            self.assertEqual(config["training_pseudo_count"], 1)
            history = json.loads((stage2_out / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history), 2)
            self.assertEqual(history[1]["train_loss"], history[1]["train_cls"])
            self.assertEqual(config["clinical_eta"], 0)
            train_manifest = [row for row in stage1.clean.read_jsonl(manifest)
                              if row["student_training"]["split"] == "train"]
            window = torch.stack([torch.from_numpy(flatten_probs(image_probs[row["input_paths"][0]]))
                                  for row in train_manifest])
            teacher_mass = torch.tensor([
                [p for task in stage1.TASKS for p in teacher_bank[row["sample_id"]]["probs"][task]]
                for row in train_manifest
            ])
            correct_cost = torch.stack([cost_bank[row["sample_id"]] for row in train_manifest])
            expected = unbalanced_sinkhorn_transport_discrepancy(teacher_mass, window, correct_cost)
            self.assertAlmostEqual(config["frozen_window_distillation"]["g2d_uot"], expected.item(), places=7)

            evaluation = subprocess.run(
                [sys.executable, str(ROOT / "code" / "evaluate_thyqc.py"), "--seed", "42",
                 "--checkpoint-root", temp, "--features-dir", str(fixture),
                 "--labels", str(fixture / "labels.csv"), "--output-dir", str(fixture / "evaluation")],
                capture_output=True, text=True,
            )
            self.assertEqual(evaluation.returncode, 0, evaluation.stderr)
            predictions = (fixture / "evaluation" / "seed42_predictions.csv").read_text(encoding="utf-8")
            self.assertEqual(len(predictions.splitlines()), len(packages) + 1)
            from run_gt_qdm_ablation import ResidualTemporalHead, TemporalHead

            old_checkpoint = Path(temp) / "legacy_temporal.pt"
            torch.save(TemporalHead().state_dict(), old_checkpoint)
            with self.assertRaisesRegex(ValueError, "four-frame residual architecture"):
                ResidualTemporalHead.from_checkpoint(old_checkpoint)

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
