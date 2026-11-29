import ast
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def argparse_defaults(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        if not isinstance(node.args[0], ast.Constant):
            continue
        flag = node.args[0].value
        default = next((kw.value for kw in node.keywords if kw.arg == "default"), None)
        if default is not None:
            values[flag] = ast.literal_eval(default)
    return values


class ThyQCFrameworkTest(unittest.TestCase):
    def test_public_dataset_examples_are_synthetic(self):
        self.assertTrue((ROOT / "data" / "synthetic" / "make_fixture.py").is_file())
        self.assertTrue((ROOT / "data" / "synthetic" / "README.md").is_file())
        for name in ("anonymized_test", "anonymized_examples"):
            self.assertFalse((ROOT / "data" / name).exists())
        self.assertFalse((ROOT / "results" / "features").exists())

    def test_three_window_checkpoints_are_bundled(self):
        weight_root = ROOT / "weights" / "thyqc"
        for seed in (41, 42, 43):
            backbone = weight_root / f"seed{seed}_backbone_state.pt"
            size = backbone.stat().st_size
            if size < 200:
                pointer = backbone.read_text(encoding="ascii").splitlines()
                self.assertEqual(pointer[0], "version https://git-lfs.github.com/spec/v1")
                size = int(pointer[2].split()[-1])
            self.assertGreater(size, 1_000_000)
            self.assertFalse((weight_root / f"seed{seed}_gt_qdm_state.pt").exists())

    def test_teacher_code_is_present_without_teacher_assets(self):
        teacher_root = ROOT / "code" / "teacher"
        for name in (
            "build_teacher_rationale_sft_dataset.py",
            "train_teacher_rationale_adapter.py",
            "generate_teacher_structured_rationales.py",
            "rationale_semantic_rules.py",
            "audit_teacher_knowledge_packages.py",
        ):
            self.assertTrue((teacher_root / name).is_file())
        self.assertFalse(any(ROOT.glob("**/*teacher*.pt")))
        self.assertFalse(any(ROOT.glob("**/*rag*")))

    def test_stage1_defaults_match_reference_configuration(self):
        defaults = argparse_defaults(ROOT / "code" / "train_g2d_uot_thyqc_20260919.py")
        self.assertEqual(defaults["--lambda-prob"], 0.06)
        self.assertEqual(defaults["--lambda-g2d"], 1.8)
        self.assertEqual(defaults["--semantic-cost-mode"], "probability")
        self.assertEqual(defaults["--semantic-context-weight"], 2.0)
        self.assertEqual(defaults["--semantic-rationale-weight"], 1.0)
        self.assertEqual(defaults["--uot-loss-mode"], "transport")
        self.assertEqual(defaults["--clinical-eta"], 0)

    def test_stage2_defaults_match_reference_configuration(self):
        defaults = argparse_defaults(ROOT / "code" / "train_g2d_uot_gt_qdm_seed42_20260919.py")
        self.assertEqual(defaults["--lambda-prob"], 0.06)
        self.assertEqual(defaults["--lambda-g2d"], 1.8)
        self.assertEqual(defaults["--semantic-cost-mode"], "bank")
        self.assertEqual(defaults["--uot-loss-mode"], "transport")
        self.assertEqual(defaults["--clinical-eta"], 0)

    def test_seed_templates_use_same_objective(self):
        for path in (ROOT / "configs").glob("seed*.json"):
            config = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(config["lambda_prob"], 0.06)
            self.assertEqual(config["lambda_g2d"], 1.8)
            self.assertEqual(config["clinical_eta"], 0)
            if path.stem.endswith("stage1"):
                self.assertEqual(config["semantic_cost_mode"], "probability")
            else:
                self.assertEqual(config["semantic_cost_mode"], "bank")
                self.assertEqual(config["architecture"], "residual_gt_qdm_v1")
                self.assertEqual(config["init_state"], "")
                self.assertGreater(config["epochs"], 0)
                self.assertTrue(config["semantic_cost_bank"].endswith("semantic_cost_bank_probability_rationale_v2.pt"))
            self.assertEqual(config["uot_loss_mode"], "transport")

    def test_readme_uses_thyqc_framework_style(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Official implementation", readme)
        self.assertIn("github.com/czy-1121/ThyQC-Framework.git", readme)
        self.assertIn("## Evaluation", readme)
        self.assertIn("--semantic-cost-mode probability", readme)
        self.assertIn("--semantic-cost-mode bank", readme)
        self.assertNotIn("data/anonymized_test", readme)

    def test_generic_framework_file_names(self):
        self.assertTrue((ROOT / "code" / "evaluate_thyqc.py").is_file())
        self.assertTrue((ROOT / "run_inference.sh").is_file())
        self.assertFalse((ROOT / "code" / "evaluate_public.py").exists())
        self.assertFalse((ROOT / "run_formal_inference.sh").exists())

    def test_two_stage_pipeline_has_cache_builder(self):
        builder = ROOT / "code" / "build_g2d_gt_qdm_prob_cache_20260919.py"
        self.assertTrue(builder.is_file())
        for source in (ROOT / "code").glob("*.py"):
            self.assertNotIn("/root/", source.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
