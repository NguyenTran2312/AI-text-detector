import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from configs.config import load_config
from src.artifacts import create_run, write_json_atomic


class ConfigArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config_path = self.root / "config.json"
        self.config = {
            "run_id": "offline-smoke",
            "paths": {"development": "data/development.jsonl", "final_test": "data/test.jsonl"},
            "development_ratios": {"train": 0.6, "validation": 0.2, "calibration": 0.2},
            "calibration_fpr_budget": 0.05,
            "output_root": "runs",
        }

    def load_config(self, overrides=None):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        return load_config(self.config_path, overrides or {})

    def test_invalid_config_fails_before_model_load(self):
        invalid_overrides = [
            ({"batch_size": 0}, "batch_size"),
            ({"accum_steps": -1}, "accum_steps"),
            ({"batch_size": True}, "batch_size"),
            ({"paths": {"test": "data/test.jsonl"}}, "paths"),
            ({"split_ids": {"test": ["test-id"]}}, "split_ids"),
            ({"development_ratios": {"train": 0.8, "validation": 0.2}}, "development_ratios"),
            (
                {"development_ratios": {"train": 0.7, "validation": 0.2, "calibration": 0.2}},
                "development_ratios",
            ),
            (
                {"development_ratios": {"train": 0.8, "validation": 0.3, "calibration": -0.1}},
                "development_ratios",
            ),
            ({"development_ratios": None}, "split"),
            ({"calibration_fpr_budget": None}, "calibration_fpr_budget"),
            ({"calibration_fpr_budget": -0.1}, "calibration_fpr_budget"),
            ({"calibration_fpr_budget": 1}, "calibration_fpr_budget"),
            ({"calibration_fpr_budget": True}, "calibration_fpr_budget"),
            ({"calibration_fpr_budget": float("nan")}, "calibration_fpr_budget"),
            ({"accums_steps": 2}, "accums_steps"),
            ({"run_id": "../escape"}, "run_id"),
        ]
        with patch.dict(sys.modules, {"torch": None, "transformers": None, "peft": None}):
            for overrides, message in invalid_overrides:
                with self.subTest(overrides=overrides):
                    with self.assertRaisesRegex(ValueError, message):
                        self.load_config(overrides)
            cfg = self.load_config({
                "development_ratios": None,
                "split_ids": {"train": ["train-a"], "validation": ["v"], "calibration": ["c"]},
                "calibration_fpr_budget": 0,
            })
            self.assertEqual(cfg.split_ids["train"], ("train-a",))
        self.assertFalse((self.root / "runs").exists())

    def git(self, repo, *args):
        result = subprocess.run(
            ["git", "-c", "core.autocrlf=false", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    def test_run_collision_and_provenance(self):
        repo = self.root / "repo"
        repo.mkdir()
        self.git(repo, "init")
        src = repo / "src"
        src.mkdir()
        tracked = src / "tracked.py"
        tracked.write_text("version = 1\n", encoding="utf-8")
        self.git(repo, "add", "src/tracked.py")
        private_code = "code-secret"
        self.git(
            repo, "-c", "user.name=Test Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-m", "fixture",
        )
        commit = self.git(repo, "rev-parse", "HEAD")
        tracked.write_text(f"version = 2  # {private_code}\n", encoding="utf-8")
        utils = repo / "utils"
        utils.mkdir()
        untracked = utils / "implementation.py"
        untracked.write_text("implementation = 1\n", encoding="utf-8")

        self.config["batch_size"] = 12
        cfg = self.load_config({"batch_size": 4})
        self.assertEqual(cfg.batch_size, 4)
        self.assertEqual(cfg.paths["final_test"], self.root / "data" / "test.jsonl")
        self.assertEqual(cfg.seed, 42)
        data = {"split_hash": "example", "records": [{"text": "private-data-text"}]}
        with patch("src.artifacts.PROJECT_ROOT", repo):
            run_dir = create_run(cfg, data)
            self.assertEqual(run_dir, self.root / "runs" / "offline-smoke")
            manifest_path = run_dir / "run_manifest.json"
            original = manifest_path.read_bytes()
            manifest = self.read_strict_json(manifest_path)
            self.assertEqual(manifest["config"]["batch_size"], 4)
            self.assertEqual(manifest["config"]["seed"], 42)
            self.assertEqual(manifest["config"]["output_root"], str(self.root / "runs"))
            self.assertEqual(manifest["code"]["commit"], commit)
            self.assertIs(manifest["code"]["dirty"], True)
            self.assertEqual(manifest["code"]["untracked_implementation_count"], 1)
            self.assertRegex(manifest["code"]["diff_sha256"], r"^[a-f0-9]{64}$")
            self.assertIn("python", manifest["environment"])
            self.assertRegex(manifest["data"]["manifest_sha256"], r"^[a-f0-9]{64}$")
            self.assertNotIn(private_code.encode(), original)
            self.assertNotIn(b"private-data-text", original)
            with self.assertRaises(FileExistsError):
                create_run(cfg, data)
            self.assertEqual(manifest_path.read_bytes(), original)

            for directory in ("outputs", ".venv", ".superpowers"):
                generated = repo / directory
                generated.mkdir()
                (generated / "generated.py").write_text("generated = True", encoding="utf-8")
            stable_run = create_run(self.load_config({"run_id": "generated-files"}), data)
            stable_manifest = self.read_strict_json(stable_run / "run_manifest.json")
            self.assertEqual(manifest["code"], stable_manifest["code"])

            untracked.write_text("implementation = 2\n", encoding="utf-8")
            other_dir = create_run(self.load_config({"run_id": "other"}), data)
            other_manifest = self.read_strict_json(other_dir / "run_manifest.json")
            self.assertNotEqual(
                manifest["code"]["diff_sha256"], other_manifest["code"]["diff_sha256"]
            )
            self.assertEqual(manifest["data"], other_manifest["data"])

            manifest_before = manifest_path.read_bytes()
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):
                        write_json_atomic(manifest_path, {"invalid": value})
                    self.assertEqual(manifest_path.read_bytes(), manifest_before)
            self.assertEqual(list(run_dir.iterdir()), [manifest_path])
            write_json_atomic(manifest_path, {"valid": None})
            self.assertEqual(self.read_strict_json(manifest_path), {"valid": None})

    def test_config_and_artifact_imports_are_stdlib_only(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [
                sys.executable, "-B", "-c",
                "import sys; "
                "sys.modules.update(dict.fromkeys(('torch','transformers','peft','pandas','sklearn','wandb'))); "
                "from configs.config import PipelineConfig, load_config; "
                "from src.artifacts import create_run, write_json_atomic; "
                "from ablation import run_experiments",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_help_has_no_execution_imports_or_writes(self):
        script = """
import os
import runpy
import sys


def reject_side_effect(event, args):
    if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        raise RuntimeError(f"unexpected file write: {args[0]}")
    if event in {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "socket.connect"}:
        raise RuntimeError(f"unexpected side effect: {event}")


sys.modules.update(dict.fromkeys((
    "ablation", "src.dataset", "pandas", "polars", "torch", "transformers",
    "sklearn", "wandb", "nltk", "lightgbm", "optuna", "groq",
)))
sys.addaudithook(reject_side_effect)
sys.argv = [sys.argv[1], "--help"]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        cli = Path(__file__).resolve().parents[1] / "cli.py"
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(cli)],
            cwd=self.root,
            env=dict(os.environ, PYTHONIOENCODING="cp1252"),
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage:", result.stdout)
        self.assertIn("--help", result.stdout)
        self.assertIn("Điều khiển Huấn luyện", result.stdout)
        self.assertEqual(list(self.root.iterdir()), [])

    @staticmethod
    def read_strict_json(path):
        def reject_constant(value):
            raise ValueError(value)

        return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


if __name__ == "__main__":
    unittest.main()
