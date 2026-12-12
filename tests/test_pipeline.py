"""Exercise the supported pipeline with tiny local assets and synthetic records."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import AutoModel, PreTrainedTokenizerFast

import cli
from configs.config import load_config
from src.artifacts import (
    _file_sha256, _json_sha256, create_run, load_detector, save_detector, write_json_atomic,
)
from src.contracts import Record
from src.data import get_split
from src.dataset import tokenizer_sha256
from src.error_analysis import read_scored_output, run_error_analysis
from src.inference import load_bundle, score_records
from src.model import build_detector
from src.pipeline import freeze_model_bundle, load_prepared, run_train, verify_training_completion
from src.train import fit
from tests.fixtures import offline_model, tiny_backbone_config


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _tiny_tokenizer():
    words = ["<s>", "<pad>", "</s>", "<unk>", "human", "machine", "writing", "fixture"]
    backend = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", pad_token="<pad>",
        eos_token="</s>", unk_token="<unk>", model_max_length=24,
    )


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.previous_threads)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.prepared = cls.root / "prepared"
        cls.assets = cls.root / "original"
        cls.bundle = cls.root / "runs" / "test-pipeline" / "model"
        cls.calibrated = cls.root / "calibrated"
        cls.config = cls.root / "pipeline.json"
        cls.inputs = cls.root / "new-input.jsonl"
        cls.final_ids = ("test-2", "test-0", "test-1")
        cls.predict_ids = ("example-3", "example-1", "example-2")
        cls.tokenizer = _tiny_tokenizer()
        cls.tokenizer.save_pretrained(cls.assets)
        cls.backbone = tiny_backbone_config().to_dict()
        cls.backbone_file = cls.assets / "config.json"
        cls.backbone_file.write_text(json.dumps(cls.backbone), encoding="utf-8")
        paths = {}
        ids = {
            "train": ("train-1", "train-0", "train-2", "train-3"),
            "validation": ("val-1", "val-0"),
            "calibration": ("cal-1", "cal-0"),
            "final_test": cls.final_ids,
            "adaptation": ("adapt-0",),
        }
        for role, ordered_ids in ids.items():
            path = cls.root / f"{role}.jsonl"
            paths[role] = path.name
            _write_rows(path, [
                {
                    "id": record_id, "text": f"{'human' if index % 2 == 0 else 'machine writing'} {record_id}",
                    "label": index % 2 if role != "adaptation" else None, "group_id": record_id,
                }
                for index, record_id in enumerate(ordered_ids)
            ])
        _write_rows(cls.inputs, [
            {"id": record_id, "text": content} for record_id, content in zip(
                cls.predict_ids, ("machine writing", "human", "fixture writing human")
            )
        ])
        cls.config.write_text(json.dumps({
            "paths": paths, "split_ids": ids, "calibration_fpr_budget": 0.25,
            "output_root": "runs", "run_id": "test-pipeline", "epochs": 1,
            "batch_size": 2, "max_len": 14, "seed": 67,
        }), encoding="utf-8")
        with offline_model():
            cls.command("prepare", "--config", cls.config, "--output", cls.prepared)
            # Holdout shard is physically unavailable while training and calibration run.
            holdout = cls.prepared / "final_test.jsonl"
            parked = cls.root / "holdout.jsonl"
            holdout.rename(parked)
            try:
                cls.command(
                    "train", "--config", cls.config, "--prepared", cls.prepared,
                    "--tokenizer", cls.assets, "--backbone-config", cls.backbone_file,
                    "--allow-random-init",
                )
                with patch("src.train.fit", side_effect=AssertionError("calibration attempted training")):
                    cls.command("calibrate", "--bundle", cls.bundle, "--prepared", cls.prepared,
                                "--output", cls.calibrated)
            finally:
                parked.rename(holdout)

    @staticmethod
    def command(*args):
        with redirect_stdout(StringIO()):
            result = cli.main(list(map(str, args)))
        if result != 0:
            raise AssertionError(f"CLI returned {result}: {args}")

    def read_json(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_pipeline_smoke(self):
        events = self.root / "smoke-events"
        output = self.root / "smoke-predictions"
        for _ in range(2):
            self.command("evaluate", "--bundle", self.calibrated, "--prepared", self.prepared,
                         "--output", events)
        self.command("predict", "--bundle", self.calibrated, "--input", self.inputs, "--output", output)
        audits = sorted([
            self.read_json(path) for path in events.glob("*/evaluation.json")
        ], key=lambda item: item["event"]["prior_event_ids"])
        first, rerun = audits
        self.assertEqual(tuple(row["id"] for row in first["scores"]), self.final_ids)
        self.assertEqual(rerun["event"]["prior_event_ids"], [first["event"]["id"]])
        self.assertNotEqual(first["event"]["id"], rerun["event"]["id"])
        self.assertEqual(first["metrics"], rerun["metrics"])
        predictions = self.read_json(output / "predictions.json")
        self.assertEqual(tuple(row["id"] for row in predictions["scores"]), self.predict_ids)
        self.assertTrue(all("label" not in row for row in predictions["scores"]))
        self.assertEqual(
            (self.bundle / "protocol.json").read_bytes(),
            (self.calibrated / "protocol.json").read_bytes(),
        )
        _, frozen_rule, labeled_records = read_scored_output(
            events / first["event"]["id"] / "evaluation.json"
        )
        self.assertEqual(tuple(row.id for row in labeled_records), self.final_ids)
        _, _, unlabeled_records = read_scored_output(output / "predictions.json")
        self.assertIsNone(unlabeled_records)
        errors = run_error_analysis(
            events / first["event"]["id"] / "evaluation.json", self.root / "error-summary.json",
        )
        summary = self.read_json(errors)
        self.assertEqual(summary["threshold"]["model_hash"], frozen_rule.model_hash)
        self.assertEqual(summary["metrics"], first["metrics"])
        self.assertFalse((self.bundle / "threshold.json").exists())
        self.assertEqual(load_bundle(self.bundle).manifest["model_hash"],
                         load_bundle(self.calibrated).manifest["model_hash"])
        self.assertEqual(self.read_json(self.bundle.parent / "run_manifest.json")["initialization"]["kind"],
                         "random")

    def test_bundle_loads_offline(self):
        records = tuple(Record(record_id, text, None, record_id) for record_id, text in zip(
            self.predict_ids, ("machine writing", "human", "fixture writing human")
        ))
        clean = self.root / "standalone"
        clean.mkdir()
        portable = clean / "bundle"
        shutil.copytree(self.calibrated, portable)
        cache = clean / "empty-hub"
        shutil.copytree(self.bundle, cache)
        scores = score_records(load_bundle(portable), records)
        expected_output = self.root / "offline-expected"
        self.command("predict", "--bundle", portable, "--input", self.inputs, "--output", expected_output)
        shutil.rmtree(cache)
        # Hide both the training checkpoint and tokenizer source from the fresh process.
        originals = (self.assets, self.bundle.parent)
        parked = tuple(path.with_name(f"hidden-{path.name}") for path in originals)
        for location, parked_location in zip(originals, parked, strict=True):
            location.rename(parked_location)
        output = clean / "out"
        try:
            env = os.environ | {
                "HF_HOME": str(cache), "HF_HUB_CACHE": str(cache / "hub"),
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            }
            child = subprocess.run([sys.executable, "-B", "-c", dedent("""
                import sys
                import torch
                from tests.fixtures import offline_model
                from cli import main
                torch.set_num_threads(1)
                with offline_model():
                    raise SystemExit(main(sys.argv[1:]))
                """),
                "predict", "--bundle", str(portable), "--input", str(self.inputs),
                "--output", str(output),
            ], env=env, capture_output=True, text=True, timeout=45)
        finally:
            for location, parked_location in zip(originals, parked, strict=True):
                parked_location.rename(location)
        self.assertEqual(child.returncode, 0, child.stderr)
        actual = self.read_json(output / "predictions.json")["scores"]
        expected = self.read_json(expected_output / "predictions.json")["scores"]
        self.assertEqual([row["prediction"] for row in actual], [row["prediction"] for row in expected])
        self.assertEqual([row["id"] for row in actual], [item.id for item in scores])
        torch.testing.assert_close(
            torch.tensor([row["score"] for row in actual]),
            torch.tensor([item.score for item in scores]), atol=1e-6, rtol=1e-5,
        )

    def test_bundle_hash_mismatch(self):
        manifest = load_bundle(self.calibrated).manifest
        self.assertTrue({"detector.pt", "scoring.json", "tokenizer/tokenizer.json",
                         "protocol.json", "threshold.json"} <= manifest["files"].keys())
        copy = self.root / "corrupt"
        shutil.copytree(self.calibrated, copy)
        for name in manifest["files"]:
            path = copy / name
            with self.subTest(file=name):
                payload = path.read_bytes()
                path.write_bytes(payload + b"x")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    load_bundle(copy)
                path.write_bytes(payload)
        copied_rule = self.read_json(copy / "threshold.json")
        copied_rule["model_hash"] = "0" * 64
        (copy / "threshold.json").write_text(json.dumps(copied_rule), encoding="utf-8")
        manifest["files"]["threshold.json"] = sha256((copy / "threshold.json").read_bytes()).hexdigest()
        (copy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "threshold model identity"):
            load_bundle(copy)

    def test_nontraining_commands_cannot_train(self):
        with patch("src.train.fit", side_effect=AssertionError("attempted training")):
            self.command("evaluate", "--bundle", self.calibrated, "--prepared", self.prepared,
                         "--output", self.root / "nontrain-events")
            self.command("predict", "--bundle", self.calibrated, "--input", self.inputs,
                         "--output", self.root / "nontrain-prediction")
            stderr = StringIO()
            for args in (
                ["--is_threshold_only"],
                ["predict", "--bundle", str(self.bundle), "--input", str(self.inputs),
                 "--output", str(self.root / "missing-threshold")],
                ["evaluate", "--bundle", str(self.bundle), "--prepared", str(self.prepared),
                 "--output", str(self.root / "missing-final-threshold")],
                ["calibrate", "--bundle", str(self.bundle), "--prepared", str(self.prepared),
                 "--output", str(self.bundle / "nested-child")],
                ["predict", "--bundle", str(self.calibrated), "--input", str(self.inputs),
                 "--output", str(self.calibrated / "nested-result")],
            ):
                with redirect_stderr(stderr):
                    self.assertEqual(cli.main(args), 2)
            self.assertIn("calibrate", stderr.getvalue())
            self.assertIn("calibrated", stderr.getvalue())
        self.assertIn("outside the immutable input bundle", stderr.getvalue())

    def test_imports_and_help_have_no_side_effects(self):
        empty = self.root / "side-effects"
        empty.mkdir()
        source = Path(cli.__file__).resolve().parent
        child = subprocess.run([sys.executable, "-B", "-c", dedent("""
            import sys
            from importlib.abc import MetaPathFinder
            class BlockOptional(MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split(".")[0] in {"ablation", "torch", "transformers", "wandb", "matplotlib"}:
                        raise AssertionError(f"unexpected import {fullname}")
            sys.meta_path.insert(0, BlockOptional())
            import cli
            import src.inference, src.pipeline, src.plots, src.error_analysis
            import notebooks.eda, notebooks.data_augmentation
            for argv in (["--help"], *([command, "--help"] for command in
                         ("prepare", "train", "calibrate", "evaluate", "predict"))):
                assert cli.main(argv) == 0
            """)], cwd=empty, env=os.environ | {"PYTHONPATH": str(source)},
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(list(empty.iterdir()), [])

    def test_training_owns_resume_and_requires_explicit_random_init(self):
        cfg = load_config(self.config, {"run_id": "explicit-run"})
        data = load_prepared(self.prepared, ("train", "validation", "adaptation"))
        destination = self.root / "runs" / "explicit-run"
        with self.assertRaisesRegex(ValueError, "allow_random_init"):
            run_train(cfg, data, destination, tokenizer=self.tokenizer, backbone_config=self.backbone)
        self.assertFalse(destination.exists())
        with offline_model():
            first = run_train(cfg, data, destination, tokenizer=self.tokenizer,
                              backbone_config=self.backbone, allow_random_init=True)
            resumed = run_train(cfg, data, destination, resume_from=first.last_checkpoint,
                                tokenizer=self.tokenizer, backbone_config=self.backbone)
        self.assertEqual(first, resumed)
        checkpoint = torch.load(first.best_checkpoint, weights_only=True)
        reference = torch.load(next(self.bundle.parent.glob("best-epoch-*.pt")), weights_only=True)
        for key, tensor in checkpoint["state_dict"].items():
            torch.testing.assert_close(tensor, reference["state_dict"][key], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "owning run"):
            run_train(replace(cfg, run_id="other-run"), data, self.root / "other",
                      resume_from=first.last_checkpoint, tokenizer=self.tokenizer,
                      backbone_config=self.backbone)

    def test_managed_training_rejects_changed_rows_and_overlapping_groups(self):
        cfg = replace(load_config(self.config, {}), run_id=None)
        data = load_prepared(self.prepared, ("train", "validation"))
        train = get_split(data, "train")
        validation = get_split(data, "validation")
        changed = replace(train[0], text="substituted text", label=1 - train[0].label)
        shared_group = replace(train[0], group_id=validation[0].group_id)
        shared_digest = _json_sha256([asdict(row) for row in (shared_group, *train[1:])])
        group_manifest = data.manifest | {
            "split_hashes": data.manifest["split_hashes"] | {"train": shared_digest},
        }
        for case, altered, message in (
            ("changed-row", replace(data, records=(changed, *data.records[1:])), "train rows must match"),
            ("changed-order", replace(data, split_ids=data.split_ids | {
                "train": data.split_ids["train"][::-1],
            }), "train rows must match"),
            ("overlapping-groups", replace(
                data, records=(shared_group, *data.records[1:]), manifest=group_manifest,
            ), "train and validation groups overlap"),
        ):
            with self.subTest(case=case), offline_model():
                target = self.root / "runs" / case
                with patch("src.train._fit_run", side_effect=AssertionError("training started")):
                    with self.assertRaisesRegex(ValueError, message):
                        run_train(
                            cfg, altered, target, tokenizer=self.tokenizer,
                            backbone_config=self.backbone, allow_random_init=True,
                        )
                self.assertFalse(target.exists())

    def test_low_level_managed_fit_validates_rows_and_owner(self):
        cfg = replace(load_config(self.config, {}), run_id=None)
        data = load_prepared(self.prepared, ("train", "validation"))
        altered = replace(data, records=(replace(data.records[0], text="substituted"), *data.records[1:]))
        for case, fitted, owner_manifest, owner_cfg, require_owner, message in (
            ("explicit-owner", altered, data.manifest, cfg, True, "train rows must match"),
            ("initialized-owner", altered, data.manifest, cfg, False, "train rows must match"),
            ("different-manifest", data, data.manifest | {"fixture": "other preparation"}, cfg, True,
             "owning run data"),
            ("different-config", data, data.manifest, replace(cfg, seed=cfg.seed + 1), True,
             "owning run configuration"),
        ):
            with self.subTest(case=case), offline_model():
                owner = create_run(owner_cfg, owner_manifest, run_dir=self.root / "runs" / case,
                                   initialization={"kind": "random"})
                model = build_detector(cfg, self.backbone, None)
                with patch("src.train._fit_run", side_effect=AssertionError("training started")):
                    with self.assertRaisesRegex(ValueError, message):
                        fit(model, fitted, cfg, owner, tokenizer=self.tokenizer,
                            require_run_manifest=require_owner)
                self.assertFalse((owner / "last.pt").exists())

    def test_owned_fit_requires_initialization_tokenizer(self):
        data = load_prepared(self.prepared, ("train", "validation"))
        cfg = replace(load_config(self.config, {}), run_id=None, max_len=4)
        original, changed = _tiny_tokenizer(), _tiny_tokenizer()
        changed.truncation_side = "left"
        self.assertEqual(original.get_vocab(), changed.get_vocab())
        self.assertEqual(("right", "right"), (original.padding_side, changed.padding_side))
        text = get_split(data, "train")[0].text
        options = {"max_length": cfg.max_len, "truncation": True}
        self.assertNotEqual(original(text, **options)["input_ids"], changed(text, **options)["input_ids"])

        with TemporaryDirectory() as temp, offline_model():
            run = create_run(
                cfg, data.manifest, run_dir=Path(temp) / "owned",
                initialization={"kind": "random", "tokenizer_sha256": tokenizer_sha256(original)},
            )
            model = build_detector(cfg, self.backbone, None)
            with patch("src.train._fit_run", side_effect=AssertionError("training started")):
                with self.assertRaisesRegex(ValueError, "tokenizer.*owning run initialization"):
                    fit(model, data, cfg, run, tokenizer=changed)
            self.assertFalse((run / "last.pt").exists())
            result = fit(model, data, cfg, run, tokenizer=original)
            self.assertTrue(result.last_checkpoint.is_file())

    def test_selected_checkpoint_tokenizer_must_match_owner(self):
        data = load_prepared(self.prepared, ("train", "validation"))
        cfg = replace(load_config(self.config, {}), run_id=None, max_len=4)
        original, changed = _tiny_tokenizer(), _tiny_tokenizer()
        changed.truncation_side = "left"
        with TemporaryDirectory() as temp, offline_model():
            scratch = Path(temp)
            result = run_train(
                cfg, data, scratch / "owned", tokenizer=original,
                backbone_config=self.backbone, allow_random_init=True,
            )
            checkpoint = torch.load(result.last_checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(tokenizer_sha256(original), checkpoint["identity"]["tokenizer_sha256"])
            checkpoint["identity"]["tokenizer_sha256"] = tokenizer_sha256(changed)

            with self.subTest(stage="export"):
                stale = scratch / "export" / result.run_dir.name
                shutil.copytree(result.run_dir, stale)
                stale_result = replace(
                    result, run_dir=stale, best_checkpoint=stale / result.best_checkpoint.name,
                    last_checkpoint=stale / result.last_checkpoint.name,
                )
                torch.save(checkpoint, stale_result.last_checkpoint)
                with self.assertRaisesRegex(ValueError, "checkpoint tokenizer.*owning run initialization"):
                    freeze_model_bundle(cfg, data, stale_result, tokenizer=original)
                self.assertFalse((stale / "model").exists())

            with self.subTest(stage="completion"):
                bundle = freeze_model_bundle(cfg, data, result, tokenizer=original)
                self.assertEqual("complete", verify_training_completion(result.run_dir)["status"])
                torch.save(checkpoint, result.last_checkpoint)
                protocol_path = bundle.root / "protocol.json"
                protocol = self.read_json(protocol_path)
                completion = protocol["training_completion"]
                completion["artifacts"]["last_checkpoint_sha256"] = _file_sha256(result.last_checkpoint)
                write_json_atomic(protocol_path, protocol)
                manifest_path = bundle.root / "manifest.json"
                manifest = self.read_json(manifest_path)
                manifest["files"]["protocol.json"] = _file_sha256(protocol_path)
                write_json_atomic(manifest_path, manifest)
                with self.assertRaisesRegex(ValueError, "checkpoint tokenizer.*owning run initialization"):
                    verify_training_completion(result.run_dir)

    def test_cli_training_checks_preparation_config_without_holdout_shards(self):
        prepared = self.root / "training-only"
        prepared.mkdir()
        for name in ("manifest.json", "train.jsonl", "validation.jsonl"):
            shutil.copyfile(self.prepared / name, prepared / name)
        training = self.read_json(self.config)
        splits = training["split_ids"]
        swapped = splits | {"train": splits["validation"], "validation": splits["train"]}
        changed_paths = training["paths"] | {"train": "different-train.jsonl"}
        for name, fields, message in (
            ("conflicting-plan", {"split_ids": swapped}, "prepared split plan"),
            ("conflicting-paths", {"paths": changed_paths}, "prepared input paths"),
        ):
            with self.subTest(name=name), offline_model():
                config = self.root / f"{name}.json"
                config.write_text(json.dumps(training | fields | {"run_id": name}), encoding="utf-8")
                with patch("src.train._fit_run", side_effect=AssertionError("training started")):
                    with redirect_stderr(StringIO()) as stderr:
                        result = cli.main(list(map(str, (
                            "train", "--config", config, "--prepared", prepared,
                            "--tokenizer", self.assets, "--backbone-config", self.backbone_file,
                            "--allow-random-init",
                        ))))
                self.assertEqual(result, 2)
                self.assertIn(message, stderr.getvalue())
                self.assertFalse((self.root / "runs" / name).exists())

        config = self.root / "new-model-seed.json"
        config.write_text(json.dumps(training | {
            "run_id": "new-model-seed", "seed": training["seed"] + 1, "paths": {},
        }), encoding="utf-8")
        with offline_model():
            self.command(
                "train", "--config", config, "--prepared", prepared,
                "--tokenizer", self.assets, "--backbone-config", self.backbone_file,
                "--allow-random-init",
            )
        provenance = self.read_json(self.root / "runs" / "new-model-seed" / "run_manifest.json")
        self.assertEqual(provenance["config"]["seed"], training["seed"] + 1)
        self.assertEqual(provenance["initialization"]["seed"], training["seed"] + 1)

    def test_each_stage_reads_only_its_role_and_rejects_changed_shard(self):
        calibration = self.root / "calibration-only"
        evaluation = self.root / "evaluation-only"
        for destination, role in ((calibration, "calibration"), (evaluation, "final_test")):
            destination.mkdir()
            for name in ("manifest.json", f"{role}.jsonl"):
                shutil.copyfile(self.prepared / name, destination / name)
        self.command("calibrate", "--bundle", self.bundle, "--prepared", calibration,
                     "--output", self.root / "only-calibrated")
        self.command("evaluate", "--bundle", self.calibrated, "--prepared", evaluation,
                     "--output", self.root / "only-evaluated")
        with (evaluation / "final_test.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with redirect_stderr(StringIO()) as stderr:
            self.assertEqual(cli.main([
                "evaluate", "--bundle", str(self.calibrated), "--prepared", str(evaluation),
                "--output", str(self.root / "changed-evaluation"),
            ]), 2)
        self.assertIn("prepared shard hash mismatch", stderr.getvalue())

    def test_local_encoder_weights_and_training_only_custom_tokenizer(self):
        class CustomTokenizer:
            def __call__(self, *args, **kwargs):
                return self.delegate(*args, **kwargs)

            def pad(self, *args, **kwargs):
                return self.delegate.pad(*args, **kwargs)

            def training_fingerprint(self):
                return "synthetic word-level tokenizer with right padding"

        custom = CustomTokenizer()
        custom.delegate = _tiny_tokenizer()
        cfg = load_config(self.config, {"run_id": "local-weights", "training_mode": "frozen"})
        data = load_prepared(self.prepared, ("train", "validation"))
        destination = self.root / "runs" / "local-weights"
        initial = self.root / "initial.pt"
        with offline_model():
            encoder = AutoModel.from_config(tiny_backbone_config())
            torch.save(encoder.state_dict(), initial)
            result = run_train(
                cfg, data, destination, tokenizer=custom, backbone_config=self.backbone,
                initial_weights=initial,
            )
            restored = load_detector(result.best_checkpoint)
        initialization = self.read_json(destination / "run_manifest.json")["initialization"]
        self.assertEqual(initialization["kind"], "local-pretrained")
        self.assertEqual(initialization["weights_sha256"], sha256(initial.read_bytes()).hexdigest())
        for key, tensor in encoder.state_dict().items():
            torch.testing.assert_close(tensor, restored.transformer.state_dict()[key], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "built-in fast Transformers tokenizer"):
            freeze_model_bundle(cfg, data, result, tokenizer=custom)
        self.assertFalse((destination / "model").exists())

    def test_initial_weights_hash_matches_snapshot_used_for_training(self):
        cfg = load_config(self.config, {"run_id": "snapshotted-weights", "training_mode": "frozen"})
        data = load_prepared(self.prepared, ("train", "validation"))
        destination = self.root / "runs" / "snapshotted-weights"
        original = self.root / "original-weights.pt"
        replacement = self.root / "replacement-weights.pt"
        with offline_model():
            encoder = AutoModel.from_config(tiny_backbone_config())
            expected = encoder.state_dict()
            torch.save(expected, original)
            torch.save({
                key: value + 0.125 if value.is_floating_point() else value
                for key, value in expected.items()
            }, replacement)
            digest = sha256(original.read_bytes()).hexdigest()

            def replace_caller_path(cfg, backbone_config, weights):
                replacement.replace(original)
                return build_detector(cfg, backbone_config, weights)

            with patch("src.model.build_detector", side_effect=replace_caller_path) as build:
                result = run_train(
                    cfg, data, destination, tokenizer=self.tokenizer, backbone_config=self.backbone,
                    initial_weights=original,
                )
            build.assert_called_once()
            restored = load_detector(result.best_checkpoint)
        self.assertNotEqual(digest, sha256(original.read_bytes()).hexdigest())
        initialization = self.read_json(destination / "run_manifest.json")["initialization"]
        self.assertEqual(digest, initialization["weights_sha256"])
        for key, tensor in expected.items():
            torch.testing.assert_close(tensor, restored.transformer.state_dict()[key], atol=0, rtol=0)

    def test_detector_schema_requires_lora_alpha(self):
        path = self.root / "incomplete-detector.pt"
        checkpoint = torch.load(self.bundle / "detector.pt", weights_only=True)
        del checkpoint["model"]["detector_config"]["lora_alpha"]
        torch.save(checkpoint, path)
        with self.assertRaisesRegex(ValueError, "lora_alpha"):
            load_detector(path)

    def test_managed_checkpoint_pair_cannot_move_between_initializations(self):
        cfg = replace(load_config(self.config, {}), run_id=None, training_mode="frozen")
        data = load_prepared(self.prepared, ("train", "validation"))
        with offline_model():
            runs = []
            for seed, name in ((19, "first-owner"), (37, "second-owner")):
                torch.manual_seed(seed)
                initial = self.root / f"{name}-weights.pt"
                encoder = AutoModel.from_config(tiny_backbone_config())
                torch.save(encoder.state_dict(), initial)
                runs.append(run_train(
                    cfg, data, self.root / "runs" / name, tokenizer=self.tokenizer,
                    backbone_config=self.backbone, initial_weights=initial,
                ))
            source, target = runs
            for checkpoint in (source.best_checkpoint, source.last_checkpoint):
                shutil.copyfile(checkpoint, target.run_dir / checkpoint.name)

            with self.subTest(operation="resume"):
                with self.assertRaisesRegex(ValueError, "training identity mismatch"):
                    run_train(
                        cfg, data, target.run_dir, resume_from=target.last_checkpoint,
                        tokenizer=self.tokenizer, backbone_config=self.backbone,
                    )
            with self.subTest(operation="freeze"):
                copied_selection = replace(
                    source, run_dir=target.run_dir,
                    best_checkpoint=target.run_dir / source.best_checkpoint.name,
                    last_checkpoint=target.last_checkpoint,
                )
                with self.assertRaisesRegex(ValueError, "owning run identity mismatch"):
                    freeze_model_bundle(cfg, data, copied_selection, tokenizer=self.tokenizer)
                self.assertFalse((target.run_dir / "model").exists())

    def test_detector_schema_requires_complete_backbone_configuration(self):
        path = self.root / "incomplete-backbone.pt"
        cfg = replace(load_config(self.config, {}), training_mode="frozen")
        backbone = tiny_backbone_config(hidden_act="relu").to_dict()
        with offline_model():
            save_detector(path, build_detector(cfg, backbone, initial_weights=None))
            self.assertEqual(load_detector(path).transformer.config.hidden_act, "relu")
            checkpoint = torch.load(path, weights_only=True)
            del checkpoint["model"]["backbone_config"]["hidden_act"]
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "hidden_act"):
                load_detector(path)
