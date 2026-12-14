"""Offline contract tests; real GPU parity is a separate validation/calibration check."""
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from src.artifacts import _file_sha256, _json_sha256, read_json, save_detector, write_json_atomic
from src.contracts import PipelineConfig, Record
from src.inference import DETECTOR, export_encoder_bundle, _local_tokenizer
from src.model import build_detector
from src.serving import FrozenGpuDetector, _CudaScorer, _load_resources
from src.serving_bundle import (
    SELECTION_RULE, ValidationCandidate, export_gpu_package, load_gpu_package,
    rank_validation_candidates, runtime_dependencies, select_validation_artifact,
)
from tests.fixtures import offline_model, tiny_backbone_config


def tokenizer_fixture():
    words = ["<s>", "<pad>", "</s>", "<unk>", "human", "machine", "writing"]
    backend = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", pad_token="<pad>",
                                  eos_token="</s>", unk_token="<unk>", model_max_length=24)


class RecordingBackend:
    def __init__(self):
        self.batches = []
        self.invalid = False

    def __call__(self, batch):
        self.batches.append(tuple(batch["input_ids"].shape))
        return [float("nan") if self.invalid else (.8 if int(row[1]) == 5 else .2) for row in batch["input_ids"]]


class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.enterContext(offline_model())
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.session = self.root / "source"
        self.model_root = self.session / "training/arm-A-seed42/model"
        self.session.mkdir()
        checkpoint = self.root / "tiny.pt"
        model = build_detector(PipelineConfig(), tiny_backbone_config().to_dict(), None)
        save_detector(checkpoint, model)
        self.hashes = {role: _json_sha256(role) for role in ("train", "validation", "calibration")}
        self.completion = {"status": "complete", "parents": {"run_manifest_sha256": _json_sha256("run")},
                           "artifacts": {"selected_checkpoint_sha256": _file_sha256(checkpoint)}}
        protocol = {"schema_version": 1, "seeds": [42],
            "config": {"seed": 42, "loss_weighting": "natural", "run_id": "arm-A-seed42"},
            "data_manifest_sha256": _json_sha256("data"), "split_sha256": _json_sha256(self.hashes),
            "split_hashes": self.hashes, "training_completion": self.completion,
            "calibration": {"algorithm": "maximize_tpr_at_empirical_fpr_budget", "algorithm_version": 1, "fpr_budget": .05},
            "shortlist": [{"run_id": "arm-A-seed42", "checkpoint_sha256": _file_sha256(checkpoint),
                           "selected_epoch": 1, "selection_metric": "macro_f1", "validation_value": .5}]}
        bundle = export_encoder_bundle(self.model_root, checkpoint, tokenizer=tokenizer_fixture(), max_len=14, protocol=protocol)
        self.model_hash = bundle.manifest["model_hash"]
        self.validation = self.session / "A.validation.json"
        write_json_atomic(self.validation, {"model_hash": self.model_hash, "best_epoch": 1,
            "threshold05": {"mode": "threshold", "value": .5, "model_hash": self.model_hash,
                            "calibration_hash": self.hashes["validation"]},
            "fixed05_report": {"metrics": {"macro_f1": .5}},
            "evidence": {"split_sha256": self.hashes["validation"], "data_manifest_sha256": _json_sha256("data")},
            "scores": [{"id": f"v{i}", "label": label, "score": score}
                       for i, (label, score) in enumerate([(0,.1),(1,.9),(0,.8),(1,.2)])]})
        self.freeze_validation()
        self.threshold = self.session / "A.threshold.json"
        write_json_atomic(self.threshold, {"mode": "threshold", "value": .8, "budget": .05,
            "calibration_hash": self.hashes["calibration"], "model_hash": self.model_hash,
            "achieved_rates": {}, "algorithm_version": 1})
        self.freeze_threshold()
        self.spec = self.root / "candidates.json"
        write_json_atomic(self.spec, {"schema_version": 1, "selection_rule": SELECTION_RULE,
            "expected_arms": ["A"], "expected_seeds": [42],
            "candidates": [{"arm": "A", "seed": 42, "session": "source"}]})
        self.selection = select_validation_artifact(self.spec, self.root)
        self.package_path = self.root / "package"

    def freeze_validation(self):
        write_json_atomic(self.session / "selection_frozen.json", {
            "validation_outputs": {"A.validation.json": _file_sha256(self.validation)}})

    def freeze_threshold(self):
        write_json_atomic(self.session / "thresholds_frozen.json", {
            "rules": {"A": {"threshold_sha256": _file_sha256(self.threshold)}}})

    def export(self):
        # Native managed-training validation is independently tested by the existing suite and real GPU smoke.
        with patch("src.serving_bundle.verify_training_completion", return_value=self.completion) as native:
            package = export_gpu_package(self.package_path, self.selection)
            native.assert_called_once_with(self.model_root.parent)
            return package

    def service(self):
        backend = RecordingBackend()
        def resources(package):
            return _local_tokenizer(package.model_root / "tokenizer"), backend
        resource_patch = self.enterContext(patch("src.serving._load_resources", side_effect=resources))
        return FrozenGpuDetector(self.package_path), backend, resource_patch

    def test_select_mean_arm_then_seed_and_deterministic_ties(self):
        base = self.selection.selected
        candidates = [replace(base, arm=arm, seed=seed, metric=score)
                      for arm, values in (("A", [.9,.9,.9]), ("B", [.99,.8,.8]))
                      for seed, score in zip((42,43,44), values)]
        chosen = rank_validation_candidates(reversed(candidates))
        self.assertEqual(chosen.selected.id, "A-seed42")
        self.assertEqual(chosen.arm_means["A"], .9)
        for bad in (float("nan"), float("inf"), True, "wrong"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rank_validation_candidates([replace(base, metric=bad)])
        with self.assertRaisesRegex(ValueError, "same seeds"):
            rank_validation_candidates(candidates[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            rank_validation_candidates([base, base])

    def test_selection_does_not_read_threshold_or_test(self):
        original = read_json
        opened = []
        def guarded(path):
            opened.append(Path(path).name)
            if Path(path).name in {"A.threshold.json", "thresholds_frozen.json", "final_test.jsonl"}:
                raise AssertionError("selection read calibration/test decision evidence")
            return original(path)
        with patch("src.serving_bundle.read_json", side_effect=guarded):
            selected = select_validation_artifact(self.spec, self.root)
        self.assertEqual(selected.selected.id, "A-seed42")
        self.assertNotIn("thresholds_frozen.json", opened)

    def test_selection_rejects_wrong_role_metric_and_incomplete_matrix(self):
        payload = read_json(self.validation)
        payload["fixed05_report"]["metrics"]["macro_f1"] = .99
        write_json_atomic(self.validation, payload); self.freeze_validation()
        with self.assertRaisesRegex(ValueError, "does not replay"):
            select_validation_artifact(self.spec, self.root)
        payload["fixed05_report"]["metrics"]["macro_f1"] = .5
        payload["evidence"]["split_sha256"] = self.hashes["calibration"]
        write_json_atomic(self.validation, payload); self.freeze_validation()
        with self.assertRaisesRegex(ValueError, "binding mismatch"):
            select_validation_artifact(self.spec, self.root)
        spec = read_json(self.spec); spec["expected_seeds"] = [42,43]
        write_json_atomic(self.spec, spec)
        payload["evidence"]["split_sha256"] = self.hashes["validation"]
        write_json_atomic(self.validation, payload); self.freeze_validation()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            select_validation_artifact(self.spec, self.root)

    def test_package_preserves_bytes_and_is_portable(self):
        before = {_file_sha256(self.model_root / DETECTOR), _file_sha256(self.threshold)}
        package = self.export()
        self.assertEqual(package.threshold.value, .8)
        self.assertEqual((self.package_path / "threshold.json").read_bytes(), self.threshold.read_bytes())
        self.assertEqual(_file_sha256(package.model_root / DETECTOR), _file_sha256(self.model_root / DETECTOR))
        self.assertEqual(before, {_file_sha256(self.model_root / DETECTOR), _file_sha256(self.threshold)})
        moved = self.root / "moved"
        self.package_path.rename(moved)
        self.session.rename(self.root / "original-hidden")
        self.assertEqual(load_gpu_package(moved).manifest["model_hash"], self.model_hash)

    def test_export_fails_on_changed_validation(self):
        write_json_atomic(self.validation, {"changed": True})
        with self.assertRaisesRegex(ValueError, "validation evidence changed"):
            self.export()

    def test_foreign_threshold_and_nested_output_are_rejected(self):
        payload = read_json(self.threshold)
        payload["calibration_hash"] = self.hashes["validation"]
        write_json_atomic(self.threshold, payload); self.freeze_threshold()
        with self.assertRaisesRegex(ValueError, "calibration split"):
            self.export()
        self.package_path = self.model_root / "nested"
        with self.assertRaises(ValueError):
            self.export()

    def test_package_tampering_and_existing_destination_fail_closed(self):
        self.export()
        with self.assertRaises(FileExistsError):
            self.export()
        extra = self.package_path / "unexpected.txt"; extra.write_text("extra", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "member mismatch"):
            load_gpu_package(self.package_path)
        extra.unlink()
        path = self.package_path / "threshold.json"
        payload = read_json(path); payload["value"] = .1; write_json_atomic(path, payload)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_gpu_package(self.package_path)

    def test_runtime_rejects_cpu_fallback_dependency_and_code_drift(self):
        package = self.export()
        with patch("torch.cuda.is_available", return_value=False), patch("src.serving.load_detector") as load:
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                _load_resources(package)
            load.assert_not_called()
        with patch("src.serving.runtime_dependencies", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "dependency versions"):
                _load_resources(package)
        with patch("src.serving.serving_code_hashes", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "code differs"):
                _load_resources(package)

    def test_cache_inclusive_rule_order_batching_truncation_and_metadata_isolation(self):
        self.export()
        service, backend, resources = self.service()
        self.assertEqual(service.predict("machine writing").prediction, 1)
        self.assertEqual(service.predict("human writing").prediction, 0)
        long = service.predict("machine " * 40)
        self.assertTrue(long.truncated)
        self.assertEqual(long.input_tokens, 42)
        self.assertEqual(long.processed_tokens, 14)
        rows = tuple(Record(str(i), "machine" if i%2 else "human", i%2, "different", "metadata") for i in range(70))
        results = service.predict_records(rows)
        self.assertEqual([row.id for row in results], [row.id for row in rows])
        self.assertEqual([row.prediction for row in results], [i%2 for i in range(70)])
        self.assertEqual([shape[0] for shape in backend.batches[-3:]], [32,32,6])
        self.assertEqual(resources.call_count, 1)
        self.assertFalse(hasattr(results[0], "text"))
        self.assertEqual(service.predict_records(()), ())
        for text in (None, 123, "", "  "):
            with self.subTest(text=text), self.assertRaises(ValueError): service.predict(text)
        with self.assertRaises(ValueError): service.predict_records((rows[0],rows[0]))
        backend.invalid=True
        with self.assertRaises(FloatingPointError): service.predict("human")

    def test_reject_all_keeps_frozen_rule(self):
        payload=read_json(self.threshold); payload.update(mode="reject_all",value=None)
        write_json_atomic(self.threshold,payload); self.freeze_threshold()
        self.export()
        service,_,_=self.service()
        result=service.predict("machine")
        self.assertEqual(result.prediction,0)
        self.assertIsNone(result.threshold)

    def test_matmul_and_eval_guards_fail_before_gpu_execution(self):
        previous=torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision,previous)
        scorer=_CudaScorer(torch.nn.Linear(2,2))
        torch.set_float32_matmul_precision("medium")
        with self.assertRaisesRegex(RuntimeError,"matmul policy"):
            scorer({})
        torch.set_float32_matmul_precision("highest")
        with self.assertRaisesRegex(RuntimeError,"eval mode"):
            scorer({})


if __name__=="__main__":unittest.main()
