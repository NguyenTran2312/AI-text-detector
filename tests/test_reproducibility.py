"""Reproduce finalized stage evidence using the offline pipeline and synthetic records."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ablation import _plan_candidates, run_experiments
from src import error_analysis, pipeline
from src.artifacts import _file_sha256, _json_sha256, read_json, write_json_atomic
from src.baselines import fit_baseline
from src.contracts import PipelineConfig, Record
from src.data import prepare_data
from src.error_analysis import read_scored_output
from src.evaluate import evaluate_scores
from src.inference import load_bundle, score_records
from tests.fixtures import offline_model, tiny_backbone_config
from tests.test_evaluation import calibrate, labeled, scored
from tests.test_pipeline import _tiny_tokenizer, _write_rows


class ReproducibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.prepared = cls.root / "prepared"
        cls.run_dir = cls.root / "fit"
        cls.model = cls.run_dir / "model"
        cls.calibrated = cls.root / "calibrated"
        rows_by_role = {
            "train": ("Archive notebook", "Synthesized overview", "Parish chronicle", "Generic framework"),
            "validation": ("Restored watercolor", "Automated workshop"),
            "calibration": ("Personal recollection", "Simulated playbook"),
            "final_test": ("Railway station", "Machine writing", "Local garden", "Generated protocol"),
        }
        paths, split_ids = {}, {}
        for role, texts in rows_by_role.items():
            paths[role] = cls.root / f"{role}.jsonl"
            split_ids[role] = tuple(f"{role}-{index}" for index in range(len(texts)))
            _write_rows(paths[role], [
                {"id": row_id, "text": text, "label": index % 2, "source": "fixture",
                 "document_id": "shared-human-document" if role == "final_test" and index % 2 == 0 else row_id}
                for index, (row_id, text) in enumerate(zip(split_ids[role], texts, strict=True))
            ])
        cls.cfg = PipelineConfig(
            paths=paths, split_ids=split_ids, output_root=cls.root / "experiments",
            seed=6, epochs=1, batch_size=2, max_len=12, calibration_fpr_budget=.25,
        )
        pipeline.run_prepare(cls.cfg, cls.prepared)
        cls.data = pipeline.load_prepared(cls.prepared, pipeline.TRAIN_ROLES)
        tokenizer = _tiny_tokenizer()
        with offline_model():
            trained = pipeline.run_train(
                cls.cfg, cls.data, cls.run_dir, tokenizer=tokenizer,
                backbone_config=tiny_backbone_config().to_dict(), allow_random_init=True,
            )
            pipeline.freeze_model_bundle(cls.cfg, cls.data, trained, tokenizer=tokenizer)
            pipeline.run_calibrate(cls.model, cls.prepared, cls.calibrated)
            cls.evaluation = pipeline.run_evaluate(cls.calibrated, cls.prepared, cls.root / "events")

    def test_metrics_recompute_from_saved_scores(self):
        scores, threshold, records = read_scored_output(self.evaluation)
        payload = read_json(self.evaluation)
        direct = evaluate_scores(scores, records, threshold)
        self.assertEqual(asdict(direct), {name: payload[name] for name in asdict(direct)})
        self.assertEqual((2, 2), (direct.counts["human_records"], direct.counts["machine_records"]))
        self.assertEqual("group_provenance_unverified", direct.undefined_reasons["intervals.fpr"])
        trusted = evaluate_scores(scores, records, threshold, groups_trustworthy=True)
        self.assertEqual("group_bootstrap", trusted.subgroups["source"]["fixture"]["metrics"]["intervals"]["tpr"]["method"])
        self.assertEqual(trusted, evaluate_scores(
            scores[::-1], records[::-1], threshold, groups_trustworthy=True,
        ))
        self.assertTrue(hasattr(error_analysis, "verify_evaluation_completion"))
        verify = error_analysis.verify_evaluation_completion
        # The standalone report can be audited without a local scoring bundle or raw data.
        with TemporaryDirectory() as temp:
            copy = Path(temp) / "saved.json"
            copy.write_bytes(self.evaluation.read_bytes())
            self.assertEqual(direct, verify(copy))
            for missing in ("evaluation_completion", "threshold", "scores", "counts", "event"):
                with self.subTest(missing=missing):
                    write_json_atomic(copy, {key: item for key, item in payload.items() if key != missing})
                    with self.assertRaisesRegex(ValueError, "completion|evidence"):
                        verify(copy)
            write_json_atomic(copy, payload | {"counts": direct.counts | {"tp": 991}})
            with self.assertRaisesRegex(ValueError, "recomputed"):
                verify(copy)
            changed = [dict(row) for row in payload["scores"]]
            # This changes cohort metadata while preserving class decisions.
            changed[0]["source"] = "edited"
            write_json_atomic(copy, payload | {"scores": changed})
            with self.assertRaisesRegex(ValueError, "artifact hash"):
                verify(copy)

    def test_final_audit_links_same_content_after_repreparation(self):
        with TemporaryDirectory() as temp, offline_model():
            base = Path(temp)
            events = base / "events"
            first_path = pipeline.run_evaluate(self.calibrated, self.prepared, events)
            first = read_json(first_path)["event"]
            final_path = self.cfg.paths["final_test"]
            final_rows = [json.loads(line) for line in final_path.read_text(encoding="utf-8").splitlines()]
            train_path = base / "train.jsonl"
            train_path.write_bytes(self.cfg.paths["train"].read_bytes())
            with train_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(final_rows[0] | {"id": "quarantined-overlap"}) + "\n")
            reordered = base / "final-reversed.jsonl"
            _write_rows(reordered, final_rows[::-1])

            for name, changed_paths, expected_ids in (
                ("quarantined-overlap", {"train": train_path}, self.cfg.split_ids["final_test"]),
                ("reordered", {"final_test": reordered}, self.cfg.split_ids["final_test"][::-1]),
            ):
                with self.subTest(preparation=name):
                    stage = base / name
                    cfg = replace(self.cfg, paths=self.cfg.paths | changed_paths)
                    prepared = pipeline.run_prepare(cfg, stage / "prepared")
                    data = pipeline.load_prepared(prepared, pipeline.TRAIN_ROLES)
                    if name == "quarantined-overlap":
                        self.assertEqual(
                            [("quarantined-overlap", "official_test_overlap")],
                            [(row["id"], row["reason"]) for row in data.manifest["quarantine"]],
                        )
                        self.assertEqual(self.data.records, data.records)
                        self.assertEqual(self.data.manifest["inputs"]["final_test"],
                                         data.manifest["inputs"]["final_test"])
                    tokenizer = _tiny_tokenizer()
                    trained = pipeline.run_train(
                        cfg, data, stage / "fit", tokenizer=tokenizer,
                        backbone_config=tiny_backbone_config().to_dict(), allow_random_init=True,
                    )
                    model = pipeline.freeze_model_bundle(cfg, data, trained, tokenizer=tokenizer)
                    calibrated = pipeline.run_calibrate(model.root, prepared, stage / "calibrated")
                    result = pipeline.run_evaluate(calibrated.root, prepared, events)
                    payload = read_json(result)
                    event = payload["event"]
                    self.assertEqual(expected_ids, tuple(row["id"] for row in payload["scores"]))
                    self.assertNotEqual(first["final_test_sha256"], event["final_test_sha256"])
                    self.assertIn(first["id"], event["prior_event_ids"])
                    self.assertEqual(first["final_cohort_sha256"], event["final_cohort_sha256"])
                    self.assertEqual(event["final_test_sha256"],
                                     payload["evaluation_completion"]["parents"]["final_test_sha256"])
                    error_analysis.verify_evaluation_completion(result)

    def test_final_event_qualifies_holdout_provenance(self):
        payload = read_json(self.evaluation)
        event = payload["event"]
        self.assertEqual(self.data.manifest["provenance"], event.get("provenance"))
        self.assertEqual("exploratory", event["provenance"]["status"])
        self.assertIn("missing_license", event["provenance"]["reasons"])
        self.assertEqual("exploratory", event.get("report_status"))
        self.assertIn("independent_holdout_unverified", event["report_reasons"])
        event["provenance"]["reasons"].append("changed")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "evaluation.json"
            write_json_atomic(path, payload)
            with self.assertRaisesRegex(ValueError, "evaluation artifact hash mismatch"):
                error_analysis.verify_evaluation_completion(path)

    def test_legacy_final_event_matches_only_by_available_exact_identity(self):
        payload = read_json(self.evaluation)
        event = payload["event"]
        for key in ("final_cohort_sha256", "provenance", "report_status", "report_reasons"):
            event.pop(key, None)
        completion = payload["evaluation_completion"]
        completion["artifacts"] = error_analysis._evaluation_artifact_hashes(payload, completion["parents"])
        with TemporaryDirectory() as temp, offline_model():
            events = Path(temp)
            legacy = events / event["id"] / "evaluation.json"
            legacy.parent.mkdir()
            write_json_atomic(legacy, payload)
            original = legacy.read_bytes()
            error_analysis.verify_evaluation_completion(legacy)
            newer = read_json(pipeline.run_evaluate(self.calibrated, self.prepared, events))["event"]
            self.assertEqual([event["id"]], newer["prior_event_ids"])
            self.assertRegex(newer.get("final_cohort_sha256", ""), r"^[a-f0-9]{64}$")
            self.assertEqual(original, legacy.read_bytes())

    def test_evaluation_completion_rejects_changed_parent_digests(self):
        verify = error_analysis.verify_evaluation_completion
        original = verify(self.evaluation)
        with TemporaryDirectory() as temp:
            altered = Path(temp) / "evaluation.json"
            for parent in ("calibrated_manifest_sha256", "data_manifest_sha256"):
                with self.subTest(parent=parent):
                    payload = read_json(self.evaluation)
                    parents = payload["evaluation_completion"]["parents"]
                    parents[parent] = "0" * 64 if parents[parent] != "0" * 64 else "1" * 64
                    write_json_atomic(altered, payload)
                    with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                        verify(altered)
        self.assertEqual(original, verify(self.evaluation))

    def test_training_completion_rejects_rehashed_protocol_for_other_data(self):
        verify = pipeline.verify_training_completion
        with TemporaryDirectory() as temp:
            altered = Path(temp) / self.run_dir.name
            copytree(self.run_dir, altered)
            self.assertEqual(verify(self.run_dir), verify(altered))
            bundle = altered / "model"
            protocol_path = bundle / "protocol.json"
            protocol = read_json(protocol_path)
            original = protocol["data_manifest_sha256"]
            protocol["data_manifest_sha256"] = "0" * 64 if original != "0" * 64 else "1" * 64
            write_json_atomic(protocol_path, protocol)
            manifest_path = bundle / "manifest.json"
            manifest = read_json(manifest_path)
            manifest["files"]["protocol.json"] = _file_sha256(protocol_path)
            write_json_atomic(manifest_path, manifest)
            self.assertEqual(manifest["model_hash"], load_bundle(bundle).manifest["model_hash"])
            with self.assertRaisesRegex(ValueError, "data manifest identity mismatch"):
                verify(altered)

    def test_split_manifest_mutation_rejected(self):
        with TemporaryDirectory() as temp:
            scratch = Path(temp)
            tampered = scratch / "prepared"
            copytree(self.prepared, tampered)
            path = tampered / "manifest.json"
            manifest = read_json(path)
            manifest["data"]["split_hashes"]["validation"] = "0" * 64
            write_json_atomic(path, manifest)
            for stage, model in ((pipeline.run_calibrate, self.model),
                                 (pipeline.run_evaluate, self.calibrated)):
                with self.subTest(stage=stage.__name__):
                    output = scratch / stage.__name__
                    with self.assertRaisesRegex(ValueError, "frozen experiment protocol"):
                        stage(model, tampered, output)
                    self.assertFalse(output.exists())
        complete = read_json(self.evaluation).get("evaluation_completion", {})
        self.assertEqual(_json_sha256(self.data.manifest),
                         complete.get("parents", {}).get("data_manifest_sha256"))

    def test_completed_run_requires_all_artifacts(self):
        self.assertTrue(hasattr(pipeline, "verify_training_completion"))
        verify_train = pipeline.verify_training_completion
        stage = verify_train(self.run_dir)
        self.assertEqual("complete", stage["status"])
        self.assertEqual(_json_sha256(self.data.manifest), stage["parents"]["data_manifest_sha256"])
        self.assertEqual(_json_sha256(read_json(self.run_dir / "run_manifest.json")),
                         stage["parents"]["run_manifest_sha256"])
        self.assertEqual(_file_sha256(self.run_dir / "last.pt"), stage["artifacts"]["last_checkpoint_sha256"])
        model = load_bundle(self.model)
        self.assertNotIn("calibration_completion", model.manifest)
        calibrated = load_bundle(self.calibrated)
        completion = calibrated.manifest["calibration_completion"]
        self.assertEqual("complete", completion["status"])
        self.assertEqual(_json_sha256(model.manifest), completion["parents"]["model_manifest_sha256"])
        self.assertEqual(self.data.manifest["split_hashes"]["calibration"],
                         completion["parents"]["calibration_split_sha256"])
        evaluation = read_json(self.evaluation)
        completion = evaluation["evaluation_completion"]
        self.assertEqual("complete", completion["status"])
        self.assertEqual(_json_sha256(calibrated.manifest),
                         completion["parents"]["calibrated_manifest_sha256"])
        self.assertEqual(self.data.manifest["split_hashes"]["final_test"], completion["parents"]["final_test_sha256"])
        with TemporaryDirectory() as temp:
            scratch = Path(temp)
            incomplete = scratch / self.run_dir.name
            copytree(self.run_dir, incomplete)
            self.assertEqual(stage, verify_train(incomplete))
            best = next(incomplete.glob("best-epoch-*.pt"))
            for required in (incomplete / "run_manifest.json", incomplete / "last.pt",
                             best, incomplete / "model" / "manifest.json"):
                with self.subTest(missing=required.name):
                    parked = scratch / "parked"
                    required.rename(parked)
                    try:
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            verify_train(incomplete)
                    finally:
                        parked.rename(required)
            last = incomplete / "last.pt"
            with last.open("ab") as stream:
                stream.write(b"unexpected bytes")
            with self.assertRaisesRegex(ValueError, "last checkpoint hash"):
                verify_train(incomplete)

            partial_calibration = scratch / "calibrated"
            copytree(self.calibrated, partial_calibration)
            manifest = partial_calibration / "manifest.json"
            tampered = read_json(manifest)
            tampered["calibration_completion"]["parents"]["model_manifest_sha256"] = "0" * 64
            write_json_atomic(manifest, tampered)
            with self.assertRaisesRegex(ValueError, "parent model manifest"):
                load_bundle(partial_calibration)
            manifest.write_bytes((self.calibrated / "manifest.json").read_bytes())
            (partial_calibration / "threshold.json").unlink()
            with self.assertRaisesRegex(ValueError, "member list mismatch"):
                load_bundle(partial_calibration)
            with self.assertRaisesRegex(ValueError, "calibrated bundle"):
                pipeline.run_evaluate(self.model, self.prepared, scratch / "events")
            self.assertFalse((scratch / "events").exists())

    def test_rehashed_encoder_protocol_must_match_detector(self):
        with TemporaryDirectory() as temp:
            altered = Path(temp) / "model"
            copytree(self.model, altered)
            protocol = read_json(altered / "protocol.json")
            protocol["shortlist"][0]["checkpoint_sha256"] = "0" * 64
            write_json_atomic(altered / "protocol.json", protocol)
            manifest = read_json(altered / "manifest.json")
            manifest["files"]["protocol.json"] = _file_sha256(altered / "protocol.json")
            write_json_atomic(altered / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "checkpoint hash mismatch"):
                load_bundle(altered)

    def test_effective_baseline_c_pairs_integer_and_decimal(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            configs = []
            for seed, c in ((42, 1), (43, 1.0)):
                config = base / f"seed-{seed}.json"
                write_json_atomic(config, {
                    "run_id": f"word-{seed}", "seed": seed, "baseline_kind": "tfidf_word",
                    "baseline_c": c, "output_root": "runs", "split_ids": self.cfg.split_ids,
                    "calibration_fpr_budget": self.cfg.calibration_fpr_budget,
                })
                configs.append(config)
            bundles = run_experiments(tuple(configs), self.data)
            self.assertEqual(2, len(bundles))
            entries = read_json(bundles[0].parent / "shortlist.json")["shortlist"]
            self.assertEqual({42, 43}, {row["seed"] for row in entries})
            self.assertEqual(1, len({row["variant_sha256"] for row in entries}))
            registration = read_json(bundles[0].parents[1] / "registration.json")
            for row in registration["candidates"]:
                self.assertEqual(10_000, row["tuning"].get("tfidf", {}).get("max_features"))

    def test_effective_encoder_numeric_aliases_preserve_config_snapshots(self):
        integer = replace(self.cfg, run_id="integer", allow_random_init=True,
                          lora_dropout=0, head_dropout=0, learning_rate=1,
                          weight_decay=0, warmup_ratio=0, max_grad_norm=1)
        decimal = replace(integer, run_id="decimal", seed=integer.seed + 1,
                          lora_dropout=0.0, head_dropout=-0.0, learning_rate=1.0,
                          weight_decay=0.0, warmup_ratio=0.0, max_grad_norm=1.0)
        assets = (None, {"model_type": "roberta"}, {"kind": "random"})
        with patch("ablation.local_encoder_inputs", return_value=assets):
            with self.assertRaisesRegex(ValueError, "duplicate tuning variant and seed"):
                _plan_candidates((integer, replace(decimal, seed=integer.seed)))
            candidates, seeds, _ = _plan_candidates((integer, decimal))
        self.assertEqual([integer.seed, decimal.seed], seeds)
        first, second = candidates["integer"], candidates["decimal"]
        self.assertEqual(first["variant_sha256"], second["variant_sha256"])
        for key in ("lora_dropout", "head_dropout", "learning_rate", "weight_decay",
                    "warmup_ratio", "max_grad_norm"):
            self.assertIs(type(first["config"][key]), int)
            self.assertIs(type(second["config"][key]), float)
            self.assertIs(type(first["tuning"][key]), float)
            self.assertIs(type(second["tuning"][key]), float)

    def test_sparse_fit_caps_and_records_effective_vocabulary(self):
        with TemporaryDirectory() as temp:
            corpus = (
                Record("human", " ".join(f"token{index:05d}" for index in range(12_000)), 0, "human"),
                Record("machine", "a generated symbolic series", 1, "machine"),
            )
            for mode in ("tfidf_word", "tfidf_char"):
                with self.subTest(mode=mode):
                    bundle = fit_baseline(mode, corpus, PipelineConfig(), Path(temp) / mode)
                    state = read_json(bundle.root / "baseline.json")["vectorizer"]
                    self.assertEqual(10_000, len(state["vocabulary"]))
                    self.assertEqual(10_000, state["parameters"]["max_features"])
                    self.assertIsNone(state["parameters"]["stop_words"])
                    self.assertEqual(("human", "machine"), tuple(
                        row.id for row in score_records(load_bundle(bundle.root), corpus)
                    ))

    def test_completed_managed_run_cannot_resume(self):
        with offline_model(), self.assertRaisesRegex(ValueError, "already published"):
            pipeline.run_train(
                self.cfg, self.data, self.run_dir, resume_from=self.run_dir / "last.pt",
                tokenizer=_tiny_tokenizer(), backbone_config=tiny_backbone_config().to_dict(),
            )

    def test_unrelated_rejected_groups_have_distinct_lineage(self):
        with TemporaryDirectory() as temp:
            train = Path(temp) / "train.jsonl"
            rows = [
                {"text": "Notebook", "label": 0},
                {"text": "Independent manuscript", "label": 1},
                {"text": " notebook ", "label": 0},
                {"id": "accepted", "text": "Valid fixture", "label": 0},
            ]
            _write_rows(train, rows[-1:])
            accepted = prepare_data({"train": train}, PipelineConfig())
            _write_rows(train, rows)
            data = prepare_data({"train": train}, PipelineConfig())
            quarantine = data.manifest["quarantine"]
            groups = [row["group_id"] for row in sorted(quarantine, key=lambda row: row["line"])]
            self.assertEqual(3, len(groups))
            self.assertEqual(groups[0], groups[2])
            self.assertNotEqual(groups[0], groups[1])
            self.assertEqual(data, prepare_data({"train": train}, PipelineConfig()))
            self.assertEqual(accepted.records, data.records)
            self.assertEqual(accepted.manifest["split_hashes"], data.manifest["split_hashes"])

    def test_observed_roc_includes_exactly_95_percent_recall(self):
        values = [score for rank in range(20, 0, -1) for score in (rank / 20,) * 2]
        report = evaluate_scores(scored(values), labeled([0, 1] * 20),
                                 calibrate([.9, .1], [1, 0]))
        self.assertEqual({"fpr": .95, "actual_tpr": .95}, report.metrics["fpr_at_95_tpr"])
