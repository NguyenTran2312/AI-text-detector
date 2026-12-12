"""Synthetic tests for comparable registered experiments and offline baselines."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from configs.config import load_config
from src.artifacts import _file_sha256, _json_sha256, read_json, write_json_atomic
from src.baselines import fit_baseline
from ablation import _select_shortlist, run_experiments
from src.contracts import Record
from src.data import get_split
from src.inference import PROTOCOL, load_bundle, register_model_bundle, score_records
from src.pipeline import load_prepared, run_calibrate, run_evaluate, run_prepare


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.prepared = self.root / "prepared"
        self.paths = {}
        self.ids = {}
        for role, examples in {
            "train": [
                ("human-2", "Stonework manual from a rural archive", 0),
                ("bot-3", "Recursion modular optimization framework it generates a generic framework", 1),
                ("human-0", "I worked in my neighborhood parish", 0),
                ("bot-1", "A general-purpose guide to computational optimization generation", 1),
            ],
            "validation": [("val-z", "quokka witness original", 0), ("val-a", "zibnax recursive generated framework", 1)],
            "calibration": [("cal-b", "In the parish rambling by a mill", 0), ("cal-a", "fexqwo novel machine framework", 1)],
            "final_test": [("test-k", "wupzlo archival papers about a tram", 0), ("test-a", "synthetic automated code", 1)],
        }.items():
            path = self.root / f"{role}.jsonl"
            self.paths[role] = path.name
            self.ids[role] = [item[0] for item in examples]
            rows = [
                {"id": record_id, "text": text, "label": label, "group_id": record_id}
                for record_id, text, label in examples
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        # Calibration and final-test identity travels in the manifest. Their records stay on disk.
        run_prepare(load_config(self.config("prepare"), {}), self.prepared)
        self.data = load_prepared(self.prepared, ("train", "validation"))

    def config(self, name, **options):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({
            "paths": self.paths, "split_ids": self.ids, "calibration_fpr_budget": 0.0,
            "output_root": "runs", "run_id": name, "baseline_kind": "tfidf_word",
            **options,
        }), encoding="utf-8")
        return path

    def test_vectorizer_fits_train_only(self):
        config = self.config("word")
        (bundle,) = run_experiments((config,), self.data)
        vocabulary = read_json(bundle / "baseline.json")["vectorizer"]["vocabulary"]
        self.assertIn("stonework", vocabulary)
        for unique in ("quokka", "zibnax", "fexqwo", "wupzlo"):
            self.assertNotIn(unique, vocabulary)

    def test_matched_splits_and_registered_seeds(self):
        configs = tuple(
            self.config(f"{kind}-{seed}", baseline_kind=kind, seed=seed)
            for kind in ("tfidf_word", "tfidf_char", "majority", "length")
            for seed in (11, 18)
        )
        observed = []

        def fit_registered(kind, rows, cfg, run_dir):
            registration = read_json(run_dir.parents[1] / "registration.json")
            self.assertEqual(set(config.stem for config in configs), {
                row["run_id"] for row in registration["candidates"]
            })
            self.assertEqual([11, 18], registration["seeds"])
            self.assertEqual(self.data.manifest["split_hashes"], registration["split_hashes"])
            observed.append((kind, cfg.seed, tuple(row.id for row in rows)))
            return fit_baseline(kind, rows, cfg, run_dir)

        with patch("ablation.fit_baseline", side_effect=fit_registered):
            selected = run_experiments(configs, self.data)
        self.assertEqual(8, len(selected))
        self.assertEqual(set(self.ids["train"]), set(observed[0][2]))
        self.assertTrue(all(row[2] == observed[0][2] for row in observed))
        for root in selected:
            protocol = read_json(root / PROTOCOL)
            self.assertEqual([11, 18], protocol["seeds"])
            self.assertEqual(8, len(protocol["shortlist"]))
        bad = self.config("unpaired", baseline_kind="length", seed=58)
        with self.assertRaisesRegex(ValueError, "same registered seeds"):
            run_experiments(configs + (bad,), self.data)

    def test_baseline_bundle_round_trip(self):
        cfg = load_config(self.config("standalone"), {})
        train = get_split(self.data, "train")
        unlabeled = tuple(replace(row, label=None) for row in reversed(train))
        for kind in ("tfidf_word", "tfidf_char", "majority", "length"):
            with self.subTest(kind=kind):
                bundle = fit_baseline(kind, train, cfg, self.root / "standalone")
                before = score_records(bundle, unlabeled)
                self.assertEqual(tuple(row.id for row in unlabeled), tuple(row.id for row in before))
                copied = self.root / "portable"
                shutil.copytree(bundle.root, copied)
                shutil.rmtree(bundle.root)
                restored = load_bundle(copied)
                self.assertEqual(before, score_records(restored, unlabeled))
                self.assertEqual(before, score_records(restored, tuple(
                    replace(row, label=1, generator="unused", source="unused") for row in unlabeled
                )))
                with self.assertRaisesRegex(ValueError, "registered"):
                    run_calibrate(restored.root, self.prepared, self.root / "forbidden")
                with (copied / "baseline.json").open("a", encoding="utf-8") as member:
                    member.write(" ")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    load_bundle(copied)
                shutil.rmtree(copied)
        first, second = score_records(
            fit_baseline("tfidf_word", train, cfg, self.root / "orientation"),
            (Record("negative", train[0].text, None, "a"), Record("positive", train[1].text, None, "b")),
        )
        self.assertLess(first.score, second.score)

    def test_runner_never_selects_on_final_test(self):
        configs = tuple(
            self.config(f"word-{value}-{seed}", seed=seed, baseline_c=value)
            for value in (1, 2) for seed in (7, 9)
        )
        for role in ("calibration", "final_test"):
            (self.prepared / f"{role}.jsonl").rename(self.root / f"parked-{role}.jsonl")
        with patch("src.data.get_split", wraps=get_split) as splits:
            selected = run_experiments(configs, self.data)
        self.assertEqual({"train", "validation"}, {call.args[1] for call in splits.call_args_list})
        self.assertEqual(2, len(selected))
        shortlist = read_json(selected[0].parent / "shortlist.json")
        self.assertEqual({7, 9}, {row["seed"] for row in shortlist["shortlist"]})
        self.assertEqual(1, len({row["variant_sha256"] for row in shortlist["shortlist"]}))
        self.assertEqual(4, len(shortlist["validation"]))
        for role in ("calibration", "final_test"):
            (self.root / f"parked-{role}.jsonl").rename(self.prepared / f"{role}.jsonl")
        calibrated = run_calibrate(selected[0], self.prepared, self.root / "calibrated")
        result = read_json(run_evaluate(calibrated.root, self.prepared, self.root / "evaluation"))
        self.assertEqual(self.ids["final_test"], [row["id"] for row in result["scores"]])



    def test_shortlist_uses_variant_mean_and_keeps_every_seed(self):
        ranking = [
            {"method": "tfidf_word", "variant_sha256": variant, "seed": seed, "validation_value": value}
            for variant, seed, value in (("a", 9, 0.99), ("b", 7, 0.68), ("a", 7, 0.02), ("b", 9, 0.72))
        ]
        selected = _select_shortlist(ranking)
        self.assertEqual([("b", 7), ("b", 9)], [
            (entry["variant_sha256"], entry["seed"]) for entry in selected
        ])
        for entry in selected:
            self.assertAlmostEqual(0.70, entry["variant_mean_validation"])

    def test_reloaded_tfidf_matches_sklearn_classifier(self):
        import numpy as np
        from inspect import signature
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        cfg = load_config(self.config("sklearn", baseline_c=2.5), {})
        train = get_split(self.data, "train")
        validation = get_split(self.data, "validation")
        regularization = {"alpha": 0.4} if "alpha" in signature(LogisticRegression).parameters else {"C": 2.5}
        for kind, options in (
            ("tfidf_word", {"analyzer": "word", "ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+\b"}),
            ("tfidf_char", {"analyzer": "char", "ngram_range": (3, 5)}),
        ):
            vectorizer = TfidfVectorizer(**options)
            classifier = LogisticRegression(**regularization, max_iter=1000, random_state=cfg.seed)
            classifier.fit(vectorizer.fit_transform(row.text for row in train), [row.label for row in train])
            expected = classifier.predict_proba(vectorizer.transform(row.text for row in validation))[:, 1]
            bundle = fit_baseline(kind, train, cfg, self.root / kind)
            np.testing.assert_allclose([row.score for row in score_records(bundle, validation)], expected,
                                       atol=1e-12, rtol=1e-12)

    def test_frozen_cls_baseline_matches_local_encoder_and_lora_control(self):
        import numpy as np
        from inspect import signature
        from sklearn.linear_model import LogisticRegression
        import torch
        from transformers import AutoModel

        from src.train import make_loader
        from tests.fixtures import offline_model, tiny_backbone_config
        from tests.test_pipeline import _tiny_tokenizer

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(27)
        self.enterContext(offline_model())
        assets = self.root / "local"
        tokenizer = _tiny_tokenizer()
        tokenizer.save_pretrained(assets)
        architecture = tiny_backbone_config()
        write_json_atomic(assets / "config.json", architecture.to_dict())
        encoder = AutoModel.from_config(architecture).eval()
        weights = assets / "raw.pt"
        torch.save(encoder.state_dict(), weights)
        options = {
            "seed": 81, "batch_size": 3, "epochs": 1, "max_len": 14, "precision": "fp32",
            "tokenizer_path": "local", "backbone_config_path": "local/config.json",
            "initial_weights_path": "local/raw.pt",
        }
        configs = (
            self.config("frozen", baseline_kind="frozen_features_lr", **options),
            self.config("lora", baseline_kind=None, **options),
        )
        with patch("src.train.make_loader", wraps=make_loader) as create_loader:
            selected = {root.name: root for root in run_experiments(configs, self.data)}
        frozen_root, lora_root = selected["frozen"], selected["lora"]
        self.assertEqual([3, 3], [call.kwargs["batch_size"] for call in create_loader.call_args_list])
        self.assertEqual("encoder", load_bundle(lora_root).backend)
        bundle = load_bundle(frozen_root)
        self.assertEqual("frozen_features_lr", bundle.backend)
        self.assertEqual(_file_sha256(weights), _file_sha256(bundle.root / "encoder.pt"))
        original_config = read_json(bundle.root / PROTOCOL)
        self.assertEqual({81}, set(original_config["seeds"]))
        self.assertEqual({"frozen_features_lr", "encoder:lora"}, {
            entry["method"] for entry in original_config["shortlist"]
        })
        for stage_candidate in (frozen_root, lora_root):
            experiment = stage_candidate.parents[1]
            candidate = experiment / "candidates" / stage_candidate.name
            if stage_candidate == lora_root:
                candidate /= "model"
            with self.assertRaisesRegex(ValueError, "registered"):
                run_calibrate(candidate, self.prepared, self.root / "forbidden")

        def features(rows):
            batch = tokenizer(
                [row.text for row in rows], truncation=True, max_length=14, padding=True, return_tensors="pt",
            )
            with torch.inference_mode():
                return encoder(**batch).last_hidden_state[:, 0, :].numpy()

        train = get_split(self.data, "train")
        validation = get_split(self.data, "validation")
        regularization = {"alpha": 1.0} if "alpha" in signature(LogisticRegression).parameters else {"C": 1.0}
        reference = LogisticRegression(**regularization, max_iter=1000, random_state=81)
        reference.fit(features(train), [row.label for row in train])
        expected = reference.predict_proba(features(validation))[:, 1]
        portable = self.root / "portable-frozen"
        shutil.copytree(frozen_root, portable)
        shutil.rmtree(assets)
        frozen_scores = [row.score for row in score_records(load_bundle(portable), validation)]
        np.testing.assert_allclose(frozen_scores, expected, atol=1e-7, rtol=1e-6)

        calibrated = run_calibrate(portable, self.prepared, self.root / "calibrated-frozen")
        self.assertEqual(bundle.manifest["model_hash"], calibrated.manifest["model_hash"])
        self.assertEqual(frozen_scores, [row.score for row in score_records(calibrated, validation)])
        on_disk = read_json(portable / "manifest.json")
        with (portable / "encoder.pt").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch: encoder.pt"):
            load_bundle(portable)
        on_disk["files"]["encoder.pt"] = _file_sha256(portable / "encoder.pt")
        write_json_atomic(portable / "manifest.json", on_disk)
        with self.assertRaisesRegex(ValueError, "model identity mismatch"):
            load_bundle(portable)

    def test_registration_rejects_changed_rows_and_dann_before_fitting(self):
        config = self.config("dann", use_dann=True)
        with self.assertRaisesRegex(ValueError, "Set use_dann=false"):
            run_experiments((config,), self.data)
        data = replace(self.data, records=(replace(self.data.records[0], text="changed"), *self.data.records[1:]))
        word = self.config("reject-mutated-data")
        with self.assertRaisesRegex(ValueError, "train rows must match"):
            run_experiments((word,), data)
        self.assertFalse((self.root / "runs").exists())

    def test_registered_shortlist_entry_binds_its_config_and_model(self):
        (root,) = run_experiments((self.config("word"),), self.data)
        protocol = read_json(root / PROTOCOL)
        protocol["config"]["baseline_c"] = 4.0
        self.assertNotEqual(protocol["shortlist"][0]["config_sha256"], _json_sha256(protocol["config"]))
        write_json_atomic(root / PROTOCOL, protocol)
        manifest = read_json(root / "manifest.json")
        manifest["files"][PROTOCOL] = _file_sha256(root / PROTOCOL)
        write_json_atomic(root / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "frozen shortlist"):
            load_bundle(root)


    def test_runner_requires_roberta_base_and_roberta_architecture(self):
        from tests.test_pipeline import _tiny_tokenizer

        assets = self.root / "local"
        _tiny_tokenizer().save_pretrained(assets)
        architecture = assets / "architecture.json"
        options = {
            "tokenizer_path": "local", "backbone_config_path": "local/architecture.json",
            "allow_random_init": True, "baseline_kind": None,
        }
        with patch("ablation._fit_candidate", side_effect=AssertionError("fit must not start")) as fit:
            for name, backbone, model_type in (
                ("declaration", "bert-base-uncased", "roberta"),
                ("architecture", "roberta-base", "bert"),
            ):
                with self.subTest(name=name):
                    write_json_atomic(architecture, {"model_type": model_type})
                    config = self.config(name, backbone=backbone, **options)
                    with self.assertRaisesRegex(ValueError, "roberta-base.*model_type.*roberta"):
                        run_experiments((config,), self.data)
        fit.assert_not_called()
        self.assertFalse((self.root / "runs").exists())

    def test_promotion_requires_registered_protocol(self):
        (root,) = run_experiments((self.config("word"),), self.data)
        candidate = load_bundle(root.parents[1] / "candidates" / "word")
        protocol = read_json(root / PROTOCOL)
        del protocol["registration_sha256"]
        output = self.root / "unregistered"
        with self.assertRaisesRegex(ValueError, "registration_sha256"):
            register_model_bundle(output, candidate, protocol)
        self.assertFalse(output.exists())

    def test_rehashed_unregistered_baseline_protocol_cannot_calibrate(self):
        (root,) = run_experiments((self.config("word"),), self.data)
        child = run_calibrate(root, self.prepared, self.root / "calibrated")
        for bundle_root in (root, child.root):
            with self.subTest(bundle=bundle_root):
                protocol = read_json(bundle_root / PROTOCOL)
                del protocol["registration_sha256"]
                if bundle_root == root:
                    del protocol["selected_run_id"]
                    del protocol["fit"]
                write_json_atomic(bundle_root / PROTOCOL, protocol)
                manifest_file = bundle_root / "manifest.json"
                manifest = read_json(manifest_file)
                manifest["files"][PROTOCOL] = _file_sha256(bundle_root / PROTOCOL)
                write_json_atomic(manifest_file, manifest)
                with self.assertRaisesRegex(ValueError, "registration_sha256"):
                    load_bundle(bundle_root)
        with self.assertRaisesRegex(ValueError, "registration_sha256"):
            run_calibrate(root, self.prepared, self.root / "unregistered")
