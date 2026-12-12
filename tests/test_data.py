import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.contracts import PipelineConfig
from src.data import get_split, prepare_data


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write_rows(self, name, rows):
        path = self.root / f"{name}.jsonl"
        path.write_text(
            "".join(f"{json.dumps(row, ensure_ascii=False)}\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_duplicate_conflict_and_role_overlap(self):
        train = self.write_rows("train", [
            {"id": "t1", "text": "Overlap café.", "label": 1, "prompt_id": "p"},
            {"id": "t2", "text": "Different response", "label": 1, "prompt_id": "p"},
            {"id": "dup", "text": "First ID collision", "label": 0},
            {"id": "dup", "text": "Second ID collision", "label": 1},
            {"id": "conflict1", "text": "One conflicting entry", "label": 0},
            {"id": "conflict2", "text": "one conflicting entry", "label": 1},
            {"id": "near", "text": "x y The quick brown fox jumps over the tiny red hen today.", "label": 0},
            {"id": "train", "text": "A standalone example", "label": 0, "document_id": "d"},
        ])
        final = self.write_rows("final_test", [
            {"id": 44, "text": " OVERLAP  CAFE\u0301.  ", "label": 0},
            {"id": "0042", "text": "The quick brown fox jumps over the tiny red hen today.", "label": 0},
        ])
        data = prepare_data({"train": train, "final_test": final}, PipelineConfig())
        self.assertEqual(("train",), data.split_ids["train"])
        official = get_split(data, "final_test")
        self.assertEqual(("44", "0042"), tuple(record.id for record in official))
        self.assertEqual(" OVERLAP  CAFE\u0301.  ", official[0].text)
        self.assertTrue({record.group_id for record in official}.isdisjoint(
            record.group_id for record in get_split(data, "train")
        ))
        by_id = {row["id"]: row["reason"] for row in data.manifest["quarantine"]}
        for record_id in ("t1", "t2", "near"):
            self.assertEqual("official_test_overlap", by_id[record_id])
        for record_id in ("dup", "conflict1", "conflict2"):
            self.assertEqual("conflicting_labels", by_id[record_id])
        self.assertEqual(7, len(data.manifest["quarantine"]))
        self.assertEqual(1, data.manifest["grouping"]["near_duplicates"]["linked_pairs"])
        self.assertEqual("exploratory", data.manifest["provenance"]["status"])

        invalid = self.write_rows("invalid_final", [
            {"id": "dup", "text": "first final", "label": 0},
            {"id": "dup", "text": "second final", "label": 0},
        ])
        with self.assertRaisesRegex(ValueError, "final_test"):
            prepare_data({"final_test": invalid}, PipelineConfig())

    def test_unlabeled_predict_and_adaptation(self):
        predict = self.write_rows("predict", [
            {"id": "z", "text": "An unlabeled prediction"},
            {"id": "002", "text": "Same order as supplied", "label": None},
            {"id": "invalid-predict", "text": "Prediction with a label", "label": 1},
        ])
        target = self.write_rows("adaptation", [
            {"id": "target", "text": "An unlabeled adaptation example", "label": None},
        ])
        train = self.write_rows("train", [
            {"id": "invalid-train", "text": "Unknown training label"},
            {"id": "invalid-bool", "text": "A boolean is not a class index", "label": True},
            {"id": "valid", "text": "A labeled training example", "label": 0},
        ])
        data = prepare_data(
            {"predict": predict, "adaptation": target, "train": train}, PipelineConfig()
        )
        self.assertEqual(("z", "002"), data.split_ids["predict"])
        for role in ("predict", "adaptation"):
            self.assertTrue(all(record.label is None for record in get_split(data, role)))
        self.assertEqual(("valid",), data.split_ids["train"])
        self.assertEqual(
            {"missing_label": 1, "invalid_label": 1, "unexpected_predict_label": 1},
            data.manifest["rejection_counts"],
        )
        with self.assertRaises(ValueError):
            get_split(data, "development")

    def test_prepare_is_deterministic(self):
        train = self.write_rows("development", [
            {
                "id": f"row-{index:02}", "text": f"Independent sample number {index}",
                "label": index % 2, "group_id": f"paper-{index // 2}",
                "source": "fixture", "license": "CC0", "version": "v1", "model": "model-x",
            }
            for index in range(20)
        ])
        final = self.write_rows("final_test", [{
            "id": "f1", "text": "A document from the official test", "label": 1,
            "document_id": "f1", "source": "fixture", "license": "CC0", "version": "v1",
        }])
        original = {path: path.read_bytes() for path in (train, final)}
        cfg = PipelineConfig(
            seed=77, development_ratios={"train": .6, "validation": .2, "calibration": .2}
        )
        first = prepare_data({"development": train, "final_test": final}, cfg)
        second = prepare_data({"final_test": final, "development": train}, cfg)
        self.assertEqual(first, second)
        self.assertEqual(original, {path: path.read_bytes() for path in original})
        self.assertEqual(
            hashlib.sha256(original[train]).hexdigest(),
            first.manifest["inputs"]["development"]["raw_sha256"],
        )
        for key in ("raw_sha256", "processed_sha256", "recipe_sha256", "split_sha256"):
            self.assertRegex(first.manifest[key], r"^[0-9a-f]{64}$")
        self.assertEqual("documented", first.manifest["provenance"]["status"])
        self.assertEqual(["CC0"], first.manifest["inputs"]["development"]["licenses"])
        self.assertEqual(["v1"], first.manifest["inputs"]["development"]["versions"])
        self.assertEqual("model-x", first.records[0].generator)
        self.assertEqual("paper-0", first.manifest["lineage"]["row-00"]["original_groups"]["group_id"])
        self.assertEqual(
            [12, 4, 4], [len(get_split(first, role)) for role in ("train", "validation", "calibration")]
        )
        used = set()
        for role in first.split_ids:
            groups = {record.group_id for record in get_split(first, role)}
            self.assertTrue(used.isdisjoint(groups))
            used.update(groups)
        self.assertEqual(21, len(first.records))
        json.dumps(first.manifest, allow_nan=False, ensure_ascii=False)
        with self.assertRaisesRegex(ValueError, "explicit"):
            prepare_data({"development": train}, PipelineConfig())

    def test_explicit_splits_do_not_move_an_official_record(self):
        development = self.write_rows("development", [
            {"id": "t", "text": "A train document", "label": 0},
            {"id": "v", "text": "A validation document", "label": 1, "prompt_id": "shared"},
            {"id": "c", "text": "A calibration document", "label": 0, "prompt_id": "shared"},
            {"id": "x", "text": "An unassigned document", "label": 0},
        ])
        final = self.write_rows("final_test", [
            {"id": "z", "text": "Final item one", "label": 0},
            {"id": "a", "text": "Final item two", "label": 1},
        ])
        splits = {"train": ("t",), "validation": ("v",), "calibration": ("c",), "final_test": ("a", "z")}
        inputs = {"development": development, "final_test": final}
        data = prepare_data(inputs, PipelineConfig(split_ids=splits))
        self.assertEqual(("t",), data.split_ids["train"])
        self.assertEqual((), data.split_ids["validation"])
        self.assertEqual((), data.split_ids["calibration"])
        self.assertEqual(("z", "a"), data.split_ids["final_test"])
        self.assertEqual(
            {"group_role_overlap": 2, "unassigned_development_id": 1},
            data.manifest["rejection_counts"],
        )
        with self.assertRaisesRegex(ValueError, "final_test"):
            prepare_data(inputs, PipelineConfig(split_ids=splits | {
                "train": ("z",), "final_test": ("a",)
            }))


    def test_unscoped_claim_links_to_explicit_namespace(self):
        train = self.write_rows("train", [{
            "id": "train", "text": "First answer to the shared document", "label": 0,
            "document_id": "shared", "source": "fixture", "license": "CC0", "version": "v1",
        }])
        final = self.write_rows("final_test", [{
            "id": "final", "text": "An alternate response", "label": 1,
            "document_id": "shared", "group_namespace": "fixture",
            "source": "fixture", "license": "CC0", "version": "v1",
        }])
        data = prepare_data({"train": train, "final_test": final}, PipelineConfig())
        self.assertEqual((), get_split(data, "train"))
        self.assertEqual(("final",), data.split_ids["final_test"])
        self.assertEqual("official_test_overlap", data.manifest["quarantine"][0]["reason"])
        self.assertIsNone(data.manifest["quarantine"][0]["group_namespace"])
        self.assertEqual("fixture", data.manifest["lineage"]["final"]["group_namespace"])

    def test_explicit_adaptation_accepts_unlabeled_pooled_records(self):
        pooled = self.write_rows("development", [
            {"id": "t", "text": "A train document", "label": 0},
            {"id": "v", "text": "A validation document", "label": 1},
            {"id": "c", "text": "A calibration document", "label": 0},
            {"id": "a", "text": "An adaptation document", "label": None},
        ])
        explicit = PipelineConfig(split_ids={
            "train": ("t",), "validation": ("v",), "calibration": ("c",), "adaptation": ("a",),
        })
        data = prepare_data({"development": pooled}, explicit)
        target = get_split(data, "adaptation")
        self.assertEqual([("a", None)], [(record.id, record.label) for record in target])
        self.assertEqual({}, data.manifest["rejection_counts"])

        ratios = PipelineConfig(development_ratios={"train": .6, "validation": .2, "calibration": .2})
        ratio_pooled = prepare_data({"development": pooled}, ratios)
        self.assertEqual({"missing_label": 1}, ratio_pooled.manifest["rejection_counts"])
        self.assertEqual((), get_split(ratio_pooled, "adaptation"))


    def test_rejected_rows_cannot_hide_an_official_overlap(self):
        train = self.write_rows("train", [
            {"id": "t", "text": "Other answer from the shared prompt", "label": 0, "prompt_id": "p"},
            {"id": "bridge", "text": "Official text", "label": "bad", "prompt_id": "p"},
            {"id": "t2", "text": "Another answer from the second prompt", "label": 0, "prompt_id": "q"},
            {"text": "Official text", "label": 1, "prompt_id": "q"},
        ])
        final = self.write_rows("final_test", [{"id": "test", "text": "Official text", "label": 1}])
        data = prepare_data({"train": train, "final_test": final}, PipelineConfig())
        self.assertEqual((), get_split(data, "train"))
        self.assertEqual(
            {"official_test_overlap": 2, "invalid_label": 1, "missing_or_invalid_id": 1},
            data.manifest["rejection_counts"]
        )
        final_group = get_split(data, "final_test")[0].group_id
        self.assertEqual({final_group: ["test"]}, data.manifest["grouping"]["official_test_overlaps"])


class DatasetTests(unittest.TestCase):
    def test_record_batches_preserve_different_lengths_and_the_remainder(self):
        import torch

        from src.contracts import Record
        from src.dataset import InferenceDataset, TextDetectionDataset, make_loader

        class Tokenizer:
            def __init__(self):
                self.texts = []

            def __call__(self, text, **kwargs):
                self.texts.append(text)
                size = min(len(text.split()), kwargs["max_length"])
                return {"input_ids": list(range(1, size + 1)), "attention_mask": [1] * size}

            def pad(self, features, **kwargs):
                length = max(len(item["input_ids"]) for item in features)
                return {
                    key: torch.tensor([
                        item[key] + [0] * (length - len(item[key])) for item in features
                    ])
                    for key in ("input_ids", "attention_mask")
                }

        records = tuple(
            Record(record_id, text, label, f"group-{record_id}", "private source", "private model")
            for record_id, text, label in (("002", "one word", 0), ("z", "two", 1), ("a", "third long text", 0))
        )
        tokenizer = Tokenizer()
        data = TextDetectionDataset(records, tokenizer, 2)
        first, remainder = make_loader(data, tokenizer, batch_size=2)
        self.assertEqual([[1, 2], [1, 0]], first["input_ids"].tolist())
        self.assertEqual([0, 1], first["labels_class"].tolist())
        self.assertEqual([0], remainder["labels_class"].tolist())
        self.assertEqual([record.text for record in records], tokenizer.texts)

        inference = InferenceDataset(records, tokenizer, 2)
        self.assertEqual(("002", "z", "a"), inference.ids)
        self.assertNotIn("labels_class", next(iter(make_loader(inference, tokenizer, batch_size=2))))
        target = TextDetectionDataset(records, tokenizer, 2, domain_label=1, include_class_labels=False)
        target_batch = next(iter(make_loader(target, tokenizer, batch_size=2)))
        self.assertEqual([1, 1], target_batch["labels_domain"].tolist())
        self.assertNotIn("labels_class", target_batch)


    def test_legacy_runner_forwards_configured_batch_size(self):
        import ast
        from types import SimpleNamespace

        from src.dataset import make_loaders

        class StopAtModelBoundary(Exception):
            pass

        observed = []

        def capture_loaders(*args, **kwargs):
            observed.extend(loader.batch_size for loader in make_loaders(*args, **kwargs))
            raise StopAtModelBoundary

        # Execute the production entry point without importing the historical runner's
        # optional logging and plotting stack or reaching model construction.
        path = Path(__file__).resolve().parents[1] / "ablation.py"
        source = ast.parse(path.read_text(encoding="utf-8"))
        function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "run_single")
        namespace = {
            "AblationConfig": object,
            "CFG": SimpleNamespace(BATCH_SIZE=3),
            "make_loaders": capture_loaders,
            "seed_everything": lambda: None,
            "print": lambda *args: None,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        run_cfg = SimpleNamespace(run_id="fixture", model_name="fixture", description="fixture", use_dev_x15=True)
        with self.assertRaises(StopAtModelBoundary):
            namespace["run_single"](run_cfg, *([[0]] * 6), tokenizer=None)
        self.assertEqual([3, 6, 3, 6, 6, 6], observed)



class NotebookTests(unittest.TestCase):
    def test_wrapper_imports_are_pure_and_share_preparation(self):
        code = """
from importlib.abc import MetaPathFinder
from pathlib import Path
import random
import sys
from unittest.mock import patch

class NoOptionalModules(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {
            "pandas", "matplotlib", "polars", "nltk", "groq", "lightgbm", "seaborn"
        }:
            raise AssertionError(fullname)
        return None

sys.meta_path.insert(0, NoOptionalModules())
sys.path.insert(0, sys.argv[1])
state = random.getstate()
with patch("os.makedirs", side_effect=AssertionError), patch("subprocess.run", side_effect=AssertionError):
    from notebooks.eda import prepare_eda
    from notebooks.data_augmentation import prepare_augmented_data
assert random.getstate() == state

from src.contracts import PipelineConfig
from src.data import prepare_data
path = Path("input.jsonl")
path.write_text('{"id":"0001","text":"Synthetic document","label":0,"document_id":"d"}\\n', encoding="utf-8")
inputs = {"train": path}
expected = prepare_data(inputs, PipelineConfig())
assert prepare_eda(inputs, PipelineConfig()) == expected
assert prepare_augmented_data(inputs, PipelineConfig()) == expected
assert expected.records[0].id == "0001"
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-c", code, str(Path(__file__).resolve().parents[1])],
                cwd=directory, capture_output=True, text=True,
            )
        self.assertEqual(0, result.returncode, result.stderr)


if __name__ == "__main__":
    unittest.main()
