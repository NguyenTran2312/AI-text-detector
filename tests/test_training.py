"""Offline checks for the optimizer and epoch checkpoint protocol."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import DEFAULT, patch

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src import artifacts, train
from src.contracts import PipelineConfig, PreparedData, Record
from src.dataset import TextDetectionDataset, make_loader
from src.model import build_detector
from tests.fixtures import offline_model, tiny_backbone_config, tiny_model_inputs


def _tokenizer():
    tokens = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    tokens.update({str(number): number for number in range(4, 32)})
    backend = Tokenizer(WordLevel(tokens, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
    )


def _data(validation_labels=(0, 1)):
    source = tuple(Record(str(i), f"{i + 4} 14", i % 2, f"group-{i}") for i in range(9))
    validation = tuple(
        Record(f"v{i}", f"15 {i + 16}", label, f"val-{i}")
        for i, label in enumerate(validation_labels)
    )
    held_out = tuple(Record(role, "HELD_OUT", None, role) for role in ("calibration", "final_test"))
    return PreparedData(
        records=source + validation + held_out,
        split_ids={
            "train": tuple(row.id for row in source),
            "validation": tuple(row.id for row in validation),
            **{row.id: (row.id,) for row in held_out},
        },
        manifest={"fixture": "training"},
    )


def _last(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.enterContext(offline_model())
        self.enterContext(patch("transformers.AutoTokenizer.from_pretrained", side_effect=AssertionError))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cfg = PipelineConfig(
            training_mode="frozen", batch_size=2, accum_steps=2, epochs=1,
            head_dropout=0, learning_rate=0.016, max_grad_norm=5.0, max_len=16,
        )
        self.tokenizer = _tokenizer()
        torch.manual_seed(101)

    def make_model(self, cfg=None):
        return build_detector(cfg or self.cfg, tiny_backbone_config().to_dict(), None)

    def test_remainder_matches_reference(self):
        cfg, data = self.cfg, _data()
        model = self.make_model()
        reference = deepcopy(model)
        result = train.fit(model, data, cfg, self.root, tokenizer=self.tokenizer)
        last = _last(result.last_checkpoint)
        self.assertEqual(last["global_step"], 3)
        self.assertEqual(last["planned_updates"], 3)
        self.assertEqual(last["scheduler_state"]["last_epoch"], 3)
        self.assertEqual(last["identity"]["runtime"]["precision"], "fp32")

        train_records = data.records[:9]
        loader = make_loader(
            TextDetectionDataset(train_records, self.tokenizer, cfg.max_len),
            self.tokenizer, batch_size=4, shuffle=True,
            generator=torch.Generator().manual_seed(cfg.seed),
        )
        parameters = [parameter for parameter in reference.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (3 - step) / 3)
        total_loss = 0.0
        reference.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels_class"]
            logits, _ = reference(batch["input_ids"], batch["attention_mask"])
            loss = torch.nn.functional.cross_entropy(logits, labels)
            total_loss += loss.item() * len(labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(last["metrics"]["train_loss"], total_loss / 9, places=6)
        torch.testing.assert_close(last["model_state"], reference.state_dict(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(last["optimizer_state"], optimizer.state_dict(), atol=1e-6, rtol=1e-5)

    def test_scheduler_skips_failed_update(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=0.2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (step + 1))

        class SimulatedScaler:
            skipped = True
            scale = 16.0

            def get_scale(self):
                return self.scale

            def unscale_(self, optimizer):
                parameter.grad.div_(self.scale)

            def step(self, optimizer):
                if not self.skipped:
                    optimizer.step()

            def update(self):
                if self.skipped:
                    self.scale /= 2

        scaler = SimulatedScaler()
        parameter.grad = torch.tensor(64.0)
        self.assertFalse(train._optimizer_update(
            optimizer, scheduler, scaler, [parameter], sample_count=2, max_grad_norm=10,
        ))
        self.assertEqual(scheduler.last_epoch, 0)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.2)
        self.assertEqual(parameter.item(), 1.0)
        self.assertIsNone(parameter.grad)
        scaler.skipped = False
        parameter.grad = torch.tensor(32.0)
        self.assertTrue(train._optimizer_update(
            optimizer, scheduler, scaler, [parameter], sample_count=2, max_grad_norm=10,
        ))
        self.assertEqual(scheduler.last_epoch, 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.1)
        self.assertAlmostEqual(parameter.item(), 0.6, places=6)
        self.assertIsNone(parameter.grad)

    def test_zero_grad_scale_fails_without_advancing_scheduler(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([parameter], lr=0.2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (step + 1))
        scaler = torch.amp.GradScaler("cpu", init_scale=0.0)
        scaler.scale(parameter.square()).backward()
        parameter.grad.fill_(float("inf"))

        with self.assertRaisesRegex(FloatingPointError, "gradient scale"):
            train._optimizer_update(
                optimizer, scheduler, scaler, [parameter], sample_count=2, max_grad_norm=10,
            )
        self.assertEqual(scheduler.last_epoch, 0)
        self.assertEqual(optimizer.state, {})
        self.assertEqual(parameter.item(), 1.0)

    def test_resume_checks_current_code_and_owning_run_manifest(self):
        cfg = replace(self.cfg, output_root=self.root, run_id="owned-run")
        data = _data()
        owned_dir = artifacts.create_run(cfg, data.manifest)
        standalone_dir = self.root / "standalone"
        for run_dir in (owned_dir, standalone_dir):
            result = train.fit(self.make_model(cfg), data, cfg, run_dir, tokenizer=self.tokenizer)
            changed_code = artifacts._code_identity() | {"commit": "changed"}
            with self.subTest(run_dir=run_dir.name):
                with patch("src.artifacts._code_identity", return_value=changed_code):
                    with self.assertRaisesRegex(ValueError, "identity mismatch"):
                        train.fit(
                            self.make_model(cfg), data, cfg, run_dir, result.last_checkpoint,
                            tokenizer=self.tokenizer,
                        )
                self.assertEqual(
                    _last(result.last_checkpoint)["identity"]["code"], artifacts._code_identity(),
                )

    def test_tokenizer_requires_fingerprint_for_opaque_behavior(self):
        class OpaqueTokenizer:
            def __init__(self, token):
                self._token = token

            def __call__(self, text, **options):
                return {"input_ids": [self._token], "attention_mask": [1]}

            def pad(self, rows, **options):
                return PreTrainedTokenizerFast.pad(self.delegate, rows, **options)

            def get_vocab(self):
                return {"a": 17, "b": 27}

        class FingerprintedTokenizer(OpaqueTokenizer):
            def training_fingerprint(self):
                return f"constant-token:{self._token}"

        data = _data()
        rejected = OpaqueTokenizer(17)
        rejected.delegate = self.tokenizer
        with self.assertRaisesRegex(TypeError, "training_fingerprint"):
            train.fit(self.make_model(), data, self.cfg, self.root, tokenizer=rejected)
        self.assertFalse((self.root / "last.pt").exists())

        original = FingerprintedTokenizer(17)
        original.delegate = self.tokenizer
        result = train.fit(self.make_model(), data, self.cfg, self.root, tokenizer=original)
        changed = FingerprintedTokenizer(27)
        changed.delegate = self.tokenizer
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            train.fit(
                self.make_model(), data, self.cfg, self.root, result.last_checkpoint,
                tokenizer=changed,
            )

    def test_fast_tokenizer_identity_covers_backend_and_wrapper(self):
        data = _data()
        result = train.fit(self.make_model(), data, self.cfg, self.root, tokenizer=self.tokenizer)
        different_vocab = _tokenizer()
        different_vocab.add_tokens(["new"])
        different_wrapper = _tokenizer()
        different_wrapper.split_special_tokens = True
        for tokenizer in (different_vocab, different_wrapper):
            with self.subTest(tokenizer=tokenizer):
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    train.fit(
                        self.make_model(), data, self.cfg, self.root, result.last_checkpoint,
                        tokenizer=tokenizer,
                    )

    def test_epoch_resume_matches_uninterrupted(self):
        cfg = replace(
            self.cfg, training_mode="lora", head_dropout=0.35, epochs=6,
            patience=2, learning_rate=0.003, warmup_ratio=0.15,
        )
        data = _data()
        uninterrupted = self.make_model(cfg)
        with torch.no_grad():
            uninterrupted.class_head[-1].bias.copy_(torch.tensor([-10.0, 10.0]))
        interrupted = deepcopy(uninterrupted)
        full_dir, partial_dir = self.root / "full", self.root / "partial"
        train_epoch = train._train_epoch

        def with_rng_probes(*args, **kwargs):
            random.random()
            np.random.random()
            return train_epoch(*args, **kwargs)

        with patch("src.train._train_epoch", side_effect=with_rng_probes):
            full = train.fit(uninterrupted, data, cfg, full_dir, tokenizer=self.tokenizer)
        with patch("src.train._train_epoch", side_effect=[
            DEFAULT, DEFAULT, RuntimeError("interrupted"),
        ], wraps=with_rng_probes):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train.fit(interrupted, data, cfg, partial_dir, tokenizer=self.tokenizer)
        partial = _last(partial_dir / "last.pt")
        self.assertEqual(partial["epoch"], 2)
        self.assertEqual(partial["patience_counter"], 1)
        random.seed(200)
        np.random.seed(201)
        torch.manual_seed(202)
        fresh_model = self.make_model(cfg)
        with patch("src.train._train_epoch", side_effect=with_rng_probes):
            resumed = train.fit(
                fresh_model, data, cfg, partial_dir, partial_dir / "last.pt",
                tokenizer=_tokenizer(),
            )

        self.assertEqual((full.best_epoch, resumed.best_epoch), (1, 1))
        self.assertEqual(resumed.best_metric, full.best_metric)
        resumed_last, full_last = _last(resumed.last_checkpoint), _last(full.last_checkpoint)
        for state in ("model_state", "optimizer_state", "scheduler_state", "sampler_states", "metrics"):
            torch.testing.assert_close(resumed_last[state], full_last[state], atol=1e-6, rtol=1e-5)
        self.assertEqual(resumed_last["epoch"], 3)
        self.assertEqual(resumed_last["global_step"], 9)
        self.assertEqual(resumed_last["patience_counter"], 2)
        for name in ("python", "numpy"):
            self.assertEqual(resumed_last["rng_states"][name], full_last["rng_states"][name])
        torch.testing.assert_close(resumed_last["rng_states"]["torch"], full_last["rng_states"]["torch"])
        self.assertFalse(fresh_model.training)
        ids, mask = tiny_model_inputs()
        torch.testing.assert_close(
            fresh_model(ids, mask)[0], uninterrupted(ids, mask)[0], atol=1e-6, rtol=1e-5,
        )
        best_model = artifacts.load_detector(resumed.best_checkpoint)
        torch.testing.assert_close(fresh_model.state_dict(), best_model.state_dict(), atol=1e-6, rtol=1e-5)
        self.assertFalse(torch.equal(
            resumed_last["model_state"]["class_head.3.bias"], fresh_model.class_head[-1].bias
        ))

    def test_first_valid_epoch_saved_and_invalid_loss_rejected(self):
        model = self.make_model()
        with torch.no_grad():
            model.class_head[-1].bias.copy_(torch.tensor([-10.0, 10.0]))
        data = _data(validation_labels=(0, 0))
        original_tokenize = type(self.tokenizer).__call__
        with patch.object(
            type(self.tokenizer), "__call__", autospec=True,
            side_effect=lambda obj, text, **options: (
                self.fail("holdout was tokenized") if text == "HELD_OUT"
                else original_tokenize(obj, text, **options)
            ),
        ):
            result = train.fit(model, data, self.cfg, self.root / "valid", tokenizer=self.tokenizer)
        self.assertEqual((result.best_epoch, result.best_metric), (1, 0.0))
        self.assertTrue(result.best_checkpoint.is_file())
        invalid_dir = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "fp16 training requires CUDA"):
            train.fit(
                self.make_model(), data, replace(self.cfg, precision="fp16"), invalid_dir,
                tokenizer=self.tokenizer,
            )
        dann_cfg = replace(self.cfg, use_dann=True)
        with self.assertRaisesRegex(ValueError, "DANN is unavailable"):
            train.fit(self.make_model(dann_cfg), data, dann_cfg, invalid_dir, tokenizer=self.tokenizer)
        with torch.no_grad():
            model.class_head[-1].bias.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "nonfinite.*loss"):
            train.fit(model, data, self.cfg, invalid_dir, tokenizer=self.tokenizer)
        self.assertFalse((invalid_dir / "last.pt").exists())
        empty_data = replace(data, split_ids=data.split_ids | {"validation": ()})
        with self.assertRaisesRegex(ValueError, "validation.*empty"):
            train.fit(self.make_model(), empty_data, self.cfg, invalid_dir, tokenizer=self.tokenizer)

    def test_interrupted_checkpoint_keeps_previous_boundary(self):
        cfg = replace(self.cfg, epochs=2)
        model = self.make_model(cfg)
        file_save = train._save_training
        last_path = self.root / "last.pt"

        def save_first_epoch(path, state):
            if state["epoch"] == 2:
                raise OSError("simulated last checkpoint write failure")
            file_save(path, state)

        with patch("src.train._validation_epoch", side_effect=[(0.8, 0.1), (0.7, 0.2)]):
            with patch("src.train._save_training", side_effect=save_first_epoch):
                with self.assertRaisesRegex(OSError, "simulated"):
                    train.fit(model, _data(), cfg, self.root, tokenizer=self.tokenizer)

        first = _last(last_path)
        self.assertEqual((first["epoch"], first["best_epoch"]), (1, 1))
        self.assertTrue((self.root / "best-epoch-0002.pt").is_file())
        restored = artifacts.restore_training(last_path, self.make_model(cfg), first["identity"])
        self.assertEqual(restored["best_checkpoint"]["name"], "best-epoch-0001.pt")
        with patch("src.train._validation_epoch", return_value=(0.7, 0.2)):
            result = train.fit(
                self.make_model(cfg), _data(), cfg, self.root, last_path, tokenizer=self.tokenizer,
            )
        self.assertEqual((result.best_epoch, _last(result.last_checkpoint)["epoch"]), (2, 2))

    def test_resume_rejects_identity_and_best_mismatches(self):
        data = _data()
        result = train.fit(self.make_model(), data, self.cfg, self.root, tokenizer=self.tokenizer)
        for config, prepared in (
            (replace(self.cfg, epochs=2), data),
            (self.cfg, replace(data, manifest={"fixture": "changed"})),
            (self.cfg, replace(data, records=(replace(data.records[0], text="30 14"), *data.records[1:]))),
        ):
            with self.subTest(config=config, changed_data=data != prepared):
                with self.assertRaisesRegex(ValueError, "training identity mismatch"):
                    train.fit(
                        self.make_model(), prepared, config, self.root, result.last_checkpoint,
                        tokenizer=self.tokenizer,
                    )
        with patch("src.train._environment_identity", return_value={"system": "changed"}):
            with self.assertRaisesRegex(ValueError, "training identity mismatch"):
                train.fit(
                    self.make_model(), data, self.cfg, self.root, result.last_checkpoint,
                    tokenizer=self.tokenizer,
                )
        result.best_checkpoint.write_bytes(b"invalid selected weights")
        identity = _last(result.last_checkpoint)["identity"]
        with self.assertRaisesRegex(ValueError, "best checkpoint.*hash"):
            artifacts.restore_training(result.last_checkpoint, self.make_model(), identity)
        result.best_checkpoint.unlink()
        with self.assertRaisesRegex(ValueError, "best checkpoint.*missing"):
            artifacts.restore_training(result.last_checkpoint, self.make_model(), identity)
