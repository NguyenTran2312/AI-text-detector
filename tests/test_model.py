from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F
from transformers import AutoModel

from src import artifacts, model
from src.contracts import PipelineConfig
from tests.fixtures import offline_model, tiny_backbone_config, tiny_model_inputs


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(123)
        self.enterContext(offline_model())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.backbone = tiny_backbone_config()
        self.ids, self.mask = tiny_model_inputs()

    def test_lora_freezing_and_head_gradients(self):
        weights = self.root / "base.pt"
        base = AutoModel.from_config(self.backbone)
        torch.save(base.state_dict(), weights)
        cfg = PipelineConfig(
            lora_rank=2, lora_alpha=5, lora_dropout=0.15,
            lora_target_modules=("query",), head_hidden_size=12,
            head_dropout=0.2, use_dann=True,
        )
        detector = model.build_detector(cfg, self.backbone.to_dict(), weights)
        detector.train()
        self.assertTrue(detector.transformer.training)
        torch.testing.assert_close(
            detector.transformer.get_base_model().embeddings.word_embeddings.weight,
            base.embeddings.word_embeddings.weight,
        )
        lora_cfg = detector.transformer.peft_config["default"]
        self.assertEqual(lora_cfg.r, 2)
        self.assertEqual(lora_cfg.lora_alpha, 5)
        self.assertEqual(lora_cfg.lora_dropout, 0.15)
        self.assertEqual(lora_cfg.target_modules, {"query"})
        self.assertEqual(detector.class_head[0].out_features, 12)
        self.assertEqual(detector.class_head[2].p, 0.2)

        detector.update_alpha(0.3)
        labels = torch.tensor([0, 1])
        class_logits, domain_logits = detector(self.ids, self.mask)
        (F.cross_entropy(class_logits, labels) + F.cross_entropy(domain_logits, 1 - labels)).backward()

        parameters = tuple(detector.named_parameters())
        adapters = [p for name, p in parameters if ".lora_" in name]
        heads = [p for name, p in parameters if name.startswith(("class_head.", "domain_head."))]
        base_parameters = [
            p for name, p in parameters if name.startswith("transformer.") and ".lora_" not in name
        ]
        self.assertTrue(adapters and heads and base_parameters)
        self.assertTrue(all(p.requires_grad and p.grad is not None for p in adapters + heads))
        self.assertTrue(any(torch.count_nonzero(p.grad).item() for p in adapters))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in base_parameters))
        total = sum(p.numel() for _, p in parameters)
        trainable = sum(p.numel() for p in adapters + heads)
        description = model.describe_model(detector)
        self.assertEqual(description["parameter_counts"], {
            "total": total, "trainable": trainable, "optimizer": trainable,
        })

    def test_full_state_round_trip(self):
        original = model.build_detector(
            PipelineConfig(use_dann=True, lora_rank=3, head_hidden_size=11),
            self.backbone.to_dict(), None,
        )
        with torch.no_grad():
            for parameter in original.parameters():
                if parameter.requires_grad:
                    parameter.add_(0.25)
        original.eval()
        original.update_alpha(0.4)
        checkpoint = self.root / "detector.pt"
        artifacts.save_detector(checkpoint, original)

        torch.manual_seed(456)
        restored = artifacts.load_detector(checkpoint)
        self.assertFalse(restored.training)
        self.assertEqual(model.describe_model(restored), model.describe_model(original))
        self.assertEqual(restored.state_dict().keys(), original.state_dict().keys())
        with torch.inference_mode():
            for actual, expected in zip(restored(self.ids, self.mask), original(self.ids, self.mask)):
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(restored.grl.alpha, 0.4)

    def test_restore_rejects_missing_or_misshapen_weights(self):
        detector = model.build_detector(PipelineConfig(), self.backbone.to_dict(), None)
        checkpoint = self.root / "detector.pt"
        artifacts.save_detector(checkpoint, detector)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        name = "class_head.3.weight"
        state = payload["state_dict"]
        for operation, error in (("omit", "Missing key"), ("reshape", "size mismatch"), ("add", "Unexpected key")):
            with self.subTest(operation=operation):
                invalid = state.copy()
                if operation == "omit":
                    del invalid[name]
                elif operation == "reshape":
                    invalid[name] = state[name][:-1]
                else:
                    invalid["unexpected.weight"] = state[name]
                torch.save(payload | {"state_dict": invalid}, checkpoint)
                with self.assertRaisesRegex(RuntimeError, error):
                    artifacts.load_detector(checkpoint)

    def test_disabled_dann_has_no_domain_head(self):
        detector = model.build_detector(PipelineConfig(), self.backbone.to_dict(), None)
        self.assertFalse(hasattr(detector, "domain_head"))
        self.assertFalse(hasattr(detector, "grl"))
        self.assertFalse(any(name.startswith("domain_head.") for name in detector.state_dict()))
        detector.update_alpha(0.25)
        logits, domain_logits = detector(self.ids, self.mask)
        self.assertEqual(logits.shape, (2, 2))
        self.assertIsNone(domain_logits)

    def test_frozen_encoder_uses_eval_features_in_training(self):
        detector = model.build_detector(
            PipelineConfig(training_mode="frozen"), self.backbone.to_dict(), None,
        )
        detector.eval()
        self.assertFalse(detector.class_head.training)
        detector.train()
        self.assertTrue(detector.class_head.training)
        self.assertFalse(detector.transformer.training)
        self.assertTrue(all(not p.requires_grad for p in detector.transformer.parameters()))
        features = detector.extract_features(self.ids, self.mask)
        self.assertFalse(features.requires_grad)
        masked_encoder_output = detector.transformer(input_ids=self.ids, attention_mask=self.mask)
        torch.testing.assert_close(features, masked_encoder_output.last_hidden_state[:, 0, :])
        torch.testing.assert_close(features, detector.extract_features(self.ids, self.mask))
        logits, _ = detector(self.ids, self.mask)
        F.cross_entropy(logits, torch.tensor([0, 1])).backward()
        self.assertTrue(all(p.grad is not None for p in detector.class_head.parameters()))
        self.assertTrue(all(p.grad is None for p in detector.transformer.parameters()))


if __name__ == "__main__":
    unittest.main()
