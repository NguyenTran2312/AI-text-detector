"""Construct the CLS detector from a local architecture and optional encoder weights."""

import json
import logging
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from configs.config import validate_config
from src.contracts import PipelineConfig

logger = logging.getLogger(__name__)

DETECTOR_CONFIG_FIELDS = (
    "training_mode", "lora_rank", "lora_alpha", "lora_dropout", "lora_target_modules",
    "head_hidden_size", "head_dropout", "use_dann",
)


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)


class DANN_TextDetector(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: PipelineConfig):
        super().__init__()
        self.use_dann = cfg.use_dann
        self._detector_config = {name: getattr(cfg, name) for name in DETECTOR_CONFIG_FIELDS}
        self._detector_config["lora_target_modules"] = tuple(cfg.lora_target_modules)
        self._encoder_frozen = cfg.training_mode == "frozen"

        if self._encoder_frozen:
            self.transformer = encoder.requires_grad_(False).eval()
        else:
            from peft import LoraConfig, TaskType, get_peft_model

            self.transformer = get_peft_model(
                encoder,
                LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=cfg.lora_rank,
                    lora_alpha=cfg.lora_alpha,
                    target_modules=list(cfg.lora_target_modules),
                    lora_dropout=cfg.lora_dropout,
                ),
            )

        hidden_size = encoder.config.hidden_size
        head_hidden_size = cfg.head_hidden_size or hidden_size
        self.class_head = _binary_head(hidden_size, head_hidden_size, cfg.head_dropout)
        if self.use_dann:
            self.grl = GradientReversalLayer(alpha=0.0)
            self.domain_head = _binary_head(hidden_size, head_hidden_size, cfg.head_dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._encoder_frozen:
            self.transformer.eval()
        return self

    def update_alpha(self, new_alpha: float) -> None:
        if self.use_dann:
            self.grl.alpha = float(new_alpha)

    def extract_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return the first-token representation with the supplied attention mask."""
        return cls_features(self.transformer, input_ids, attention_mask)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.extract_features(input_ids, attention_mask)
        class_logits = self.class_head(features)
        domain_logits = self.domain_head(self.grl(features)) if self.use_dann else None
        return class_logits, domain_logits


def _binary_head(input_size: int, hidden_size: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_size, 2),
    )


def cls_features(
    encoder: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Read the first-token representation from the supplied masked batch."""
    outputs = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    return outputs.last_hidden_state[:, 0, :]


def build_encoder(
    backbone_config: dict, initial_weights: Path | None, *, require_complete_config: bool = False,
) -> nn.Module:
    """Construct the local Transformer and optionally restore raw encoder tensors."""
    if not isinstance(backbone_config, dict) or not isinstance(backbone_config.get("model_type"), str):
        raise ValueError("backbone_config must contain a Transformers model_type")
    config_fields = backbone_config.copy()
    model_type = config_fields.pop("model_type")
    encoder_config = AutoConfig.for_model(model_type, **config_fields)
    if require_complete_config:
        # Transformers uses integer id2label keys in memory and string keys in JSON.
        normalized = json.loads(json.dumps(encoder_config.to_dict(), allow_nan=False))
        serialized = json.loads(json.dumps(backbone_config, allow_nan=False))
        different = normalized.keys() ^ serialized.keys()
        different.update(
            field for field in normalized.keys() & serialized.keys()
            if normalized[field] != serialized[field]
        )
        if different:
            fields = ", ".join(sorted(different))
            raise ValueError(f"detector artifact requires complete normalized backbone_config: {fields}")
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    if initial_weights is not None:
        state_dict = torch.load(Path(initial_weights), map_location="cpu", weights_only=True)
        encoder.load_state_dict(state_dict, strict=True)
    return encoder


def build_detector(
    cfg: PipelineConfig, backbone_config: dict, initial_weights: Path | None, *,
    require_complete_backbone_config: bool = False,
) -> nn.Module:
    """Build the trainable detector using a local architecture and optional encoder weights."""
    validate_config(cfg)
    encoder = build_encoder(
        backbone_config, initial_weights, require_complete_config=require_complete_backbone_config,
    )
    detector = DANN_TextDetector(encoder, cfg)
    counts = describe_model(detector)["parameter_counts"]
    logger.info(
        "Detector parameters total=%d trainable=%d optimizer=%d",
        counts["total"], counts["trainable"], counts["optimizer"],
    )
    return detector


def describe_model(model: nn.Module) -> dict:
    """Return reconstruction settings and counts for a trainable-only optimizer."""
    if not isinstance(model, DANN_TextDetector):
        raise TypeError("expected a detector built from the CLS encoder architecture")
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "backbone_config": model.transformer.config.to_dict(),
        "detector_config": dict(model._detector_config),
        "parameter_counts": {"total": total, "trainable": trainable, "optimizer": trainable},
    }
