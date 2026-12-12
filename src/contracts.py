"""Types shared by preparation, training, calibration, and inference."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

DEVELOPMENT_ROLES = ("train", "validation", "calibration")
SPLIT_ROLES = (*DEVELOPMENT_ROLES, "final_test", "adaptation")
INPUT_ROLES = (*SPLIT_ROLES, "development", "predict")
BASELINE_BACKENDS = {
    "tfidf_word": "tfidf_lr",
    "tfidf_char": "tfidf_lr",
    "majority": "diagnostic",
    "length": "diagnostic",
    "frozen_features_lr": "frozen_features_lr",
}
DANN_UNAVAILABLE = (
    "DANN is unavailable. Set use_dann=false to run source-only training. "
    "Adaptation requires an independent unlabeled target pool and a verified trainer."
)


@dataclass(frozen=True)
class PipelineConfig:
    paths: dict[str, Path] = field(default_factory=dict)
    split_ids: dict[str, tuple[str, ...]] | None = None
    development_ratios: dict[str, float] | None = None
    seed: int = 42
    backbone: str = "roberta-base"
    revision: str | None = None
    max_len: int = 256
    training_mode: Literal["lora", "frozen"] = "lora"
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: tuple[str, ...] = ("query", "value")
    head_hidden_size: int | None = None
    head_dropout: float = 0.3
    use_dann: bool = False
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.0
    max_grad_norm: float = 1.0
    epochs: int = 3
    patience: int = 1
    batch_size: int = 16
    accum_steps: int = 2
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"
    loss_weighting: Literal["natural", "domain_label_independent", "domain_label_balanced"] = "natural"
    grad_scaler_init_scale: float = 65536.0
    num_workers: int = 0
    pin_memory: bool = False
    selection_metric: Literal["macro_f1"] = "macro_f1"
    calibration_fpr_budget: float | None = None
    output_root: Path = Path("outputs/runs")
    run_id: str | None = None
    baseline_kind: str | None = None
    baseline_c: float = 1.0
    tokenizer_path: Path | None = None
    backbone_config_path: Path | None = None
    initial_weights_path: Path | None = None
    allow_random_init: bool = False


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    label: int | None
    group_id: str
    source: str | None = None
    generator: str | None = None


@dataclass(frozen=True)
class PreparedData:
    records: tuple[Record, ...]
    split_ids: dict[str, tuple[str, ...]]
    manifest: dict


@dataclass(frozen=True)
class ScoredRecord:
    id: str
    score: float


@dataclass(frozen=True)
class MetricReport:
    metrics: dict
    counts: dict
    undefined_reasons: dict
    subgroups: dict


@dataclass(frozen=True)
class ThresholdArtifact:
    mode: Literal["threshold", "reject_all"]
    value: float | None
    budget: float
    calibration_hash: str
    model_hash: str
    achieved_rates: dict
    algorithm_version: int = 1


@dataclass(frozen=True)
class TrainingResult:
    run_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path
    best_epoch: int
    best_metric: float


@dataclass(frozen=True)
class ModelBundle:
    root: Path
    backend: Literal["encoder", "tfidf_lr", "diagnostic", "frozen_features_lr"]
    manifest: dict
