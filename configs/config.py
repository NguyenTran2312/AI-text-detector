"""Load validated project configuration without importing the model stack."""

from dataclasses import asdict, fields
import json
import math
from pathlib import Path
import re

from src.contracts import BASELINE_BACKENDS, DEVELOPMENT_ROLES, INPUT_ROLES, SPLIT_ROLES, PipelineConfig

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_RUN_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9_-])?")
_WINDOWS_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
}


_ENCODER_ASSET_PATHS = ("tokenizer_path", "backbone_config_path", "initial_weights_path")


def config_snapshot(cfg: PipelineConfig) -> dict:
    """Serialize resolved local paths consistently in provenance and checkpoints."""
    config = asdict(cfg)
    config["output_root"] = str(cfg.output_root.resolve())
    config["paths"] = {role: str(path.resolve()) for role, path in cfg.paths.items()}
    for field in _ENCODER_ASSET_PATHS:
        if config[field] is not None:
            config[field] = str(config[field].resolve())
    return config


def load_config(path: Path, overrides: dict) -> PipelineConfig:
    """Resolve defaults, the JSON object, and then explicit top-level overrides."""
    path = Path(path).resolve()
    raw = json.loads(
        path.read_text(encoding="utf-8-sig"),
        object_pairs_hook=_unique_keys,
        parse_constant=_reject_constant,
    )
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a JSON object")
    if not isinstance(overrides, dict):
        raise ValueError("overrides must be a dictionary")
    keys = {definition.name for definition in fields(PipelineConfig)}
    unknown = (raw.keys() | overrides.keys()) - keys
    if unknown:
        ordered = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"unknown configuration fields: {ordered}")

    options = raw | overrides
    if "paths" in options:
        paths = _role_mapping(options["paths"], INPUT_ROLES, "paths")
        options["paths"] = {
            role: _local_path(value, path.parent, f"paths.{role}")
            for role, value in paths.items()
        }
    if options.get("split_ids") is not None:
        splits = _role_mapping(options["split_ids"], SPLIT_ROLES, "split_ids")
        options["split_ids"] = {
            role: _strings(value, f"split_ids.{role}") for role, value in splits.items()
        }
    if "lora_target_modules" in options:
        options["lora_target_modules"] = _strings(
            options["lora_target_modules"], "lora_target_modules"
        )
    if "output_root" in options:
        options["output_root"] = _local_path(options["output_root"], path.parent, "output_root")
    else:
        options["output_root"] = _PROJECT_ROOT / PipelineConfig().output_root

    for field in _ENCODER_ASSET_PATHS:
        if options.get(field) is not None:
            options[field] = _local_path(options[field], path.parent, field)

    cfg = PipelineConfig(**options)
    validate_config(cfg, require_experiment_fields=True)
    return cfg


def validate_config(cfg: PipelineConfig, *, require_experiment_fields: bool = False) -> None:
    """Validate a resolved config, including the required inputs for a file-backed run."""
    _role_mapping(cfg.paths, INPUT_ROLES, "paths")
    if any(not isinstance(path, Path) for path in cfg.paths.values()):
        raise ValueError("paths must contain Path values")
    if any(
        getattr(cfg, field) is not None and not isinstance(getattr(cfg, field), Path)
        for field in _ENCODER_ASSET_PATHS
    ):
        raise ValueError("encoder asset paths must be local Path values")
    if type(cfg.allow_random_init) is not bool:
        raise ValueError("allow_random_init must be a boolean")
    if cfg.initial_weights_path is not None and cfg.allow_random_init:
        raise ValueError("choose either initial_weights_path or allow_random_init")
    if cfg.baseline_kind is not None and (
        not isinstance(cfg.baseline_kind, str) or cfg.baseline_kind not in BASELINE_BACKENDS
    ):
        raise ValueError("unsupported baseline_kind")
    _number(cfg.baseline_c, "baseline_c", minimum=0, inclusive_minimum=False)
    if not math.isfinite(1 / cfg.baseline_c):
        raise ValueError("baseline_c must have a finite reciprocal")
    if not isinstance(cfg.output_root, Path):
        raise ValueError("output_root must be a Path")
    if cfg.run_id is not None and (
        not isinstance(cfg.run_id, str)
        or _RUN_ID.fullmatch(cfg.run_id) is None
        or cfg.run_id.split(".")[0].upper() in _WINDOWS_DEVICE_NAMES
    ):
        raise ValueError("run_id must be a portable directory name up to 64 characters")

    for field in ("max_len", "lora_rank", "lora_alpha", "epochs", "batch_size", "accum_steps"):
        _integer(getattr(cfg, field), field, minimum=1)
    for field in ("patience", "num_workers"):
        _integer(getattr(cfg, field), field, minimum=0)
    _integer(cfg.seed, "seed", minimum=0, maximum=2**32 - 1)
    if cfg.head_hidden_size is not None:
        _integer(cfg.head_hidden_size, "head_hidden_size", minimum=1)
    for field in ("learning_rate", "max_grad_norm"):
        _number(getattr(cfg, field), field, minimum=0, inclusive_minimum=False)
    _number(cfg.weight_decay, "weight_decay", minimum=0)
    _number(cfg.grad_scaler_init_scale, "grad_scaler_init_scale", minimum=0, inclusive_minimum=False)
    if cfg.loss_weighting not in ("natural", "domain_label_independent", "domain_label_balanced"):
        raise ValueError("unsupported loss_weighting policy")
    if cfg.baseline_kind is not None and cfg.loss_weighting != "natural":
        raise ValueError("loss_weighting is supported only by the encoder trainer")
    for field in ("lora_dropout", "head_dropout"):
        _number(getattr(cfg, field), field, minimum=0, exclusive_maximum=1)
    _number(cfg.warmup_ratio, "warmup_ratio", minimum=0, exclusive_maximum=1)
    _strings(cfg.lora_target_modules, "lora_target_modules")
    if not isinstance(cfg.backbone, str) or not cfg.backbone.strip():
        raise ValueError("backbone must be a non-empty string")
    if cfg.revision is not None and (not isinstance(cfg.revision, str) or not cfg.revision.strip()):
        raise ValueError("revision must be a non-empty string when specified")
    if not isinstance(cfg.use_dann, bool) or not isinstance(cfg.pin_memory, bool):
        raise ValueError("use_dann and pin_memory must be booleans")
    if cfg.training_mode not in ("lora", "frozen"):
        raise ValueError("training_mode must be lora or frozen")
    if cfg.precision not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError("precision must be auto, fp32, fp16, or bf16")
    if cfg.selection_metric != "macro_f1":
        raise ValueError("selection_metric must be macro_f1")

    if cfg.calibration_fpr_budget is not None:
        _number(cfg.calibration_fpr_budget, "calibration_fpr_budget", minimum=0, exclusive_maximum=1)
    elif require_experiment_fields:
        raise ValueError("calibration_fpr_budget must be supplied explicitly")
    _validate_split_plan(cfg, require_experiment_fields)


def _validate_split_plan(cfg: PipelineConfig, required: bool) -> None:
    if cfg.development_ratios is not None and cfg.split_ids is not None:
        raise ValueError("choose either development_ratios or split_ids")
    if cfg.development_ratios is not None:
        ratios = _role_mapping(cfg.development_ratios, DEVELOPMENT_ROLES, "development_ratios")
        if set(ratios) != set(DEVELOPMENT_ROLES):
            raise ValueError("development_ratios must define train, validation, and calibration")
        for role, value in ratios.items():
            _number(
                value, f"development_ratios.{role}",
                minimum=0, exclusive_maximum=1, inclusive_minimum=False,
            )
        if not math.isclose(math.fsum(ratios.values()), 1, rel_tol=0, abs_tol=1e-9):
            raise ValueError("development_ratios must sum to one")
    elif cfg.split_ids is not None:
        splits = _role_mapping(cfg.split_ids, SPLIT_ROLES, "split_ids")
        if not set(DEVELOPMENT_ROLES).issubset(splits):
            raise ValueError("split_ids must define train, validation, and calibration")
        seen = set()
        for role, value in splits.items():
            ids = _strings(value, f"split_ids.{role}")
            if seen.intersection(ids):
                raise ValueError("split_ids cannot overlap across roles")
            seen.update(ids)
    elif required:
        raise ValueError("supply development_ratios or explicit split_ids")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate configuration key: {key}")
        obj[key] = value
    return obj


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant in configuration: {value}")


def _role_mapping(value: object, roles: tuple[str, ...], name: str) -> dict:
    if not isinstance(value, dict) or not value.keys() <= set(roles):
        raise ValueError(f"{name} must be a dictionary keyed by valid roles")
    return value


def _local_path(value: object, base: Path, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip() or "://" in str(value):
        raise ValueError(f"{name} must be a non-empty local path")
    return (base / value).resolve()


def _strings(value: object, name: str) -> tuple[str, ...]:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
        or len(value) != len(set(value))
    ):
        raise ValueError(f"{name} must contain unique non-empty strings")
    return tuple(value)


def _integer(value: object, name: str, *, minimum: int, maximum: int | None = None) -> None:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be an integer in the allowed range")


def _number(
    value: object,
    name: str,
    *,
    minimum: float,
    exclusive_maximum: float | None = None,
    inclusive_minimum: bool = True,
) -> None:
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if (
        not finite
        or value < minimum
        or (not inclusive_minimum and value == minimum)
        or (exclusive_maximum is not None and value >= exclusive_maximum)
    ):
        raise ValueError(f"{name} must be a finite number in the allowed range")
