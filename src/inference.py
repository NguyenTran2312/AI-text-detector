"""Verify and score local bundles with a frozen encoder input contract."""

from dataclasses import asdict
from importlib.metadata import version
import math
from pathlib import Path
import platform
import re
from shutil import copyfile

from src.artifacts import _file_sha256, _json_sha256, publish_directory, read_json, write_json_atomic
from src.contracts import ModelBundle, Record, ScoredRecord, ThresholdArtifact

MANIFEST = "manifest.json"
PROTOCOL = "protocol.json"
THRESHOLD = "threshold.json"
DETECTOR = "detector.pt"
SCORING = "scoring.json"
_TOKENIZER = "tokenizer"
_ENCODER_FILES = {
    DETECTOR, SCORING, f"{_TOKENIZER}/tokenizer.json", f"{_TOKENIZER}/tokenizer_config.json",
}
_LABELS = {"human": 0, "machine": 1}
_PREPROCESSING = {
    "version": 1,
    "text": "original nonblank Unicode text",
    "add_special_tokens": True,
    "truncation": True,
    "padding": "longest in batch",
    "pooling": "first token",
    "score": "softmax class 1",
    "precision": "cpu fp32",
}
_SCORE_BATCH_SIZE = 32


def _members(root: Path) -> set[str]:
    members = set()
    for member in root.rglob("*"):
        name = member.relative_to(root).as_posix()
        if member.is_symlink() or getattr(member, "is_junction", lambda: False)():
            raise ValueError(f"bundle member cannot be a link: {name}")
        if member.is_file():
            members.add(name)
        elif not member.is_dir():
            raise ValueError(f"invalid bundle member: {name}")
    return members


def _model_hash(files: dict) -> str:
    scoring_files = {name: digest for name, digest in files.items() if name not in (PROTOCOL, THRESHOLD)}
    return _json_sha256({"schema_version": 1, "backend": "encoder", "files": scoring_files})


def load_bundle(root: Path) -> ModelBundle:
    """Verify every local member and its manifest before any model is reconstructed."""
    root = Path(root).resolve()
    members = _members(root)
    if MANIFEST not in members:
        raise ValueError(f"bundle manifest is missing: {root / MANIFEST}")
    manifest = read_json(root / MANIFEST)
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported bundle schema")
    if manifest.get("backend") != "encoder":
        raise ValueError(f"unsupported bundle backend: {manifest.get('backend')!r}; use encoder")
    stage = manifest.get("stage")
    if stage not in ("model", "calibrated"):
        raise ValueError("bundle stage must be model or calibrated")
    files = manifest.get("files")
    required = _ENCODER_FILES | {PROTOCOL}
    if stage == "calibrated":
        required.add(THRESHOLD)
    if not isinstance(files, dict) or not required <= files.keys():
        raise ValueError("bundle manifest is missing required members")
    if any(name not in required and not name.startswith(f"{_TOKENIZER}/") for name in files):
        raise ValueError("bundle manifest has unexpected members")
    if files.keys() != members - {MANIFEST}:
        raise ValueError("bundle member list mismatch")
    for name, expected in files.items():
        if _file_sha256(root / name) != expected:
            raise ValueError(f"bundle hash mismatch: {name}")
    if manifest.get("model_hash") != _model_hash(files):
        raise ValueError("bundle model identity mismatch")
    scoring = read_json(root / SCORING)
    if (
        scoring.get("preprocessing") != _PREPROCESSING
        or scoring.get("label_map") != _LABELS
        or type(scoring.get("max_len")) is not int or scoring["max_len"] < 1
        or scoring.get("batch_size") != _SCORE_BATCH_SIZE
        or not isinstance(scoring.get("dependencies"), dict)
    ):
        raise ValueError("unsupported encoder scoring configuration")
    protocol = read_json(root / PROTOCOL)
    _validate_protocol(protocol, manifest["model_hash"])
    if stage == "calibrated":
        if manifest.get("parent_model_hash") != manifest["model_hash"]:
            raise ValueError("calibrated bundle's parent model identity mismatch")
        _validate_threshold(read_json(root / THRESHOLD), protocol, manifest["model_hash"])
    return ModelBundle(root, "encoder", manifest)


def _validate_protocol(protocol: dict, model_hash: str) -> None:
    shortlist = protocol.get("shortlist")
    seeds = protocol.get("seeds")
    hashes = protocol.get("split_hashes")
    calibration = protocol.get("calibration")
    if (
        protocol.get("schema_version") != 1
        or not isinstance(shortlist, list) or not shortlist
        or not all(isinstance(entry, dict) for entry in shortlist)
        or not any(entry.get("model_hash") == model_hash for entry in shortlist)
        or not isinstance(seeds, list) or not seeds or not all(type(seed) is int for seed in seeds)
        or not isinstance(protocol.get("config"), dict)
        or not _is_hash(protocol.get("data_manifest_sha256"))
        or not _is_hash(protocol.get("split_sha256"))
        or not isinstance(hashes, dict) or not {"train", "validation", "calibration"} <= hashes.keys()
        or not all(_is_hash(digest) for digest in hashes.values())
        or not isinstance(calibration, dict)
        or calibration.get("algorithm") != "maximize_tpr_at_empirical_fpr_budget"
        or type(calibration.get("algorithm_version")) is not int
        or calibration["algorithm_version"] != 1
        or not _is_probability(calibration.get("fpr_budget")) or calibration["fpr_budget"] == 1
    ):
        raise ValueError("invalid frozen experiment protocol")


def _is_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _is_probability(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _validate_threshold(payload: dict, protocol: dict, model_hash: str) -> None:
    try:
        rule = ThresholdArtifact(**payload)
    except TypeError as error:
        raise ValueError("invalid threshold artifact fields") from error
    if rule.model_hash != model_hash:
        raise ValueError("threshold model identity mismatch")
    if rule.calibration_hash != protocol["split_hashes"]["calibration"]:
        raise ValueError("threshold calibration split identity mismatch")
    if (
        type(rule.algorithm_version) is not int
        or rule.algorithm_version != protocol["calibration"]["algorithm_version"]
        or not _is_probability(rule.budget) or rule.budget != protocol["calibration"]["fpr_budget"]
        or not isinstance(rule.achieved_rates, dict)
        or not (
            (rule.mode == "threshold" and _is_probability(rule.value))
            or (rule.mode == "reject_all" and rule.value is None)
        )
    ):
        raise ValueError("threshold rule does not match the frozen protocol")


def _local_tokenizer(path: Path):
    from transformers import AutoTokenizer, PretrainedConfig

    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError(f"tokenizer must be a local directory: {path}")
    return AutoTokenizer.from_pretrained(
        path, config=PretrainedConfig(), local_files_only=True, use_fast=True, trust_remote_code=False,
    )


def _require_exportable_tokenizer(tokenizer) -> None:
    from transformers import PreTrainedTokenizerFast

    if not isinstance(tokenizer, PreTrainedTokenizerFast) or not type(tokenizer).__module__.startswith(
        "transformers."
    ):
        raise ValueError("encoder bundle export requires a built-in fast Transformers tokenizer")
    if tokenizer.padding_side != "right" or tokenizer.pad_token_id is None:
        raise ValueError("encoder scoring requires a right-padding tokenizer with a pad token")


def export_encoder_bundle(
    root: Path, checkpoint: Path, *, tokenizer, max_len: int, protocol: dict,
) -> ModelBundle:
    """Publish the selected detector and tokenizer as an immutable model stage."""
    from src.dataset import tokenizer_sha256

    _require_exportable_tokenizer(tokenizer)
    if len(protocol.get("shortlist", ())) != 1:
        raise ValueError("encoder bundle export requires one validation-selected checkpoint")
    with publish_directory(root) as output:
        copyfile(checkpoint, output / DETECTOR)
        if _file_sha256(output / DETECTOR) != protocol["shortlist"][0]["checkpoint_sha256"]:
            raise ValueError("selected checkpoint hash mismatch")
        tokenizer.save_pretrained(output / _TOKENIZER, legacy_format=False)
        reloaded = _local_tokenizer(output / _TOKENIZER)
        if tokenizer_sha256(reloaded) != tokenizer_sha256(tokenizer):
            raise ValueError("exported tokenizer behavior differs after local reload")
        write_json_atomic(output / SCORING, {
            "preprocessing": _PREPROCESSING,
            "label_map": _LABELS,
            "max_len": max_len,
            "batch_size": _SCORE_BATCH_SIZE,
            "dependencies": {
                "python": platform.python_version(),
                **{name: version(name) for name in ("torch", "transformers", "tokenizers", "peft")},
            },
        })
        files = {name: _file_sha256(output / name) for name in sorted(_members(output))}
        model_hash = _model_hash(files)
        shortlist = [{**protocol["shortlist"][0], "model_hash": model_hash}]
        write_json_atomic(output / PROTOCOL, protocol | {"shortlist": shortlist})
        files[PROTOCOL] = _file_sha256(output / PROTOCOL)
        write_json_atomic(output / MANIFEST, {
            "schema_version": 1, "backend": "encoder", "stage": "model",
            "files": files, "model_hash": model_hash,
        })
        bundle = load_bundle(output)
    return ModelBundle(Path(root).resolve(), bundle.backend, bundle.manifest)


def attach_threshold(root: Path, parent: ModelBundle, rule: ThresholdArtifact) -> ModelBundle:
    """Copy the verified scoring assets and freeze a threshold in a child directory."""
    parent = load_bundle(parent.root)
    if parent.manifest["stage"] != "model":
        raise ValueError("calibration requires a model-stage bundle")
    require_output_outside_bundle(root, parent)
    files = parent.manifest["files"].copy()
    model_hash = parent.manifest["model_hash"]
    with publish_directory(root) as output:
        for name in files:
            member = output / name
            member.parent.mkdir(parents=True, exist_ok=True)
            copyfile(parent.root / name, member)
        write_json_atomic(output / THRESHOLD, asdict(rule))
        files[THRESHOLD] = _file_sha256(output / THRESHOLD)
        write_json_atomic(output / MANIFEST, parent.manifest | {
            "stage": "calibrated", "files": files, "parent_model_hash": model_hash,
        })
        bundle = load_bundle(output)
    return ModelBundle(Path(root).resolve(), bundle.backend, bundle.manifest)


def require_output_outside_bundle(output: Path, bundle: ModelBundle) -> None:
    if Path(output).resolve().is_relative_to(bundle.root):
        raise ValueError("output must be outside the immutable input bundle")


def get_threshold(bundle: ModelBundle) -> ThresholdArtifact:
    """Retrieve the rule from a verified calibrated bundle."""
    if bundle.manifest["stage"] != "calibrated":
        raise ValueError("a calibrated bundle is required; run calibrate with a model-stage bundle")
    return ThresholdArtifact(**read_json(bundle.root / THRESHOLD))


def score_records(bundle: ModelBundle, records: tuple[Record, ...]) -> tuple[ScoredRecord, ...]:
    """Score in input order using text alone, at either bundle stage."""
    bundle = load_bundle(bundle.root)
    return _score_encoder(bundle, records)


def _score_encoder(bundle: ModelBundle, records: tuple[Record, ...]) -> tuple[ScoredRecord, ...]:
    import torch

    from src.artifacts import load_detector
    from src.dataset import InferenceDataset, make_loader

    ids = set()
    for row in records:
        if not isinstance(row.id, str) or not row.id.strip() or row.id in ids:
            raise ValueError("scoring requires unique nonblank record IDs")
        if not isinstance(row.text, str) or not row.text.strip():
            raise ValueError(f"scoring requires nonblank text for {row.id}")
        ids.add(row.id)
    if not records:
        return ()
    config = read_json(bundle.root / SCORING)
    tokenizer = _local_tokenizer(bundle.root / _TOKENIZER)
    _require_exportable_tokenizer(tokenizer)
    detector = load_detector(bundle.root / DETECTOR).float()
    dataset = InferenceDataset(records, tokenizer, config["max_len"])
    batches = make_loader(
        dataset, tokenizer, batch_size=config["batch_size"], generator=torch.Generator(),
    )
    scores = []
    with torch.inference_mode():
        for batch in batches:
            logits, _ = detector(batch["input_ids"], batch["attention_mask"])
            scores.extend(torch.softmax(logits, dim=-1)[:, _LABELS["machine"]].tolist())
    if not all(math.isfinite(value) for value in scores):
        raise FloatingPointError("detector produced a nonfinite score")
    return tuple(ScoredRecord(record_id, value) for record_id, value in zip(dataset.ids, scores, strict=True))
