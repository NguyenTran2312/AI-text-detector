"""Verify and score local bundles with a frozen text input contract."""

from dataclasses import asdict
from importlib.metadata import version
import math
from pathlib import Path
import platform
import re
from shutil import copyfile

from src.artifacts import _file_sha256, _json_sha256, publish_directory, read_json, write_json_atomic
from src.contracts import BASELINE_BACKENDS, ModelBundle, Record, ScoredRecord, ThresholdArtifact

MANIFEST = "manifest.json"
PROTOCOL = "protocol.json"
THRESHOLD = "threshold.json"
DETECTOR = "detector.pt"
SCORING = "scoring.json"
TOKENIZER = "tokenizer"
BASELINE = "baseline.json"
BACKBONE = "backbone.json"
ENCODER_WEIGHTS = "encoder.pt"
_TOKENIZER_FILES = {f"{TOKENIZER}/tokenizer.json", f"{TOKENIZER}/tokenizer_config.json"}
_BACKEND_FILES = {
    "encoder": {DETECTOR, SCORING} | _TOKENIZER_FILES,
    "frozen_features_lr": {BASELINE, SCORING, BACKBONE, ENCODER_WEIGHTS} | _TOKENIZER_FILES,
    "tfidf_lr": {BASELINE, SCORING},
    "diagnostic": {BASELINE, SCORING},
}
_BASELINE_PREPROCESSING = {"version": 1, "text": "original nonblank Unicode text"}
_FIT_ONLY = "scoring_only"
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
_FROZEN_PREPROCESSING = _PREPROCESSING | {"score": "logistic probability of class 1"}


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


def _model_hash(backend: str, files: dict) -> str:
    scoring_files = {name: digest for name, digest in files.items() if name not in (PROTOCOL, THRESHOLD)}
    return _json_sha256({"schema_version": 1, "backend": backend, "files": scoring_files})


def load_bundle(root: Path) -> ModelBundle:
    """Verify every local member and its manifest before any model is reconstructed."""
    root = Path(root).resolve()
    members = _members(root)
    if MANIFEST not in members:
        raise ValueError(f"bundle manifest is missing: {root / MANIFEST}")
    manifest = read_json(root / MANIFEST)
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported bundle schema")
    backend = manifest.get("backend")
    if not isinstance(backend, str) or backend not in _BACKEND_FILES:
        raise ValueError(f"unsupported bundle backend: {backend!r}")
    stage = manifest.get("stage")
    if stage not in ("model", "calibrated"):
        raise ValueError("bundle stage must be model or calibrated")
    files = manifest.get("files")
    required = _BACKEND_FILES[backend] | {PROTOCOL}
    if stage == "calibrated":
        required.add(THRESHOLD)
    if not isinstance(files, dict) or not required <= files.keys():
        raise ValueError("bundle manifest is missing required members")
    tokenizer_extras = {
        name for name in files
        if backend in ("encoder", "frozen_features_lr") and name.startswith(f"{TOKENIZER}/")
    }
    if files.keys() != required | tokenizer_extras:
        raise ValueError("bundle manifest has unexpected members")
    if files.keys() != members - {MANIFEST}:
        raise ValueError("bundle member list mismatch")
    for name, expected in files.items():
        if _file_sha256(root / name) != expected:
            raise ValueError(f"bundle hash mismatch: {name}")
    if manifest.get("model_hash") != _model_hash(backend, files):
        raise ValueError("bundle model identity mismatch")
    _validate_scoring(read_json(root / SCORING), backend)
    protocol = read_json(root / PROTOCOL)
    if protocol.get("eligibility") == _FIT_ONLY:
        fit = protocol.get("fit")
        if (
            stage != "model" or protocol.get("schema_version") != 1
            or protocol.get("model_hash") != manifest["model_hash"]
            or not isinstance(fit, dict) or not _is_hash(fit.get("train_sha256"))
            or not isinstance(fit.get("config"), dict)
        ):
            raise ValueError("invalid scoring-only fit provenance")
    else:
        _validate_protocol(protocol, manifest["model_hash"], require_registration=backend != "encoder")
    if backend == "encoder":
        _validate_encoder_checkpoint(protocol, manifest["model_hash"], files[DETECTOR])
    if stage == "calibrated":
        if manifest.get("parent_model_hash") != manifest["model_hash"]:
            raise ValueError("calibrated bundle's parent model identity mismatch")
        _validate_threshold(read_json(root / THRESHOLD), protocol, manifest["model_hash"])
        if "calibration_completion" in manifest:
            parent = {key: value for key, value in manifest.items()
                      if key not in ("parent_model_hash", "calibration_completion")}
            parent["stage"] = "model"
            parent["files"] = {name: digest for name, digest in files.items() if name != THRESHOLD}
            if manifest["calibration_completion"] != _calibration_completion(
                parent, protocol["split_hashes"]["calibration"],
            ):
                raise ValueError("calibration completion does not match the parent model manifest or split")
    elif "calibration_completion" in manifest:
        raise ValueError("calibration completion requires a calibrated bundle")
    return ModelBundle(root, backend, manifest)


def _validate_scoring(scoring: dict, backend: str) -> None:
    if scoring.get("label_map") != _LABELS or not isinstance(scoring.get("dependencies"), dict):
        raise ValueError("invalid scoring label map or dependencies")
    kind = scoring.get("baseline_kind")
    if backend != "encoder" and (
        not isinstance(kind, str) or BASELINE_BACKENDS.get(kind) != backend
    ):
        raise ValueError("baseline scoring kind does not match bundle backend")
    if backend in ("encoder", "frozen_features_lr"):
        preprocessing = _PREPROCESSING if backend == "encoder" else _FROZEN_PREPROCESSING
        if (
            scoring.get("preprocessing") != preprocessing
            or type(scoring.get("max_len")) is not int or scoring["max_len"] < 1
            or scoring.get("batch_size") != _SCORE_BATCH_SIZE
        ):
            raise ValueError("unsupported encoder scoring configuration")
    elif scoring.get("preprocessing") != _BASELINE_PREPROCESSING:
        raise ValueError("unsupported baseline scoring configuration")


def _validate_protocol(protocol: dict, model_hash: str, *, require_registration: bool) -> None:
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
    if require_registration or {"registration_sha256", "selected_run_id", "fit"} & protocol.keys():
        _require_registration(protocol)
        selected = [
            entry for entry in shortlist if entry.get("run_id") == protocol.get("selected_run_id")
        ]
        fit = protocol.get("fit")
        config = protocol["config"]
        if (
            len(selected) != 1
            or selected[0].get("model_hash") != model_hash
            or selected[0].get("config_sha256") != _json_sha256(config)
            or config.get("run_id") != protocol.get("selected_run_id")
            or config.get("seed") != selected[0].get("seed") or config.get("seed") not in seeds
            or not isinstance(fit, dict) or fit.get("train_sha256") != hashes["train"]
            or fit.get("config") != config
        ):
            raise ValueError("registered model does not match the frozen shortlist")


def _validate_encoder_checkpoint(protocol: dict, model_hash: str, detector_digest: str) -> None:
    if protocol.get("eligibility") == _FIT_ONLY:
        digests = [protocol["fit"].get("checkpoint_sha256")]
    elif "selected_run_id" in protocol:
        digests = [
            entry.get("checkpoint_sha256") for entry in protocol["shortlist"]
            if entry.get("run_id") == protocol["selected_run_id"]
        ]
        digests.append(protocol["fit"].get("checkpoint_sha256"))
    else:
        digests = [
            entry.get("checkpoint_sha256") for entry in protocol["shortlist"]
            if entry.get("model_hash") == model_hash
        ]
    if not digests or any(digest != detector_digest for digest in digests):
        raise ValueError("encoder checkpoint hash mismatch with verified detector member")


def _require_registration(protocol: dict) -> None:
    if not _is_hash(protocol.get("registration_sha256")):
        raise ValueError("a valid experiment registration_sha256 is required")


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


def export_tokenizer(output: Path, tokenizer) -> None:
    from src.dataset import tokenizer_sha256

    _require_exportable_tokenizer(tokenizer)
    destination = output / TOKENIZER
    tokenizer.save_pretrained(destination, legacy_format=False)
    if tokenizer_sha256(_local_tokenizer(destination)) != tokenizer_sha256(tokenizer):
        raise ValueError("exported tokenizer behavior differs after local reload")


def export_encoder_bundle(
    root: Path, checkpoint: Path, *, tokenizer, max_len: int, protocol: dict,
    for_selection: bool = False,
) -> ModelBundle:
    """Publish the selected detector and tokenizer as an immutable model stage."""
    if len(protocol.get("shortlist", ())) != 1:
        raise ValueError("encoder bundle export requires one validation-selected checkpoint")
    with publish_directory(root) as output:
        copyfile(checkpoint, output / DETECTOR)
        if _file_sha256(output / DETECTOR) != protocol["shortlist"][0]["checkpoint_sha256"]:
            raise ValueError("selected checkpoint hash mismatch")
        export_tokenizer(output, tokenizer)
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
        if for_selection:
            fit = {
                "train_sha256": protocol["split_hashes"]["train"],
                "config": protocol["config"],
                "initialization": protocol["initialization"],
                "run_manifest_sha256": protocol["run_manifest_sha256"],
                **protocol["shortlist"][0],
            }
            if "training_completion" in protocol:
                fit["training_completion"] = protocol["training_completion"]
            bundle = seal_fit_bundle(output, "encoder", fit)
        else:
            files = _scoring_hashes(output)
            model_hash = _model_hash("encoder", files)
            shortlist = [{**protocol["shortlist"][0], "model_hash": model_hash}]
            bundle = _seal_model(output, "encoder", files, model_hash, protocol | {"shortlist": shortlist})
    return ModelBundle(Path(root).resolve(), bundle.backend, bundle.manifest)


def _scoring_hashes(output: Path) -> dict:
    return {name: _file_sha256(output / name) for name in sorted(_members(output))}


def _seal_model(output: Path, backend: str, files: dict, model_hash: str, protocol: dict) -> ModelBundle:
    write_json_atomic(output / PROTOCOL, protocol)
    write_json_atomic(output / MANIFEST, {
        "schema_version": 1, "backend": backend, "stage": "model",
        "files": files | {PROTOCOL: _file_sha256(output / PROTOCOL)},
        "model_hash": model_hash,
    })
    return load_bundle(output)


def seal_fit_bundle(output: Path, backend: str, fit: dict) -> ModelBundle:
    """Seal staged fit assets for validation scoring before experiment selection."""
    files = _scoring_hashes(output)
    model_hash = _model_hash(backend, files)
    return _seal_model(output, backend, files, model_hash, {
        "schema_version": 1, "eligibility": _FIT_ONLY, "model_hash": model_hash, "fit": fit,
    })


def register_model_bundle(root: Path, candidate: ModelBundle, protocol: dict) -> ModelBundle:
    """Copy an immutable candidate into the frozen validation-selected shortlist."""
    candidate = load_bundle(candidate.root)
    fit = read_json(candidate.root / PROTOCOL)
    if fit.get("eligibility") != _FIT_ONLY:
        raise ValueError("shortlist registration requires a scoring-only candidate")
    _require_registration(protocol)
    if fit["fit"]["train_sha256"] != protocol["split_hashes"]["train"]:
        raise ValueError("candidate training rows differ from the registered training split")
    if (
        _json_sha256(fit["fit"]["config"]) != _json_sha256(protocol["config"])
        or fit["fit"] != protocol.get("fit")
    ):
        raise ValueError("candidate fit provenance differs from the registration")
    require_output_outside_bundle(root, candidate)
    files = {name: digest for name, digest in candidate.manifest["files"].items() if name != PROTOCOL}
    with publish_directory(root) as output:
        _copy_members(candidate.root, output, files)
        bundle = _seal_model(output, candidate.backend, files, candidate.manifest["model_hash"], protocol)
    return ModelBundle(Path(root).resolve(), bundle.backend, bundle.manifest)


def _copy_members(source: Path, destination: Path, files: dict) -> None:
    for name in files:
        member = destination / name
        member.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source / name, member)


def require_calibration_protocol(bundle: ModelBundle) -> dict:
    protocol = read_json(bundle.root / PROTOCOL)
    if protocol.get("eligibility") == _FIT_ONLY:
        raise ValueError("calibration requires a registered, validation-selected model bundle")
    return protocol


def _calibration_completion(parent_manifest: dict, split_digest: str) -> dict:
    return {
        "status": "complete",
        "parents": {
            "model_manifest_sha256": _json_sha256(parent_manifest),
            "calibration_split_sha256": split_digest,
        },
    }


def attach_threshold(root: Path, parent: ModelBundle, rule: ThresholdArtifact) -> ModelBundle:
    """Copy the verified scoring assets and freeze a threshold in a child directory."""
    parent = load_bundle(parent.root)
    if parent.manifest["stage"] != "model":
        raise ValueError("calibration requires a model-stage bundle")
    require_calibration_protocol(parent)
    require_output_outside_bundle(root, parent)
    files = parent.manifest["files"].copy()
    model_hash = parent.manifest["model_hash"]
    with publish_directory(root) as output:
        _copy_members(parent.root, output, files)
        write_json_atomic(output / THRESHOLD, asdict(rule))
        files[THRESHOLD] = _file_sha256(output / THRESHOLD)
        write_json_atomic(output / MANIFEST, parent.manifest | {
            "stage": "calibrated", "files": files, "parent_model_hash": model_hash,
            "calibration_completion": _calibration_completion(parent.manifest, rule.calibration_hash),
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
    return _score_verified(load_bundle(bundle.root), records)


def _score_verified(bundle: ModelBundle, records: tuple[Record, ...]) -> tuple[ScoredRecord, ...]:
    _require_scoring_records(records)
    if not records:
        return ()
    config = read_json(bundle.root / SCORING)
    if bundle.backend == "encoder":
        values = _score_encoder(bundle, records, config)
    else:
        from src.baselines import _score_baseline

        values = _score_baseline(bundle, records, config)
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise FloatingPointError("model produced an invalid probability score")
    return tuple(ScoredRecord(row.id, value) for row, value in zip(records, values, strict=True))


def _require_scoring_records(records: tuple[Record, ...]) -> None:
    ids = set()
    for row in records:
        if not isinstance(row.id, str) or not row.id.strip() or row.id in ids:
            raise ValueError("scoring requires unique nonblank record IDs")
        if not isinstance(row.text, str) or not row.text.strip():
            raise ValueError(f"scoring requires nonblank text for {row.id}")
        ids.add(row.id)


def token_batches(records, tokenizer, max_len, batch_size):
    import torch

    from src.dataset import InferenceDataset, make_loader

    _require_exportable_tokenizer(tokenizer)
    dataset = InferenceDataset(records, tokenizer, max_len)
    return make_loader(dataset, tokenizer, batch_size=batch_size, generator=torch.Generator())


def _score_encoder(bundle: ModelBundle, records: tuple[Record, ...], config: dict) -> list[float]:
    import torch

    from src.artifacts import load_detector

    tokenizer = _local_tokenizer(bundle.root / TOKENIZER)
    detector = load_detector(bundle.root / DETECTOR).float()
    batches = token_batches(records, tokenizer, config["max_len"], config["batch_size"])
    scores = []
    with torch.inference_mode():
        for batch in batches:
            logits, _ = detector(batch["input_ids"], batch["attention_mask"])
            scores.extend(torch.softmax(logits, dim=-1)[:, _LABELS["machine"]].tolist())
    return scores
