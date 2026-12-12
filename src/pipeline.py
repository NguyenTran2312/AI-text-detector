"""Run each experiment stage using its own prepared roles and frozen inputs."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from configs.config import validate_config
from src.artifacts import (
    _directory_lock, _file_sha256, _json_sha256, _read_training_checkpoint, _training_lock,
    _verify_training_best,
    create_run, publish_directory, read_json, read_run_manifest, write_json_atomic,
)
from src.contracts import (
    DANN_UNAVAILABLE, ModelBundle, PipelineConfig, PreparedData, Record, SPLIT_ROLES, TrainingResult,
)
from src.data import TRAIN_ROLES, get_split, prepare_data, training_rows
from src.inference import (
    DETECTOR, PROTOCOL, THRESHOLD, _score_verified, attach_threshold, export_encoder_bundle, get_threshold,
    load_bundle, require_calibration_protocol, require_output_outside_bundle,
)

_PREPARED_MANIFEST = "manifest.json"
_ROLES = (*SPLIT_ROLES, "predict")


def run_prepare(cfg: PipelineConfig, output: Path) -> Path:
    """Publish the canonical manifest and separate JSONL shards for the prepared roles."""
    data = prepare_data(cfg.paths, cfg)
    with publish_directory(output) as path:
        files = {}
        for role in data.split_ids:
            shard = path / f"{role}.jsonl"
            with shard.open("w", encoding="utf-8", newline="\n") as stream:
                for row in get_split(data, role):
                    stream.write(json.dumps(asdict(row), ensure_ascii=False, allow_nan=False) + "\n")
            files[role] = _file_sha256(shard)
        write_json_atomic(path / _PREPARED_MANIFEST, {
            "schema_version": 1, "files": files, "data": data.manifest,
        })
    return Path(output).resolve()


def load_prepared(root: Path, roles: tuple[str, ...]) -> PreparedData:
    """Read the global identity and only the shards in the requested role set."""
    root = Path(root).resolve()
    if len(roles) != len(set(roles)) or set(roles) - set(_ROLES):
        raise ValueError("prepared role request must contain distinct known roles")
    stored = read_json(root / _PREPARED_MANIFEST)
    manifest, files = stored.get("data"), stored.get("files")
    if (
        stored.get("schema_version") != 1 or not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1 or not isinstance(files, dict)
        or not isinstance(manifest.get("split_hashes"), dict)
        or files.keys() != manifest["split_hashes"].keys() or files.keys() - set(_ROLES)
    ):
        raise ValueError("invalid prepared data manifest")
    records, split_ids = [], {}
    for role in roles:
        if role not in files:
            continue
        shard = root / f"{role}.jsonl"
        if shard.is_symlink() or _file_sha256(shard) != files[role]:
            raise ValueError(f"prepared shard hash mismatch: {role}")
        with shard.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if _json_sha256(rows) != manifest["split_hashes"][role]:
            raise ValueError(f"prepared split hash mismatch: {role}")
        records.extend(Record(**row) for row in rows)
        split_ids[role] = tuple(row["id"] for row in rows)
    return PreparedData(tuple(records), split_ids, manifest)


def run_train(
    cfg: PipelineConfig, data: PreparedData, run_dir: Path | None, resume_from: Path | None = None,
    *, tokenizer, backbone_config: dict, initial_weights: Path | None = None,
    allow_random_init: bool = False,
) -> TrainingResult:
    """Fit an encoder with explicit local inputs and an owned epoch-boundary checkpoint."""
    validate_config(cfg)
    if cfg.use_dann:
        raise ValueError(DANN_UNAVAILABLE)
    if cfg.baseline_kind is not None:
        raise ValueError("run_train fits the encoder head; use the experiment runner for baseline_kind")
    training_rows(data, configs=(cfg,))

    import torch

    from src.dataset import tokenizer_sha256
    from src.model import build_detector
    from src.train import fit

    if resume_from is not None:
        if initial_weights is not None or allow_random_init:
            raise ValueError("resume uses the original initialization recorded in the owning run")
        resume_from = Path(resume_from).resolve()
        if run_dir is None:
            run_dir = resume_from.parent
        run_dir = Path(run_dir).resolve()
        if resume_from != run_dir / "last.pt":
            raise ValueError("resume_from must refer to last.pt in its owning run")
        _managed_run_manifest(run_dir, data)
    else:
        if initial_weights is None and allow_random_init is not True:
            raise ValueError("supply initial_weights or explicitly opt in with allow_random_init=True")
        if initial_weights is not None and allow_random_init:
            raise ValueError("choose either initial_weights or allow_random_init")

    # Torch initializes the head and LoRA matrices before fit can seed its loop.
    torch.manual_seed(cfg.seed)
    initial_hash = None
    if initial_weights is None:
        model = build_detector(cfg, backbone_config, initial_weights=None)
    else:
        # Hash and deserialize the same private copy of the caller-supplied weights.
        with TemporaryDirectory(prefix="detector-initial-weights-") as staging:
            snapshot = Path(staging) / "encoder.pt"
            copyfile(initial_weights, snapshot)
            initial_hash = _file_sha256(snapshot)
            model = build_detector(cfg, backbone_config, snapshot)
    if resume_from is None:
        run_dir = create_run(cfg, data.manifest, run_dir=run_dir, initialization={
            "kind": "random" if initial_weights is None else "local-pretrained",
            "weights_sha256": initial_hash,
            "backbone_config_sha256": _json_sha256(backbone_config),
            "tokenizer_sha256": tokenizer_sha256(tokenizer),
            "seed": cfg.seed,
        })
    assert run_dir is not None
    return fit(
        model, data, cfg, run_dir, resume_from, tokenizer=tokenizer, require_run_manifest=True,
    )


def _managed_run_manifest(run_dir: Path, data: PreparedData) -> dict:
    manifest = read_run_manifest(run_dir)
    if (
        manifest["data"] != {"manifest_sha256": _json_sha256(data.manifest)}
        or "initialization" not in manifest
    ):
        raise ValueError("owning run data or initialization identity mismatch")
    return manifest


def freeze_model_bundle(
    cfg: PipelineConfig, data: PreparedData, result: TrainingResult, *,
    tokenizer, for_selection: bool = False,
) -> ModelBundle:
    """Freeze the selected checkpoint, run config, shortlist, and calibration protocol."""
    with _training_lock(result.run_dir):
        return _freeze_model_bundle(cfg, data, result, tokenizer=tokenizer, for_selection=for_selection)


def _freeze_model_bundle(cfg, data, result, *, tokenizer, for_selection):
    from src.dataset import tokenizer_sha256

    if cfg.calibration_fpr_budget is None:
        raise ValueError("a calibration FPR budget is required to freeze the experiment protocol")
    run_dir = result.run_dir
    provenance = _managed_run_manifest(run_dir, data)
    owner_hash = _json_sha256(provenance)
    if tokenizer_sha256(tokenizer) != provenance["initialization"].get("tokenizer_sha256"):
        raise ValueError("bundle tokenizer differs from the training tokenizer")
    if result.last_checkpoint != run_dir / "last.pt":
        raise ValueError("selected checkpoint must belong to the training run")
    best_path, checkpoint_hash, epoch, metric = _selected_training_checkpoint(run_dir, provenance)
    if epoch != result.best_epoch or metric != result.best_metric:
        raise ValueError("selected epoch or metric differs from the last training checkpoint")
    if result.best_checkpoint != best_path:
        raise ValueError("selected checkpoint differs from the last training checkpoint")
    completion = _training_completion(provenance, _file_sha256(result.last_checkpoint), checkpoint_hash)
    config = provenance["config"]
    if cfg.calibration_fpr_budget != config["calibration_fpr_budget"]:
        raise ValueError("calibration FPR budget differs from the training run")
    protocol = {
        "schema_version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": [config["seed"]],
        "config": config,
        "code": provenance["code"],
        "run_identity_sha256": provenance["identity_sha256"],
        "run_manifest_sha256": owner_hash,
        "initialization": provenance["initialization"],
        "training_completion": completion,
        "shortlist": [{
            "run_id": provenance["run_id"],
            "checkpoint_sha256": checkpoint_hash,
            "selected_epoch": result.best_epoch,
            "selection_metric": config["selection_metric"],
            "validation_value": result.best_metric,
        }],
        **calibration_protocol(data, cfg.calibration_fpr_budget),
    }
    return export_encoder_bundle(
        run_dir / "model", result.best_checkpoint, tokenizer=tokenizer,
        max_len=config["max_len"], protocol=protocol, for_selection=for_selection,
    )


def _selected_training_checkpoint(run_dir: Path, owner: dict) -> tuple[Path, str, int, float]:
    last_path = run_dir / "last.pt"
    if last_path.is_symlink() or not last_path.is_file():
        raise ValueError("last checkpoint must be a file in the owning run")
    last = _read_training_checkpoint(last_path, mmap=True)
    identity = last["identity"]
    if "loss_weighting_sha256" in identity:
        ledger = run_dir / "loss_weighting.json"
        if ledger.is_symlink() or _json_sha256(read_json(ledger)) != identity["loss_weighting_sha256"]:
            raise ValueError("training loss-weight ledger hash mismatch")
    if identity.get("run_manifest_sha256") != _json_sha256(owner):
        raise ValueError("checkpoint owning run identity mismatch")
    tokenizer_digest = owner.get("initialization", {}).get("tokenizer_sha256")
    if tokenizer_digest is None or identity.get("tokenizer_sha256") != tokenizer_digest:
        raise ValueError("checkpoint tokenizer does not match the owning run initialization")
    best, epoch, metric = last["best_checkpoint"], last["best_epoch"], last["best_metric"]
    return _verify_training_best(run_dir, best, epoch), best["sha256"], epoch, metric


def _training_completion(provenance: dict, last_digest: str, best_digest: str) -> dict:
    return {
        "status": "complete",
        "parents": {
            "run_manifest_sha256": _json_sha256(provenance),
            "data_manifest_sha256": provenance["data"]["manifest_sha256"],
        },
        "artifacts": {
            "last_checkpoint_sha256": last_digest,
            "selected_checkpoint_sha256": best_digest,
        },
    }


def verify_training_completion(run_dir: Path) -> dict:
    """Verify the managed run's provenance, both checkpoints, and exported model-stage bundle."""
    run_dir = Path(run_dir).resolve()
    provenance = read_run_manifest(run_dir)
    bundle = load_bundle(run_dir / "model")
    if bundle.backend != "encoder" or bundle.manifest["stage"] != "model":
        raise ValueError("training completion requires the original encoder model-stage bundle")
    protocol = read_json(bundle.root / PROTOCOL)
    if (
        "data_manifest_sha256" in protocol
        and protocol["data_manifest_sha256"] != provenance["data"].get("manifest_sha256")
    ):
        raise ValueError("frozen protocol data manifest identity mismatch with the owning run")
    selection = protocol.get("fit", protocol)
    completion = selection.get("training_completion")
    if not isinstance(completion, dict) or not isinstance(completion.get("artifacts"), dict):
        raise ValueError("missing training completion evidence")
    last_path = run_dir / "last.pt"
    if last_path.is_symlink() or not last_path.is_file():
        raise ValueError("last checkpoint must be a file in the owning run")
    last_digest = _file_sha256(last_path)
    if last_digest != completion["artifacts"].get("last_checkpoint_sha256"):
        raise ValueError("last checkpoint hash mismatch")
    owner_digest = _json_sha256(provenance)
    _, best_digest, epoch, metric = _selected_training_checkpoint(run_dir, provenance)
    selected = selection if "fit" in protocol else protocol["shortlist"][0]
    if (
        selection.get("run_manifest_sha256") != owner_digest
        or best_digest != bundle.manifest["files"][DETECTOR]
        or (selected.get("selected_epoch"), selected.get("validation_value")) != (epoch, metric)
        or completion != _training_completion(provenance, last_digest, best_digest)
    ):
        raise ValueError("training completion does not match run provenance or checkpoints")
    return completion


def calibration_protocol(data: PreparedData, budget: float) -> dict:
    """Bind a selection protocol to the canonical prepared data and calibrated rule."""
    from src.evaluate import THRESHOLD_ALGORITHM_VERSION

    return {
        "data_manifest_sha256": _json_sha256(data.manifest),
        "split_sha256": data.manifest["split_sha256"],
        "split_hashes": data.manifest["split_hashes"],
        "calibration": {
            "algorithm": "maximize_tpr_at_empirical_fpr_budget",
            "algorithm_version": THRESHOLD_ALGORITHM_VERSION,
            "fpr_budget": budget,
        },
    }


def _frozen_data(bundle: ModelBundle, prepared: Path, role: str) -> tuple[PreparedData, dict]:
    protocol = require_calibration_protocol(bundle)
    if role not in protocol["split_hashes"]:
        raise ValueError(f"frozen experiment protocol has no {role} split")
    data = load_prepared(prepared, (role,))
    manifest = data.manifest
    if (
        _json_sha256(manifest) != protocol["data_manifest_sha256"]
        or manifest["split_sha256"] != protocol["split_sha256"]
        or manifest["split_hashes"] != protocol["split_hashes"]
    ):
        raise ValueError("prepared data does not match the frozen experiment protocol")
    return data, protocol


def run_calibrate(model_root: Path, prepared: Path, output: Path) -> ModelBundle:
    """Select a decision rule on the registered calibration role."""
    from src.evaluate import choose_threshold

    model = load_bundle(model_root)
    if model.manifest["stage"] != "model":
        raise ValueError("calibration requires a model-stage bundle")
    require_output_outside_bundle(output, model)
    data, protocol = _frozen_data(model, prepared, "calibration")
    records = get_split(data, "calibration")
    rule = choose_threshold(
        _score_verified(model, records), {row.id: row.label for row in records},
        protocol["calibration"]["fpr_budget"], model.manifest["model_hash"],
        protocol["split_hashes"]["calibration"],
    )
    return attach_threshold(output, model, rule)


def run_evaluate(bundle_root: Path, prepared: Path, output: Path) -> Path:
    """Apply the frozen rule to the registered final split and append an audit event."""
    from src.error_analysis import _evaluation_artifact_hashes
    from src.evaluate import evaluate_scores

    bundle = load_bundle(bundle_root)
    rule = get_threshold(bundle)
    require_output_outside_bundle(output, bundle)
    data, protocol = _frozen_data(bundle, prepared, "final_test")
    records = get_split(data, "final_test")
    scores = _score_verified(bundle, records)
    report = evaluate_scores(scores, records, rule)
    final_hash = protocol["split_hashes"]["final_test"]
    cohort_hash = _json_sha256(sorted((row.id, row.text, row.label) for row in records))
    event_id = str(uuid4())
    output = Path(output).resolve()
    with _directory_lock(output, ".evaluation.lock"):
        prior = []
        for previous in sorted(output.glob("*/evaluation.json")):
            event = read_json(previous)["event"]
            previous_cohort = event.get("final_cohort_sha256")
            if previous_cohort is None:
                # Legacy score files have no text for reconstructing a cohort digest.
                same_cohort = event["final_test_sha256"] == final_hash
            else:
                same_cohort = previous_cohort == cohort_hash
            if same_cohort:
                prior.append(event["id"])
        payload = asdict(report) | {
            "schema_version": 1,
            "event": {
                "id": event_id,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "kind": "frozen_final_test",
                "prior_event_ids": prior,
                "final_test_sha256": final_hash,
                "final_cohort_sha256": cohort_hash,
                "provenance": data.manifest.get("provenance"),
                "report_status": "exploratory",
                "report_reasons": ["independent_holdout_unverified"],
                "protocol_sha256": bundle.manifest["files"][PROTOCOL],
                "threshold_sha256": bundle.manifest["files"][THRESHOLD],
                "model_hash": bundle.manifest["model_hash"],
            },
            "threshold": asdict(rule),
            "scores": _output_rows(scores, records, rule, include_labels=True),
        }
        parents = {
            "calibrated_manifest_sha256": _json_sha256(bundle.manifest),
            "data_manifest_sha256": protocol["data_manifest_sha256"],
            "final_test_sha256": final_hash,
        }
        payload["evaluation_completion"] = {
            "status": "complete",
            "parents": parents,
            "artifacts": _evaluation_artifact_hashes(payload, parents),
        }
        with publish_directory(output / event_id) as path:
            write_json_atomic(path / "evaluation.json", payload)
    return output / event_id / "evaluation.json"


def run_predict(
    bundle_root: Path, output: Path, *, input_path: Path | None = None, prepared: Path | None = None,
) -> Path:
    """Score an ordered label-free batch and apply the same frozen rule as evaluation."""
    if (input_path is None) == (prepared is None):
        raise ValueError("choose exactly one prediction input or prepared directory")
    bundle = load_bundle(bundle_root)
    rule = get_threshold(bundle)
    require_output_outside_bundle(output, bundle)
    if input_path is None:
        data = load_prepared(prepared, ("predict",))
    else:
        data = prepare_data({"predict": input_path}, PipelineConfig())
    if any(row["input_role"] == "predict" for row in data.manifest["quarantine"]):
        raise ValueError("prediction input contains rejected rows; check IDs, text, and absence of labels")
    records = get_split(data, "predict")
    if not records:
        raise ValueError("prediction input has no records")
    scores = _score_verified(bundle, records)
    with publish_directory(output) as path:
        write_json_atomic(path / "predictions.json", {
            "schema_version": 1,
            "model_hash": bundle.manifest["model_hash"],
            "threshold": asdict(rule),
            "input_sha256": data.manifest["split_hashes"]["predict"],
            "scores": _output_rows(scores, records, rule, include_labels=False),
        })
    return Path(output).resolve() / "predictions.json"


def _output_rows(scores, records, rule, *, include_labels: bool) -> list[dict]:
    from src.evaluate import apply_threshold

    predictions = apply_threshold(scores, rule)
    by_id = {row.id: row for row in records}
    rows = []
    for score in scores:
        row = asdict(score) | {"prediction": predictions[score.id]}
        if include_labels:
            record = by_id[score.id]
            row.update(label=record.label, group_id=record.group_id,
                       source=record.source, generator=record.generator)
        rows.append(row)
    return rows
