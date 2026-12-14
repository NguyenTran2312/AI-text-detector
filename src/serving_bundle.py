"""Select from validation and seal a portable, explicitly GPU-scored deployment package."""
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import math
from pathlib import Path
import platform
from shutil import copytree, copyfile
import statistics

from src.artifacts import _code_identity, _file_sha256, _json_sha256, publish_directory, read_json, write_json_atomic
from src.contracts import ThresholdArtifact
from src.inference import (
    DETECTOR, MANIFEST, PROTOCOL, SCORING, _members, _validate_threshold, load_bundle,
    require_calibration_protocol, require_output_outside_bundle,
)
from src.pipeline import verify_training_completion

SERVING_MANIFEST = "serving.json"
SELECTION = "selection.json"
FROZEN_THRESHOLD = "threshold.json"
POLICIES = {"A": "natural", "B": "domain_label_independent", "C": "domain_label_balanced"}
SELECTION_RULE = "max_arm_mean_validation_macro_f1_at_0.5_then_max_seed_metric_v1"
_CODE_FILES = ("artifacts.py", "contracts.py", "dataset.py", "inference.py", "model.py", "serving.py", "serving_bundle.py")


@dataclass(frozen=True)
class ValidationCandidate:
    arm: str
    seed: int
    metric: float
    bundle: Path
    threshold: Path
    evidence: dict

    @property
    def id(self):
        return f"{self.arm}-seed{self.seed}"


@dataclass(frozen=True)
class ValidationSelection:
    selected: ValidationCandidate
    candidates: tuple[ValidationCandidate, ...]
    arm_means: dict

    def evidence(self):
        return {
            "schema_version": 1, "rule": SELECTION_RULE,
            "metric": "validation_macro_f1_at_0.5", "arm_means": self.arm_means,
            "selected_id": self.selected.id,
            "tie_break": "arm ascending, then seed ascending, then model hash ascending",
            "uses_test_metrics": False, "uses_calibration_metrics_for_selection": False,
            "candidates": [{"id": c.id, "arm": c.arm, "seed": c.seed, "metric": c.metric,
                            **c.evidence} for c in self.candidates],
        }


@dataclass(frozen=True)
class GpuPackage:
    root: Path
    manifest: dict
    threshold: ThresholdArtifact

    @property
    def model_root(self):
        return self.root / "model"


def runtime_dependencies():
    return {"python": platform.python_version(),
            **{name: version(name) for name in ("torch", "transformers", "tokenizers", "peft")}}


def serving_code_hashes():
    root = Path(__file__).resolve().parent
    return {name: _file_sha256(root / name) for name in _CODE_FILES}


def runtime_policy(max_len):
    return {"version": 1, "device": "cuda:0", "precision": "fp32", "autocast": False,
            "matmul_precision": "highest", "batch_size": 32, "max_len": max_len,
            "padding": "longest in batch", "padding_side": "right", "truncation": True,
            "add_special_tokens": True, "pooling": "first token", "score": "softmax class 1",
            "label_map": {"human": 0, "machine": 1}, "decision": "score >= frozen threshold"}


def rank_validation_candidates(candidates):
    candidates = tuple(sorted(candidates, key=lambda c: (c.arm, c.seed, c.evidence["model_hash"])))
    if not candidates or len({(c.arm, c.seed) for c in candidates}) != len(candidates):
        raise ValueError("candidate matrix is empty or has duplicate arm/seed entries")
    by_arm = {}
    for c in candidates:
        if c.arm not in POLICIES or type(c.seed) is not int or type(c.metric) not in (float, int) or not math.isfinite(c.metric) or not 0 <= c.metric <= 1:
            raise ValueError("invalid validation candidate")
        by_arm.setdefault(c.arm, []).append(c)
    if len({tuple(sorted(c.seed for c in entries)) for entries in by_arm.values()}) != 1:
        raise ValueError("candidate arms must have the same seeds")
    means = {arm: statistics.mean(c.metric for c in entries) for arm, entries in sorted(by_arm.items())}
    arm = min(means, key=lambda name: (-means[name], name))
    selected = min(by_arm[arm], key=lambda c: (-c.metric, c.seed, c.evidence["model_hash"]))
    return ValidationSelection(selected, candidates, means)


def _inside(root, relative):
    if not isinstance(relative, str) or not relative.strip() or Path(relative).is_absolute():
        raise ValueError("candidate session must be a relative path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("candidate session escapes artifact root")
    return path


def _validation_macro_f1(payload):
    scores = payload["scores"]
    if not scores or len({row["id"] for row in scores}) != len(scores):
        raise ValueError("invalid validation score IDs")
    counts = [0, 0, 0, 0]
    for row in scores:
        label, score = row["label"], row["score"]
        if type(label) is not int or label not in (0, 1) or type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid validation labels/scores")
        counts[2 * label + int(score >= .5)] += 1
    tn, fp, fn, tp = counts
    if not (tn + fp and fn + tp):
        raise ValueError("validation requires both classes")
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2


def select_validation_artifact(spec_path: Path, artifact_root: Path):
    """Read only validation reports plus model lineage; thresholds do not enter ranking."""
    spec = read_json(Path(spec_path))
    root = Path(artifact_root).resolve()
    if (set(spec) != {"schema_version", "selection_rule", "expected_arms", "expected_seeds", "candidates"}
            or type(spec.get("schema_version")) is not int or spec["schema_version"] != 1
            or spec.get("selection_rule") != SELECTION_RULE or not isinstance(spec.get("candidates"), list)):
        raise ValueError("unsupported serving selection specification")
    arms, seeds = spec["expected_arms"], spec["expected_seeds"]
    if (not isinstance(arms, list) or not arms or any(not isinstance(arm, str) or arm not in POLICIES for arm in arms)
            or len(set(arms)) != len(arms) or not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("invalid expected candidate matrix")
    candidates, common = [], set()
    for item in spec["candidates"]:
        if not isinstance(item, dict) or set(item) != {"arm", "seed", "session"}:
            raise ValueError("invalid candidate declaration")
        arm, seed = item["arm"], item["seed"]
        if arm not in arms or type(seed) is not int or seed not in seeds:
            raise ValueError("candidate outside declared matrix")
        session = _inside(root, item["session"])
        model_root = session / "training" / f"arm-{arm}-seed{seed}" / "model"
        bundle = load_bundle(model_root)
        if bundle.backend != "encoder" or bundle.manifest["stage"] != "model":
            raise ValueError("serving selection requires an encoder model-stage bundle")
        protocol = require_calibration_protocol(bundle)
        cfg = protocol["config"]
        if cfg["seed"] != seed or cfg["loss_weighting"] != POLICIES[arm]:
            raise ValueError("candidate seed/policy differs from model provenance")
        path = session / f"{arm}.validation.json"
        payload, frozen = read_json(path), read_json(session / "selection_frozen.json")
        report_hash = _file_sha256(path)
        if frozen["validation_outputs"].get(path.name) != report_hash:
            raise ValueError("validation evidence differs from frozen selection")
        if (payload["model_hash"] != bundle.manifest["model_hash"]
                or payload["threshold05"]["value"] != .5
                or payload["threshold05"]["mode"] != "threshold"
                or payload["threshold05"].get("model_hash") != bundle.manifest["model_hash"]
                or payload["threshold05"].get("calibration_hash") != protocol["split_hashes"]["validation"]
                or payload["evidence"]["split_sha256"] != protocol["split_hashes"]["validation"]
                or payload["evidence"]["data_manifest_sha256"] != protocol["data_manifest_sha256"]):
            raise ValueError("validation role/model/data binding mismatch")
        metric = _validation_macro_f1(payload)
        selected = protocol["shortlist"][0]
        if (not math.isclose(metric, payload["fixed05_report"]["metrics"]["macro_f1"], abs_tol=1e-12, rel_tol=0)
                or not math.isclose(metric, selected["validation_value"], abs_tol=1e-12, rel_tol=0)
                or selected["selection_metric"] != "macro_f1"
                or selected["selected_epoch"] != payload["best_epoch"]):
            raise ValueError("validation metric/selected checkpoint does not replay")
        controlled = {key: value for key, value in cfg.items()
                      if key not in {"seed", "run_id", "output_root", "loss_weighting"}}
        common.add(_json_sha256({"config": controlled, "data": protocol["data_manifest_sha256"],
                                "splits": protocol["split_hashes"]}))
        evidence = {"model_hash": bundle.manifest["model_hash"], "checkpoint_sha256": bundle.manifest["files"][DETECTOR],
                    "best_epoch": payload["best_epoch"], "validation_report_sha256": report_hash,
                    "validation_freeze_sha256": _file_sha256(session / "selection_frozen.json"),
                    "model_manifest_sha256": _file_sha256(model_root / MANIFEST),
                    "validation_split_sha256": protocol["split_hashes"]["validation"],
                    "data_manifest_sha256": protocol["data_manifest_sha256"],
                    "config_sha256": _json_sha256(cfg), "training_code": protocol.get("code"),
                    "source_session": str(session), "source_validation_report": str(path)}
        candidates.append(ValidationCandidate(arm, seed, metric, model_root, session / f"{arm}.threshold.json", evidence))
    if len(common) != 1 or {(c.arm, c.seed) for c in candidates} != {(arm, seed) for arm in arms for seed in seeds}:
        raise ValueError("incomplete or confounded validation candidate matrix")
    return rank_validation_candidates(candidates)


def export_gpu_package(output: Path, selection: ValidationSelection):
    ranked = rank_validation_candidates(selection.candidates)
    if ranked.selected != selection.selected or ranked.arm_means != selection.arm_means:
        raise ValueError("serving selection does not follow the validation rule")
    for candidate in selection.candidates:
        if (_file_sha256(Path(candidate.evidence["source_validation_report"])) != candidate.evidence["validation_report_sha256"]
                or _file_sha256(Path(candidate.evidence["source_session"]) / "selection_frozen.json") != candidate.evidence["validation_freeze_sha256"]):
            raise ValueError("validation evidence changed after selection")
    chosen = selection.selected
    source = load_bundle(chosen.bundle)
    require_output_outside_bundle(Path(output), source)
    if _file_sha256(chosen.bundle / MANIFEST) != chosen.evidence["model_manifest_sha256"]:
        raise ValueError("selected model changed after validation selection")
    completion = verify_training_completion(chosen.bundle.parent)
    if completion["artifacts"]["selected_checkpoint_sha256"] != chosen.evidence["checkpoint_sha256"]:
        raise ValueError("selected checkpoint completion mismatch")
    protocol = read_json(chosen.bundle / PROTOCOL)
    threshold_payload = read_json(chosen.threshold)
    _validate_threshold(threshold_payload, protocol, source.manifest["model_hash"])
    threshold_hash = _file_sha256(chosen.threshold)
    frozen = read_json(chosen.threshold.parent / "thresholds_frozen.json")
    if frozen["rules"][chosen.arm]["threshold_sha256"] != threshold_hash:
        raise ValueError("threshold changed since calibration freeze")
    options = read_json(chosen.bundle / SCORING)
    if options["dependencies"] != runtime_dependencies():
        raise RuntimeError("source scoring dependencies differ; re-verification is required before packaging")
    with publish_directory(Path(output)) as stage:
        copytree(chosen.bundle, stage / "model")
        copyfile(chosen.threshold, stage / FROZEN_THRESHOLD)
        write_json_atomic(stage / SELECTION, selection.evidence())
        files = {name: _file_sha256(stage / name) for name in sorted(_members(stage))}
        manifest = {"schema_version": 1, "kind": "local_gpu_inference", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "selected_id": chosen.id, "model_hash": source.manifest["model_hash"],
                    "threshold_sha256": threshold_hash, "runtime": runtime_policy(options["max_len"]),
                    "dependencies": runtime_dependencies(), "code_hashes": serving_code_hashes(),
                    "builder_code": _code_identity(), "source_completion": completion, "files": files}
        manifest["artifact_id"] = _json_sha256(manifest)
        write_json_atomic(stage / SERVING_MANIFEST, manifest)
        load_gpu_package(stage)
    return load_gpu_package(Path(output))


def load_gpu_package(path: Path):
    path = Path(path)
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError("serving package root cannot be a link")
    path = path.resolve()
    manifest = read_json(path / SERVING_MANIFEST)
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "local_gpu_inference":
        raise ValueError("unsupported GPU serving manifest")
    identity = {key: value for key, value in manifest.items() if key != "artifact_id"}
    if manifest.get("artifact_id") != _json_sha256(identity):
        raise ValueError("serving manifest identity mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict) or files.keys() != _members(path) - {SERVING_MANIFEST}:
        raise ValueError("serving package member mismatch")
    for name, digest in files.items():
        if _file_sha256(path / name) != digest:
            raise ValueError(f"serving package hash mismatch: {name}")
    bundle = load_bundle(path / "model")
    if bundle.backend != "encoder" or bundle.manifest["stage"] != "model" or bundle.manifest["model_hash"] != manifest["model_hash"]:
        raise ValueError("serving model identity mismatch")
    protocol = read_json(bundle.root / PROTOCOL)
    if manifest.get("source_completion") != protocol.get("training_completion"):
        raise ValueError("serving completion differs from model lineage")
    options = read_json(bundle.root / SCORING)
    if manifest.get("runtime") != runtime_policy(options["max_len"]):
        raise ValueError("unsupported serving runtime policy")
    threshold = read_json(path / FROZEN_THRESHOLD)
    _validate_threshold(threshold, protocol, bundle.manifest["model_hash"])
    if files.get(FROZEN_THRESHOLD) != manifest["threshold_sha256"]:
        raise ValueError("serving threshold identity mismatch")
    selection = read_json(path / SELECTION)
    selected = [row for row in selection.get("candidates", []) if row.get("id") == manifest["selected_id"]]
    if (selection.get("rule") != SELECTION_RULE or selection.get("selected_id") != manifest["selected_id"]
            or len(selected) != 1 or selected[0]["model_hash"] != manifest["model_hash"]):
        raise ValueError("serving selection identity mismatch")
    ranked = rank_validation_candidates(ValidationCandidate(
        row["arm"], row["seed"], row["metric"], Path(), Path(), {"model_hash": row["model_hash"]},
    ) for row in selection["candidates"])
    if (ranked.selected.id != manifest["selected_id"] or ranked.arm_means != selection["arm_means"]
            or selected[0]["checkpoint_sha256"] != bundle.manifest["files"][DETECTOR]
            or selected[0]["data_manifest_sha256"] != protocol["data_manifest_sha256"]
            or selected[0]["validation_split_sha256"] != protocol["split_hashes"]["validation"]
            or selected[0]["config_sha256"] != _json_sha256(protocol["config"])):
        raise ValueError("serving validation selection does not match model lineage")
    return GpuPackage(path, manifest, ThresholdArtifact(**threshold))
