"""Register matched experiments and shortlist one validation-selected variant per method."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from math import fsum
from pathlib import Path
import sys

from configs.config import config_snapshot, load_config
from src.artifacts import _code_identity, _json_sha256, publish_directory, read_json, write_json_atomic
from src.baselines import fit_baseline, local_encoder_inputs, tfidf_fit_parameters
from src.contracts import DANN_UNAVAILABLE, ModelBundle, PipelineConfig, PreparedData, ThresholdArtifact
from src.data import get_split
from src.inference import PROTOCOL, register_model_bundle, score_records
from src.pipeline import TRAIN_ROLES, calibration_protocol, freeze_model_bundle, load_prepared, run_train

_POLICY = {
    "role": "validation",
    "metric": "macro_f1",
    "decision_cutoff": 0.5,
    "selection": "highest mean across all registered seeds within each method",
    "tie_break": "lowest variant SHA-256",
}
_CORE_BACKBONE_ERROR = 'registered encoder candidates require backbone="roberta-base" and model_type="roberta"'
_LORA_OPTIONS = ("lora_rank", "lora_alpha", "lora_dropout", "lora_target_modules")
_ENCODER_OPTIONS = (
    "head_hidden_size", "head_dropout",
    "learning_rate", "weight_decay", "warmup_ratio", "max_grad_norm", "epochs", "patience",
    "batch_size", "accum_steps", "precision", "num_workers", "pin_memory",
)


def run_experiments(config_paths: tuple[Path, ...], data: PreparedData) -> tuple[Path, ...]:
    """Register candidate and seed budgets, fit and rank on train/validation, and freeze the shortlist."""
    from src.evaluate import evaluate_scores

    configs = tuple(load_config(path, {}) for path in config_paths)
    if not configs:
        raise ValueError("supply at least one experiment config")
    if any(cfg.use_dann for cfg in configs):
        raise ValueError(DANN_UNAVAILABLE)
    if any(cfg.run_id is None for cfg in configs) or len({cfg.run_id.casefold() for cfg in configs}) != len(configs):
        raise ValueError("every experiment config requires a distinct run_id")
    configs = tuple(sorted(configs, key=lambda cfg: cfg.run_id))
    train, validation = _registered_rows(configs, data)
    candidates, seeds, assets = _plan_candidates(configs)
    provenance = calibration_protocol(data, configs[0].calibration_fpr_budget)
    registration = {
        "schema_version": 1,
        "code": _code_identity(),
        "recipe_sha256": data.manifest["recipe_sha256"],
        **provenance,
        "seeds": seeds,
        "selection": _POLICY,
        "candidates": list(candidates.values()),
    }
    registration_hash = _json_sha256(registration)
    root = configs[0].output_root / f"experiment-{registration_hash[:16]}"
    with publish_directory(root) as output:
        write_json_atomic(output / "registration.json", registration)

    audits = []
    bundles = {}
    for cfg in configs:
        candidate = candidates[cfg.run_id]
        bundle = _fit_candidate(cfg, train, data, root / "candidates" / cfg.run_id, assets.get(cfg.run_id))
        fit = read_json(bundle.root / PROTOCOL)["fit"]
        scores = score_records(bundle, validation)
        rule = ThresholdArtifact(
            "threshold", _POLICY["decision_cutoff"], 0.0,
            provenance["split_hashes"]["validation"], bundle.manifest["model_hash"], {},
        )
        report = evaluate_scores(scores, validation, rule, groups_trustworthy=False)
        result = {
            "run_id": cfg.run_id,
            "method": candidate["method"],
            "seed": cfg.seed,
            "variant_sha256": candidate["variant_sha256"],
            "config_sha256": candidate["config_sha256"],
            "model_hash": bundle.manifest["model_hash"],
            "fit_protocol_sha256": bundle.manifest["files"][PROTOCOL],
            "selection_metric": cfg.selection_metric,
            "validation_value": report.metrics[cfg.selection_metric],
        }
        if bundle.backend == "encoder":
            result |= {key: fit[key] for key in ("checkpoint_sha256", "selected_epoch", "run_manifest_sha256")}
        audits.append((result, asdict(report), tuple(asdict(score) for score in scores)))
        bundles[cfg.run_id] = bundle
    shortlist = _select_shortlist([entry for entry, _, _ in audits])
    published = root / "shortlist"
    frozen_at = datetime.now(timezone.utc).isoformat()
    with publish_directory(published) as output:
        for entry in shortlist:
            run_id = entry["run_id"]
            bundle = bundles[run_id]
            protocol = {
                "schema_version": 1,
                "code": registration["code"],
                **provenance,
                "frozen_at_utc": frozen_at,
                "registration_sha256": registration_hash,
                "selected_run_id": run_id,
                "config": candidates[run_id]["config"],
                "fit": read_json(bundle.root / PROTOCOL)["fit"],
                "seeds": seeds,
                "shortlist": shortlist,
            }
            register_model_bundle(output / run_id, bundle, protocol)
        write_json_atomic(output / "shortlist.json", {
            "schema_version": 1,
            "frozen_at_utc": frozen_at,
            "registration_sha256": registration_hash,
            "shortlist": shortlist,
            "validation": [
                {"selection": entry, "report": report, "scores": scores} for entry, report, scores in audits
            ],
        })
    return tuple(published / entry["run_id"] for entry in shortlist)


def _registered_rows(configs: tuple[PipelineConfig, ...], data: PreparedData) -> tuple:
    manifest = data.manifest
    plan = manifest["split_plan"]
    hashes = manifest["split_hashes"]
    if "calibration" not in hashes:
        raise ValueError("experiment registration requires a prepared calibration split identity")
    expected_paths = {role: str(Path(value["path"]).resolve()) for role, value in manifest["inputs"].items()}
    for cfg in configs:
        config = config_snapshot(cfg)
        if (
            cfg.output_root != configs[0].output_root
            or cfg.calibration_fpr_budget != configs[0].calibration_fpr_budget
            or _json_sha256(cfg.split_ids) != _json_sha256(plan["explicit_ids"])
            or cfg.development_ratios != plan["development_ratios"]
            or (cfg.paths and config["paths"] != expected_paths)
        ):
            raise ValueError("experiment configs must share the prepared split plan, output_root, and calibration budget")

    roles = ("train", "validation")
    train, validation = (get_split(data, role) for role in roles)
    for role, rows in zip(roles, (train, validation), strict=True):
        if (
            not rows
            or any(type(row.label) is not int or row.label not in (0, 1) for row in rows)
            or _json_sha256([asdict(row) for row in rows]) != hashes.get(role)
        ):
            raise ValueError(f"{role} rows must match the prepared, nonempty binary-labeled split")
    if {row.id for row in train} & {row.id for row in validation}:
        raise ValueError("train and validation records overlap")
    if {row.group_id for row in train} & {row.group_id for row in validation}:
        raise ValueError("train and validation groups overlap")
    return train, validation


def _plan_candidates(configs: tuple[PipelineConfig, ...]) -> tuple:
    groups = defaultdict(set)
    candidates, assets, asset_cache = {}, {}, {}
    shared_encoder = None
    for cfg in configs:
        config = config_snapshot(cfg)
        kind = cfg.baseline_kind
        method = kind or f"encoder:{cfg.training_mode}"
        tuning = {}
        initialization = None
        if kind is None:
            options = _ENCODER_OPTIONS + (_LORA_OPTIONS if cfg.training_mode == "lora" else ())
            tuning = {key: config[key] for key in options}
        elif kind != "majority":
            tuning = {"baseline_c": float(cfg.baseline_c)}
            if (tfidf := tfidf_fit_parameters(kind)) is not None:
                tuning["tfidf"] = tfidf
        if kind in (None, "frozen_features_lr"):
            if cfg.backbone != "roberta-base":
                raise ValueError(_CORE_BACKBONE_ERROR)
            if kind == "frozen_features_lr" and cfg.initial_weights_path is None:
                raise ValueError("frozen_features_lr requires explicit local initial_weights_path")
            key = (cfg.tokenizer_path, cfg.backbone_config_path, cfg.initial_weights_path, cfg.allow_random_init)
            if key not in asset_cache:
                asset_cache[key] = local_encoder_inputs(cfg)
            assets[cfg.run_id] = asset_cache[key]
            _, architecture, initialization = assets[cfg.run_id]
            if architecture.get("model_type") != "roberta":
                raise ValueError(_CORE_BACKBONE_ERROR)
            encoder = {"backbone": cfg.backbone, "revision": cfg.revision, "max_len": cfg.max_len} | initialization
            if shared_encoder is not None and encoder != shared_encoder:
                raise ValueError("encoder candidates must share one backbone, tokenizer, initialization, and max_len")
            shared_encoder = encoder
        elif any((cfg.tokenizer_path, cfg.backbone_config_path, cfg.initial_weights_path, cfg.allow_random_init)):
            raise ValueError("local encoder assets apply only to encoder and frozen_features_lr configs")

        variant = _json_sha256({"method": method, "tuning": tuning})
        if cfg.seed in groups[variant]:
            raise ValueError(f"duplicate tuning variant and seed in {cfg.run_id}")
        groups[variant].add(cfg.seed)
        candidates[cfg.run_id] = {
            "run_id": cfg.run_id,
            "method": method,
            "seed": cfg.seed,
            "variant_sha256": variant,
            "tuning": tuning,
            "initialization": initialization,
            "config_sha256": _json_sha256(config),
            "config": config,
        }
    seeds = set.union(*groups.values())
    if any(candidate_seeds != seeds for candidate_seeds in groups.values()):
        raise ValueError("every tuning variant must use the same registered seeds")
    return candidates, sorted(seeds), assets


def _fit_candidate(cfg, train, data, run_dir, encoder_assets) -> ModelBundle:
    if cfg.baseline_kind is None:
        tokenizer, architecture, _ = encoder_assets
        result = run_train(
            cfg, data, run_dir, tokenizer=tokenizer, backbone_config=architecture,
            initial_weights=cfg.initial_weights_path, allow_random_init=cfg.allow_random_init,
        )
        bundle = freeze_model_bundle(cfg, data, result, tokenizer=tokenizer, for_selection=True)
    else:
        bundle = fit_baseline(cfg.baseline_kind, train, cfg, run_dir)
    if encoder_assets is not None:
        _, _, registered = encoder_assets
        actual = read_json(bundle.root / PROTOCOL)["fit"]["initialization"]
        if any(actual.get(key) != digest for key, digest in registered.items()):
            raise ValueError("encoder assets changed after experiment registration")
    return bundle


def _select_shortlist(validation: list[dict]) -> list[dict]:
    methods = defaultdict(lambda: defaultdict(list))
    for entry in validation:
        methods[entry["method"]][entry["variant_sha256"]].append(entry)
    shortlist = []
    for _, variants in sorted(methods.items()):
        means = {
            variant: fsum(entry["validation_value"] for entry in entries) / len(entries)
            for variant, entries in variants.items()
        }
        winner = min(means, key=lambda variant: (-means[variant], variant))
        shortlist.extend(
            entry | {"variant_mean_validation": means[winner]}
            for entry in sorted(variants[winner], key=lambda row: row["seed"])
        )
    return shortlist


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("configs", type=Path, nargs="+", metavar="CONFIG")
    args = parser.parse_args(argv)
    try:
        data = load_prepared(args.prepared, TRAIN_ROLES)
        for bundle in run_experiments(tuple(args.configs), data):
            print(bundle)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
