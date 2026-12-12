"""Fit text baselines and serialize their scoring state as strict local artifacts."""

from dataclasses import asdict, replace
from importlib.metadata import version
from inspect import signature
import math
from pathlib import Path
import platform
from shutil import copyfile

from configs.config import config_snapshot, validate_config
from src.artifacts import _file_sha256, _json_sha256, publish_directory, read_json, write_json_atomic
from src.contracts import BASELINE_BACKENDS, DANN_UNAVAILABLE, ModelBundle, PipelineConfig, Record
from src.inference import (
    BACKBONE, BASELINE, ENCODER_WEIGHTS, SCORING, TOKENIZER, _BASELINE_PREPROCESSING,
    _FROZEN_PREPROCESSING, _LABELS, _SCORE_BATCH_SIZE, _local_tokenizer,
    _require_exportable_tokenizer, _require_scoring_records, export_tokenizer, seal_fit_bundle,
    token_batches,
)

_TFIDF = {
    "tfidf_word": {"analyzer": "word", "ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+\b"},
    "tfidf_char": {"analyzer": "char", "ngram_range": (3, 5)},
}


def tfidf_fit_parameters(kind: str | None) -> dict | None:
    """Return the effective TF-IDF recipe shared by candidate registration and fitting."""
    if kind not in _TFIDF:
        return None
    return _TFIDF[kind] | {
        "max_features": 10_000,
        "lowercase": True,
        "strip_accents": None,
        "stop_words": None,
        "min_df": 1,
        "max_df": 1.0,
        "binary": False,
        "norm": "l2",
        "use_idf": True,
        "smooth_idf": True,
        "sublinear_tf": False,
    }


def local_encoder_inputs(cfg: PipelineConfig) -> tuple:
    """Read the explicit local encoder assets and fingerprint their scoring identities."""
    if cfg.tokenizer_path is None or cfg.backbone_config_path is None:
        raise ValueError("set tokenizer_path and backbone_config_path to local assets")
    if cfg.initial_weights_path is None and (
        cfg.baseline_kind == "frozen_features_lr" or not cfg.allow_random_init
    ):
        raise ValueError("supply initial_weights_path; only source-only encoder training permits explicit random init")

    from src.dataset import tokenizer_sha256

    tokenizer = _local_tokenizer(cfg.tokenizer_path)
    _require_exportable_tokenizer(tokenizer)
    architecture = read_json(cfg.backbone_config_path)
    initial_weights = cfg.initial_weights_path
    return tokenizer, architecture, {
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "backbone_config_sha256": _json_sha256(architecture),
        "weights_sha256": _file_sha256(initial_weights) if initial_weights is not None else None,
    }


def fit_baseline(kind: str, records: tuple[Record, ...], cfg: PipelineConfig, run_dir: Path) -> ModelBundle:
    """Fit on the supplied training rows and publish a scoring-only model bundle."""
    cfg = replace(cfg, baseline_kind=kind)
    validate_config(cfg)
    if cfg.use_dann:
        raise ValueError(DANN_UNAVAILABLE)
    if kind not in BASELINE_BACKENDS:
        raise ValueError(f"unknown baseline kind: {kind!r}")
    _require_scoring_records(records)
    if not records or any(type(row.label) is not int or row.label not in (0, 1) for row in records):
        raise ValueError("baseline fitting requires nonempty, binary-labeled training records")
    labels = [row.label for row in records]
    if kind != "majority" and set(labels) != {0, 1}:
        raise ValueError("logistic baselines require both classes in training")

    backend = BASELINE_BACKENDS[kind]
    scoring = {
        "baseline_kind": kind,
        "label_map": _LABELS,
        "preprocessing": _BASELINE_PREPROCESSING,
        "dependencies": {"python": platform.python_version()},
    }
    fit = {
        "train_sha256": _json_sha256([asdict(row) for row in records]),
        "config": config_snapshot(cfg),
    }
    with publish_directory(run_dir) as output:
        info = {"schema_version": 1, "kind": kind}
        if kind == "majority":
            info["score"] = float(sum(labels) * 2 > len(labels))
        else:
            from sklearn.linear_model import LogisticRegression

            versions = ("numpy", "scipy", "scikit-learn")
            if kind in _TFIDF:
                from sklearn.feature_extraction.text import TfidfVectorizer

                parameters = tfidf_fit_parameters(kind)
                vectorizer = TfidfVectorizer(**parameters)
                features = vectorizer.fit_transform(row.text for row in records)
                info["vectorizer"] = {
                    "parameters": parameters,
                    "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
                    "idf": vectorizer.idf_.tolist(),
                }
            elif kind == "length":
                features = _length_features(records)
            else:
                tokenizer, architecture, initialization = local_encoder_inputs(cfg)
                copyfile(cfg.initial_weights_path, output / ENCODER_WEIGHTS)
                if _file_sha256(output / ENCODER_WEIGHTS) != initialization["weights_sha256"]:
                    raise ValueError("local encoder weights changed during baseline fitting")
                encoder = _frozen_encoder(architecture, output / ENCODER_WEIGHTS)
                features = _extract_frozen_features(encoder, records, tokenizer, cfg.max_len, _SCORE_BATCH_SIZE)
                export_tokenizer(output, tokenizer)
                write_json_atomic(output / BACKBONE, encoder.config.to_dict())
                scoring |= {
                    "preprocessing": _FROZEN_PREPROCESSING,
                    "max_len": cfg.max_len,
                    "batch_size": _SCORE_BATCH_SIZE,
                }
                versions += ("torch", "transformers", "tokenizers")
                fit["initialization"] = initialization
            scoring["dependencies"].update({package: version(package) for package in versions})

            # Newer scikit-learn expresses the same regularization as alpha = 1 / C.
            penalty = (
                {"alpha": 1 / cfg.baseline_c}
                if "alpha" in signature(LogisticRegression).parameters else {"C": cfg.baseline_c}
            )
            classifier = LogisticRegression(**penalty, max_iter=1000, random_state=cfg.seed)
            classifier.fit(features, labels)
            info["classifier"] = {
                "classes": classifier.classes_.tolist(),
                "coefficients": classifier.coef_[0].tolist(),
                "intercept": float(classifier.intercept_[0]),
            }
        write_json_atomic(output / BASELINE, info)
        write_json_atomic(output / SCORING, scoring)
        bundle = seal_fit_bundle(output, backend, fit)
    return ModelBundle(Path(run_dir).resolve(), bundle.backend, bundle.manifest)


def _score_baseline(bundle: ModelBundle, records: tuple[Record, ...], scoring: dict) -> list[float]:
    """Apply verified local baseline state without deserializing executable objects."""
    kind = scoring["baseline_kind"]
    payload = read_json(bundle.root / BASELINE)
    if payload.get("schema_version") != 1 or payload.get("kind") != kind:
        raise ValueError("baseline scoring state and scoring configuration disagree")
    if kind == "majority":
        score = payload.get("score")
        if not _finite_number(score) or score not in (0, 1):
            raise ValueError("invalid majority scoring state")
        return [float(score)] * len(records)
    if kind in _TFIDF:
        vectorizer = _restore_vectorizer(kind, payload.get("vectorizer"))
        features = vectorizer.transform(row.text for row in records)
    elif kind == "length":
        features = _length_features(records)
    else:
        encoder = _frozen_encoder(
            read_json(bundle.root / BACKBONE), bundle.root / ENCODER_WEIGHTS, complete=True,
        )
        tokenizer = _local_tokenizer(bundle.root / TOKENIZER)
        features = _extract_frozen_features(
            encoder, records, tokenizer, scoring["max_len"], scoring["batch_size"],
        )
    return _logistic_scores(features, payload.get("classifier"))


def _finite_number(value) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _restore_vectorizer(kind: str, payload: dict):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not isinstance(payload, dict):
        raise ValueError("missing fitted TF-IDF state")
    terms, idf = payload.get("vocabulary"), payload.get("idf")
    if (
        not isinstance(terms, dict) or not terms
        or any(not isinstance(term, str) or not term for term in terms)
        or any(type(index) is not int for index in terms.values())
        or set(terms.values()) != set(range(len(terms)))
        or not isinstance(idf, list) or len(idf) != len(terms)
        or any(not _finite_number(weight) or weight <= 0 for weight in idf)
    ):
        raise ValueError("invalid fitted TF-IDF state")
    parameters = _TFIDF[kind]
    if "parameters" in payload:
        parameters = tfidf_fit_parameters(kind)
        if (
            _json_sha256(payload["parameters"]) != _json_sha256(parameters)
            or len(terms) > parameters["max_features"]
        ):
            raise ValueError("TF-IDF state differs from the fitted recipe")
    vectorizer = TfidfVectorizer(vocabulary=terms, **parameters)
    vectorizer.idf_ = np.asarray(idf, dtype=np.float64)
    return vectorizer


def _length_features(records: tuple[Record, ...]):
    import numpy as np

    return np.array([[math.log1p(len(row.text))] for row in records], dtype=np.float64)


def _frozen_encoder(architecture: dict, weights: Path, *, complete: bool = False):
    import torch

    from src.model import build_encoder

    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        encoder = build_encoder(architecture, weights, require_complete_config=complete)
    return encoder.requires_grad_(False).float().eval()


def _extract_frozen_features(encoder, records: tuple[Record, ...], tokenizer, max_len: int, batch_size: int):
    import torch

    from src.model import cls_features

    with torch.inference_mode():
        batches = token_batches(records, tokenizer, max_len, batch_size)
        return torch.cat([
            cls_features(encoder, batch["input_ids"], batch["attention_mask"]) for batch in batches
        ]).numpy()


def _logistic_scores(features, payload: dict) -> list[float]:
    import numpy as np
    from scipy.special import expit

    if not isinstance(payload, dict):
        raise ValueError("missing fitted logistic classifier")
    classes = payload.get("classes")
    coefficients = payload.get("coefficients")
    intercept = payload.get("intercept")
    if (
        not isinstance(classes, list) or len(classes) != 2
        or any(type(label) is not int for label in classes) or set(classes) != {0, 1}
        or not isinstance(coefficients, list) or len(coefficients) != features.shape[1]
        or any(not _finite_number(value) for value in coefficients)
        or not _finite_number(intercept)
    ):
        raise ValueError("invalid fitted logistic classifier state")
    logits = features @ np.asarray(coefficients, dtype=np.float64) + intercept
    return expit(logits if classes[1] == 1 else -logits).tolist()
