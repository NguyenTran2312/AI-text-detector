"""Read saved score records and summarize errors under the frozen rule."""

from dataclasses import asdict
from pathlib import Path

from src.artifacts import _json_sha256, read_json, write_json_atomic
from src.contracts import MetricReport, Record, ScoredRecord, ThresholdArtifact
from src.inference import _is_hash


def read_scored_output(
    source: Path,
) -> tuple[tuple[ScoredRecord, ...], ThresholdArtifact, tuple[Record, ...] | None]:
    """Load an evaluation or prediction output and verify its recorded decisions."""
    return _read_scored_payload(read_json(source))


def _read_scored_payload(payload: dict):
    from src.evaluate import apply_threshold

    if payload.get("schema_version") != 1:
        raise ValueError("unsupported scored output schema")
    rows = payload["scores"]
    rule = ThresholdArtifact(**payload["threshold"])
    event = payload.get("event")
    model_hash = event["model_hash"] if event is not None else payload["model_hash"]
    if rule.model_hash != model_hash:
        raise ValueError("saved threshold model identity mismatch")
    scores = tuple(ScoredRecord(row["id"], row["score"]) for row in rows)
    predictions = apply_threshold(scores, rule)
    if any(predictions[row["id"]] != row["prediction"] for row in rows):
        raise ValueError("saved predictions do not match the frozen threshold")
    label_count = sum("label" in row for row in rows)
    if label_count not in (0, len(rows)):
        raise ValueError("saved scores contain incomplete labels")
    if not label_count:
        return scores, rule, None
    records = tuple(Record(
        row["id"], "", row["label"], row["group_id"], row.get("source"), row.get("generator"),
    ) for row in rows)
    return scores, rule, records


def _evaluation_artifact_hashes(payload: dict, parents: dict) -> dict:
    evidence = {name: payload[name] for name in ("event", "threshold", "scores")}
    evidence["parents"] = parents
    return {f"{name}_sha256": _json_sha256(value) for name, value in evidence.items()}


def verify_evaluation_completion(source: Path) -> MetricReport:
    """Verify saved evidence and reproduce the report without data, a bundle, or training."""
    from src.evaluate import evaluate_scores

    payload = read_json(source)
    report_fields = MetricReport.__dataclass_fields__.keys()
    required = {"evaluation_completion", "event", "scores", "threshold"} | report_fields
    if required - payload.keys():
        raise ValueError("missing evaluation completion evidence")
    completion, event = payload["evaluation_completion"], payload["event"]
    if not isinstance(completion, dict) or not isinstance(event, dict):
        raise ValueError("invalid evaluation completion evidence")
    parents = completion.get("parents")
    parent_fields = {"calibrated_manifest_sha256", "data_manifest_sha256", "final_test_sha256"}
    if (
        completion.get("status") != "complete" or event.get("kind") != "frozen_final_test"
        or not isinstance(parents, dict) or parents.keys() != parent_fields
        or not all(_is_hash(digest) for digest in parents.values())
        or event.get("final_test_sha256") != parents["final_test_sha256"]
    ):
        raise ValueError("invalid evaluation completion or parent identities")
    if completion.get("artifacts") != _evaluation_artifact_hashes(payload, parents):
        raise ValueError("evaluation artifact hash mismatch")
    try:
        scores, rule, records = _read_scored_payload(payload)
    except (KeyError, TypeError) as error:
        raise ValueError("invalid saved evaluation evidence") from error
    if records is None:
        raise ValueError("evaluation completion requires saved labels")
    report = evaluate_scores(scores, records, rule)
    if _json_sha256(asdict(report)) != _json_sha256({name: payload[name] for name in report_fields}):
        raise ValueError("saved evaluation report differs from recomputed metrics or counts")
    return report


def run_error_analysis(source: Path, output: Path) -> Path:
    """Summarize measured errors from a labeled evaluation JSON."""
    from src.evaluate import apply_threshold, evaluate_scores

    scores, rule, records = read_scored_output(source)
    if records is None:
        raise ValueError("error analysis requires saved labels")
    predictions = apply_threshold(scores, rule)
    outcomes = {row.id: row for row in records}
    errors = [
        {
            **asdict(score),
            "label": outcomes[score.id].label,
            "prediction": predictions[score.id],
            "source": outcomes[score.id].source,
            "generator": outcomes[score.id].generator,
            "error": "false_positive" if predictions[score.id] == 1 else "false_negative",
        }
        for score in scores if predictions[score.id] != outcomes[score.id].label
    ]
    report = evaluate_scores(scores, records, rule)
    write_json_atomic(output, asdict(report) | {"threshold": asdict(rule), "errors": errors})
    return output
