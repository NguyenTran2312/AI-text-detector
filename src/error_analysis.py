"""Read saved score records and summarize errors under the frozen rule."""

from dataclasses import asdict
from pathlib import Path

from src.artifacts import read_json, write_json_atomic
from src.contracts import Record, ScoredRecord, ThresholdArtifact


def read_scored_output(
    source: Path,
) -> tuple[tuple[ScoredRecord, ...], ThresholdArtifact, tuple[Record, ...] | None]:
    """Load an evaluation or prediction output and verify its recorded decisions."""
    from src.evaluate import apply_threshold

    payload = read_json(source)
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
