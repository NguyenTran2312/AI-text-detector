"""Choose calibration rules and measure frozen decisions from saved scores."""

from collections import defaultdict
from dataclasses import asdict
from itertools import groupby
from math import sqrt
from numbers import Integral, Real
from operator import itemgetter

import numpy as np

from src.contracts import MetricReport, Record, ScoredRecord, ThresholdArtifact

THRESHOLD_ALGORITHM_VERSION = 1
_BOOTSTRAP_REPLICATES = 1000
_BOOTSTRAP_SEED = 42
_CONFIDENCE_LEVEL = .95
_RATE_CLASSES = {"fpr": 0, "tpr": 1}
_NO_CLASS = {"fpr": "no_human_records", "tpr": "no_machine_records"}


def choose_threshold(
    scores: tuple[ScoredRecord, ...],
    labels: dict[str, int],
    budget: float,
    model_hash: str,
    calibration_hash: str,
) -> ThresholdArtifact:
    """Choose the best observed rule under an empirical calibration FPR budget."""
    budget = _probability(budget, "budget")
    if budget == 1:
        raise ValueError("budget must be less than 1")
    if any(not isinstance(value, str) or not value.strip() for value in (model_hash, calibration_hash)):
        raise ValueError("model_hash and calibration_hash must be nonblank strings")

    by_id = _score_index(scores)
    _require_matching_ids(by_id, labels)
    if not by_id:
        raise ValueError("calibration requires scores")
    _validate_labels(labels.values())
    positives = sum(int(label) for label in labels.values())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("calibration requires both human and machine labels")

    best = None
    tp = fp = 0
    sorted_scores = sorted(by_id.items(), key=itemgetter(1), reverse=True)
    for cutoff, tied in groupby(sorted_scores, key=itemgetter(1)):
        for record_id, _ in tied:
            tp += int(labels[record_id])
            fp += 1 - int(labels[record_id])
        if fp / negatives > budget:
            break
        if tp and (best is None or (tp, -fp, cutoff) > best):
            best = (tp, -fp, cutoff)

    if best is None:
        mode, value, tp, fp = "reject_all", None, 0, 0
        reason = "no_positive_recall_within_budget"
    else:
        tp, negative_fp, value = best
        mode, fp, reason = "threshold", -negative_fp, None
    return ThresholdArtifact(
        mode=mode,
        value=value,
        budget=budget,
        calibration_hash=calibration_hash,
        model_hash=model_hash,
        achieved_rates={
            "fpr": fp / negatives,
            "tpr": tp / positives,
            "counts": {"tn": negatives - fp, "fp": fp, "fn": positives - tp, "tp": tp},
            "reason": reason,
        },
        algorithm_version=THRESHOLD_ALGORITHM_VERSION,
    )


def apply_threshold(scores: tuple[ScoredRecord, ...], artifact: ThresholdArtifact) -> dict[str, int]:
    """Apply an inclusive, frozen cutoff to positive-class scores in input order."""
    return _apply_rule(_score_index(scores), artifact)


def evaluate_scores(
    scores: tuple[ScoredRecord, ...],
    records: tuple[Record, ...],
    artifact: ThresholdArtifact,
    *,
    groups_trustworthy: bool | None = None,
) -> MetricReport:
    """Measure a frozen decision rule on labeled records with matching score IDs.

    Explicit nonblank group IDs represent sampling units by default. For T2
    derived IDs, pass groups_trustworthy=True only when original grouping for
    the evaluated records is verified. False suppresses grouping-based CIs.
    """
    ordered, labels = _labeled_records(records)
    values, predictions = _evaluation_inputs(scores, ordered, artifact)
    report = _report(ordered, labels, values, predictions, groups_trustworthy)
    for field in ("source", "generator"):
        subsets = defaultdict(list)
        for index, record in enumerate(ordered):
            subgroup = getattr(record, field)
            if isinstance(subgroup, str) and subgroup.strip():
                subsets[subgroup].append(index)
        report.subgroups[field] = {
            name: asdict(_report(
                tuple(ordered[index] for index in indices),
                labels[indices], values[indices], predictions[indices], groups_trustworthy,
                subgroup=True,
            ))
            for name, indices in sorted(subsets.items())
        }
    return report


def compare_paired_scores(
    baseline_scores: tuple[ScoredRecord, ...],
    candidate_scores: tuple[ScoredRecord, ...],
    records: tuple[Record, ...],
    baseline_artifact: ThresholdArtifact,
    candidate_artifact: ThresholdArtifact,
    *,
    groups_trustworthy: bool | None = None,
) -> dict:
    """Estimate candidate minus baseline FPR/TPR from common group draws."""
    ordered, labels = _labeled_records(records)
    _, baseline = _evaluation_inputs(baseline_scores, ordered, baseline_artifact)
    _, candidate = _evaluation_inputs(candidate_scores, ordered, candidate_artifact)
    baseline_rates = _rates(_confusion(labels, baseline))
    candidate_rates = _rates(_confusion(labels, candidate))
    intervals, interval_reasons = _bootstrap_intervals(
        ordered, labels, (baseline, candidate), _RATE_CLASSES, groups_trustworthy,
    )
    deltas = {
        rate: candidate_rates[rate] - baseline_rates[rate] if baseline_rates[rate] is not None else None
        for rate in _RATE_CLASSES
    }
    reasons = {rate: _NO_CLASS[rate] for rate, delta in deltas.items() if delta is None}
    reasons.update({f"intervals.{rate}": reason for rate, reason in interval_reasons.items()})
    return {
        "deltas": deltas,
        "counts": _sample_counts(ordered, labels),
        "intervals": intervals,
        "undefined_reasons": reasons,
    }


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return float(value)


def _require_unique_id(record_id, seen):
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record IDs must be nonblank strings")
    if record_id in seen:
        raise ValueError(f"duplicate record ID: {record_id!r}")


def _score_index(scores):
    by_id = {}
    for entry in scores:
        _require_unique_id(entry.id, by_id)
        by_id[entry.id] = _probability(entry.score, f"score for {entry.id!r}")
    return by_id


def _validate_labels(labels):
    if any(isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1) for label in labels):
        raise ValueError("labels must be integer 0 (human) or 1 (machine)")


def _require_matching_ids(scores, labels):
    if scores.keys() != labels.keys():
        raise ValueError("score IDs must match labeled IDs exactly")


def _apply_rule(scores, artifact):
    if artifact.mode == "reject_all" and artifact.value is None:
        return dict.fromkeys(scores, 0)
    if artifact.mode != "threshold":
        raise ValueError("invalid threshold artifact mode or value")
    cutoff = _probability(artifact.value, "threshold")
    return {record_id: int(value >= cutoff) for record_id, value in scores.items()}


def _labeled_records(records):
    if not records:
        raise ValueError("evaluation requires labeled records")
    by_id = {}
    for record in records:
        _require_unique_id(record.id, by_id)
        by_id[record.id] = record
    ordered = tuple(by_id[record_id] for record_id in sorted(by_id))
    _validate_labels(record.label for record in ordered)
    return ordered, np.array([record.label for record in ordered], dtype=np.int64)


def _evaluation_inputs(scores, records, artifact):
    by_id = _score_index(scores)
    _require_matching_ids(by_id, dict.fromkeys(record.id for record in records))
    predictions = _apply_rule(by_id, artifact)
    return (
        np.array([by_id[record.id] for record in records]),
        np.array([predictions[record.id] for record in records], dtype=np.int64),
    )


def _confusion(labels, predictions):
    return tuple(int(count) for count in np.bincount(2 * labels + predictions, minlength=4))


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _rates(confusion):
    tn, fp, fn, tp = confusion
    return {"fpr": _ratio(fp, tn + fp), "tpr": _ratio(tp, fn + tp)}


def _report(records, labels, values, predictions, groups_trustworthy, *, subgroup=False):
    confusion = _confusion(labels, predictions)
    tn, fp, fn, tp = confusion
    rates = _rates(confusion)
    counts = _sample_counts(records, labels) | dict(zip(("tn", "fp", "fn", "tp"), confusion, strict=True))
    human_f1 = _ratio(2 * tn, 2 * tn + fp + fn) or 0.0
    machine_f1 = _ratio(2 * tp, 2 * tp + fp + fn) or 0.0
    class_precision = {"0": _ratio(tn, tn + fn), "1": _ratio(tp, tp + fp)}
    class_recall = {"0": _ratio(tn, tn + fp), "1": rates["tpr"]}
    metrics = {
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": (tn + tp) / len(records),
        "macro_f1": (human_f1 + machine_f1) / 2,
        "per_class_f1": {"0": human_f1, "1": machine_f1},
        "precision": class_precision["1"],
        "per_class_precision": class_precision,
        "per_class_recall": class_recall,
    } | rates
    reasons = {rate: _NO_CLASS[rate] for rate, value in rates.items() if value is None}
    for label, name in (("0", "human"), ("1", "machine")):
        if class_precision[label] is None:
            reasons[f"per_class_precision.{label}"] = f"no_predicted_{name}_records"
        if class_recall[label] is None:
            reasons[f"per_class_recall.{label}"] = f"no_{name}_records"
    if metrics["precision"] is None:
        reasons["precision"] = reasons["per_class_precision.1"]
    if rates["fpr"] is None or rates["tpr"] is None:
        for metric in ("roc_auc", "average_precision", "fpr_at_95_tpr"):
            metrics[metric] = None
            reasons[metric] = "both_classes_required"
    else:
        metrics.update(_ranking_metrics(labels, values))

    if subgroup:
        intervals, interval_reasons = _bootstrap_intervals(
            records, labels, (predictions,), _RATE_CLASSES, groups_trustworthy,
        )
    else:
        interval, reason = _final_fpr_interval(records, labels, predictions, groups_trustworthy, fp)
        intervals = {"fpr": interval}
        interval_reasons = {"fpr": reason} if reason else {}
    metrics["intervals"] = intervals
    reasons.update({f"intervals.{rate}": reason for rate, reason in interval_reasons.items()})
    return MetricReport(metrics=metrics, counts=counts, undefined_reasons=reasons, subgroups={})


def _ranking_metrics(labels, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    fprs, tprs, _ = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    eligible = np.flatnonzero(tprs >= .95)
    # ROC FPR is nondecreasing. Among equal FPRs, report the highest achieved TPR.
    smallest_fpr = fprs[eligible[0]]
    best_tpr = tprs[eligible[fprs[eligible] == smallest_fpr][-1]]
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores, pos_label=1)),
        "fpr_at_95_tpr": {"fpr": float(smallest_fpr), "actual_tpr": float(best_tpr)},
    }


def _group_id(record):
    return record.group_id if isinstance(record.group_id, str) and record.group_id.strip() else None


def _sample_counts(records, labels):
    human_groups, machine_groups = set(), set()
    ungrouped = 0
    for record, label in zip(records, labels, strict=True):
        group = _group_id(record)
        if group is None:
            ungrouped += 1
        else:
            (human_groups if label == 0 else machine_groups).add(group)
    humans = int(np.count_nonzero(labels == 0))
    return {
        "records": len(records),
        "human_records": humans,
        "machine_records": len(records) - humans,
        "groups": len(human_groups | machine_groups),
        "human_groups": len(human_groups),
        "machine_groups": len(machine_groups),
        "ungrouped_records": ungrouped,
    }


def _group_problem(groups, groups_trustworthy):
    if None in groups:
        return "missing_group_ids"
    if groups_trustworthy is not True and (
        groups_trustworthy is not None or any(group.startswith("derived:") for group in groups)
    ):
        return "group_provenance_unverified"
    return None


def _final_fpr_interval(records, labels, predictions, groups_trustworthy, fp):
    humans = labels == 0
    human_records = tuple(record for record, human in zip(records, humans, strict=True) if human)
    if not human_records:
        return None, _NO_CLASS["fpr"]
    groups = {_group_id(record) for record in human_records}
    problem = _group_problem(groups, groups_trustworthy)
    if problem:
        return None, problem
    if len(groups) == len(human_records):
        return _wilson_interval(fp, len(human_records)), None
    intervals, reasons = _bootstrap_intervals(
        human_records, labels[humans], (predictions[humans],), ("fpr",), groups_trustworthy,
    )
    return intervals["fpr"], reasons.get("fpr")


def _wilson_interval(events, total):
    z = 1.959963984540054
    proportion = events / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    margin = z * sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return {
        "method": "wilson",
        "confidence_level": _CONFIDENCE_LEVEL,
        "lower": max(0.0, center - margin) if events else 0.0,
        "upper": min(1.0, center + margin) if events < total else 1.0,
    }


def _bootstrap_intervals(records, labels, predictions, rates, groups_trustworthy):
    group_ids = [_group_id(record) for record in records]
    groups = set(group_ids)
    problem = _group_problem(groups, groups_trustworthy)
    if not problem and len(groups) < 2:
        problem = "fewer_than_two_groups"
    if problem:
        return dict.fromkeys(rates), dict.fromkeys(rates, problem)

    group_index = {group: index for index, group in enumerate(sorted(groups))}
    indices = [group_index[group] for group in group_ids]
    counts = np.zeros((len(groups), len(predictions), 4), dtype=np.int64)
    for model, model_predictions in enumerate(predictions):
        np.add.at(counts[:, model], (indices, 2 * labels + model_predictions), 1)

    # Resample complete groups. In paired comparisons both models share every draw.
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    sampled = np.empty((_BOOTSTRAP_REPLICATES, len(predictions), 4), dtype=np.int64)
    batch_size = max(1, 100_000 // len(groups))
    for start in range(0, _BOOTSTRAP_REPLICATES, batch_size):
        stop = min(start + batch_size, _BOOTSTRAP_REPLICATES)
        draw = rng.integers(len(groups), size=(stop - start, len(groups)))
        sampled[start:stop] = counts[draw].sum(axis=1)

    paired = len(predictions) == 2
    intervals, reasons = {}, {}
    for rate in rates:
        class_index = _RATE_CLASSES[rate]
        first = 2 * class_index
        successes = sampled[:, :, first + 1]
        totals = sampled[:, :, first:first + 2].sum(axis=2)
        estimates = np.divide(
            successes, totals, out=np.full(totals.shape, np.nan), where=totals > 0,
        )
        distribution = estimates[:, 1] - estimates[:, 0] if paired else estimates[:, 0]
        defined = distribution[np.isfinite(distribution)]
        interval = {
            "method": "paired_group_bootstrap" if paired else "group_bootstrap",
            "confidence_level": _CONFIDENCE_LEVEL,
            "lower": None,
            "upper": None,
            "replicates": _BOOTSTRAP_REPLICATES,
            "undefined_replicates": _BOOTSTRAP_REPLICATES - len(defined),
            "seed": _BOOTSTRAP_SEED,
        }
        supported_groups = np.count_nonzero(counts[:, 0, first:first + 2].sum(axis=1))
        if supported_groups == 0:
            reasons[rate] = _NO_CLASS[rate]
        elif supported_groups == 1:
            reasons[rate] = "fewer_than_two_groups_with_class_support"
        elif len(defined) == 0:
            reasons[rate] = "all_bootstrap_replicates_undefined"
        else:
            low, high = np.percentile(defined, [2.5, 97.5])
            interval.update(lower=float(low), upper=float(high))
        intervals[rate] = interval
    return intervals, reasons
