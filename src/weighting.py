"""Deterministic, train-only loss weights with auditable domain/label counts."""
from collections import Counter
from dataclasses import asdict
import math
import struct

from src.artifacts import _json_sha256

POLICIES = ("natural", "domain_label_independent", "domain_label_balanced")
WEIGHTING_VERSION = 1


def loss_weight_ledger(records, policy):
    """Build weights from exactly the supplied training rows, never holdout counts.

    B removes domain-label association while preserving both empirical marginals.
    C preserves domain mass but gives each label half of each domain's loss mass.
    Recorded per-row weights are rounded to the actual FP32 training values.
    """
    if policy not in POLICIES:
        raise ValueError("unsupported loss_weighting policy")
    records = tuple(records)
    if not records or any(type(row.label) is not int or row.label not in (0, 1) for row in records):
        raise ValueError("loss weights require nonempty binary-labeled training rows")
    ids = [row.id for row in records]
    if any(not isinstance(value, str) or not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("loss weights require unique nonblank training IDs")
    if policy != "natural" and any(not isinstance(row.source, str) or not row.source.strip() for row in records):
        raise ValueError("domain loss weighting requires a nonblank source on every train row")
    domains = Counter(row.source if isinstance(row.source, str) and row.source.strip() else "<unspecified>" for row in records)
    classes = Counter(row.label for row in records)
    cells = Counter(((row.source if isinstance(row.source, str) and row.source.strip() else "<unspecified>"), row.label) for row in records)
    weights_by_cell, cell_rows = {}, []
    for domain, total in sorted(domains.items()):
        if policy != "natural" and any(cells[domain, label] == 0 for label in (0, 1)):
            raise ValueError(f"domain loss weighting requires both labels in train domain {domain!r}")
        for label in (0, 1):
            count = cells[domain, label]
            if policy == "natural":
                weight = 1.0
            elif policy == "domain_label_independent":
                weight = total * (classes[label] / len(records)) / count
            else:
                weight = total / (2 * count)
            actual = struct.unpack("!f", struct.pack("!f", weight))[0]
            if not math.isfinite(actual) or actual <= 0:
                raise ValueError("loss weights must be positive and finite in FP32")
            weights_by_cell[domain, label] = actual
            cell_rows.append({"source": domain, "label": label, "count": count,
                              "formula_weight": weight, "training_weight_fp32": actual})
    weights = tuple(weights_by_cell[(row.source if isinstance(row.source, str) and row.source.strip() else "<unspecified>"), row.label] for row in records)
    ledger = {
        "schema_version": WEIGHTING_VERSION, "policy": policy, "normalization": "sample_count",
        "train_rows_sha256": _json_sha256([asdict(row) for row in records]),
        "class_counts": {str(label): classes[label] for label in (0, 1)}, "cells": cell_rows,
        "rows": [{"id": row.id, "weight": weight} for row, weight in zip(records, weights, strict=True)],
    }
    return weights, ledger
