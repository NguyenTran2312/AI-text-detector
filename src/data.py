"""Prepare local JSONL records and isolate related records across split roles."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import blake2b, sha256
import json
from pathlib import Path
import unicodedata

from configs.config import validate_config
from src.contracts import (
    DEVELOPMENT_ROLES, INPUT_ROLES, SPLIT_ROLES, PipelineConfig, PreparedData, Record,
)

TRAIN_ROLES = ("train", "validation")
_RECORD_ROLES = (*SPLIT_ROLES, "predict")
_GROUP_FIELDS = ("group_id", "document_id", "prompt_id")
_NEAR_FINGERPRINTS = 8
_NEAR_MAX_BUCKET = 64
_NEAR_MIN_SHINGLES = 4
_NEAR_THRESHOLD = Fraction(4, 5)
_RECIPE = {
    "version": 2,
    "model_text": "original nonblank Unicode text",
    "exact_key": "NFKC, casefold, collapse whitespace",
    "unicode_version": unicodedata.unidata_version,
    "group_fields": list(_GROUP_FIELDS),
    "group_scope": "same field and ID in matching namespaces; unscoped IDs link to every scope",
    "near_duplicates": {
        "unit": "whitespace word trigrams from the exact key",
        "min_distinct_trigrams": _NEAR_MIN_SHINGLES,
        "candidate_key": "shared bottom blake2b-64 trigram fingerprints",
        "fingerprints": _NEAR_FINGERPRINTS,
        "max_bucket_size": _NEAR_MAX_BUCKET,
        "jaccard_threshold": float(_NEAR_THRESHOLD),
        "decision": "link candidates at or above the threshold; skip oversized buckets",
        "coverage": "heuristic; unlinked texts may still be related",
    },
    "development_allocation": "largest groups first, seeded ties, largest row-count deficit",
}


@dataclass(frozen=True)
class _Row:
    record: Record
    exact_key: str
    origin: dict
    group_keys: tuple[tuple[str, str, str], ...]
    rejection: str | None


def prepare_data(inputs: dict[str, Path], cfg: PipelineConfig) -> PreparedData:
    """Read JSONL role files without modifying them and return auditable split membership.

    Already role-partitioned files require no new split. A pooled development file
    requires an explicit assignment plan. A file supplied as final_test keeps its
    membership, input order, and record contents, or preparation fails.
    """
    validate_config(cfg)
    if not isinstance(inputs, dict) or not inputs or not inputs.keys() <= set(INPUT_ROLES):
        raise ValueError("inputs must be a nonempty mapping of valid roles to local JSONL paths")
    if any(not isinstance(path, Path) for path in inputs.values()):
        raise ValueError("input paths must be Path values")
    if "development" in inputs and cfg.split_ids is None and cfg.development_ratios is None:
        raise ValueError("development input requires explicit split_ids or development_ratios")

    explicit = {record_id: role for role, ids in (cfg.split_ids or {}).items() for record_id in ids}
    rows, quarantine, input_manifest = _read_inputs(inputs, explicit)
    _validate_explicit_assignments(explicit, cfg, rows, quarantine, "final_test" in inputs)
    components, id_conflicts, label_conflicts, near = _group_rows(rows)
    accepted_by_index, allocations, official_overlap = _allocate(
        rows, components, id_conflicts, label_conflicts, explicit, cfg, quarantine
    )
    records = tuple(accepted_by_index[index] for index in sorted(accepted_by_index))
    roles = (inputs.keys() & set(_RECORD_ROLES)) | allocations.keys()
    if "development" in inputs or cfg.split_ids is not None:
        roles |= set(DEVELOPMENT_ROLES)
    if cfg.split_ids is not None:
        roles |= cfg.split_ids.keys()
    split_ids = {role: tuple(allocations.get(role, ())) for role in _RECORD_ROLES if role in roles}
    lineage = {
        record.id: rows[index].origin | {"group_id": record.group_id}
        for index, record in accepted_by_index.items()
    }
    serialized = {record.id: asdict(record) for record in records}
    quarantine.sort(key=lambda item: (item["input_role"], item["line"]))

    manifest = {
        "schema_version": 1,
        "inputs": input_manifest,
        "raw_sha256": _digest({
            role: metadata["raw_sha256"] for role, metadata in input_manifest.items()
        }),
        "processed_sha256": _digest(list(serialized.values())),
        "recipe": deepcopy(_RECIPE),
        "recipe_sha256": _digest(_RECIPE),
        "split_sha256": _digest(split_ids),
        "split_hashes": {
            role: _digest([serialized[record_id] for record_id in ids]) for role, ids in split_ids.items()
        },
        "split_plan": {
            "seed": cfg.seed,
            "development_ratios": dict(cfg.development_ratios) if cfg.development_ratios is not None else None,
            "explicit_ids": (
                {role: list(ids) for role, ids in cfg.split_ids.items()} if cfg.split_ids is not None else None
            ),
            "fixed_final_test_input": "final_test" in inputs,
        },
        "counts": {
            "accepted": len(records),
            "quarantined": len(quarantine),
            "by_role": {role: len(ids) for role, ids in split_ids.items()},
        },
        "lineage": lineage,
        "quarantine": quarantine,
        "rejection_counts": dict(Counter(item["reason"] for item in quarantine)),
        "grouping": {"near_duplicates": near, "official_test_overlaps": official_overlap},
        "provenance": _provenance(lineage, "final_test" in inputs),
    }
    return PreparedData(records=records, split_ids=split_ids, manifest=manifest)


def get_split(data: PreparedData, role: str) -> tuple[Record, ...]:
    """Return records in the role's recorded order."""
    if role not in _RECORD_ROLES:
        raise ValueError(f"unknown split role: {role}")
    by_id = {record.id: record for record in data.records}
    return tuple(by_id[record_id] for record_id in data.split_ids.get(role, ()))


def training_rows(
    data: PreparedData, *, configs: tuple[PipelineConfig, ...] = (),
) -> dict[str, tuple[Record, ...]]:
    """Select binary-labeled fit rows and bind them to preparation for managed configs."""
    try:
        records = {role: get_split(data, role) for role in TRAIN_ROLES}
    except KeyError as error:
        raise ValueError(f"training split references a missing record: {error}") from error

    for role, rows in records.items():
        if not rows:
            raise ValueError(f"{role} split is empty")
        if any(type(row.label) is not int or row.label not in (0, 1) for row in rows):
            raise ValueError(f"{role} split requires binary labels")
    train, validation = (records[role] for role in TRAIN_ROLES)
    if {row.id for row in train} & {row.id for row in validation}:
        raise ValueError("train and validation records overlap")

    if configs:
        hashes = data.manifest.get("split_hashes")
        if not isinstance(hashes, dict):
            raise ValueError("missing prepared split hashes")
        for role, rows in records.items():
            if _digest([asdict(row) for row in rows]) != hashes.get(role):
                raise ValueError(f"{role} rows must match the prepared split")
        if {row.group_id for row in train} & {row.group_id for row in validation}:
            raise ValueError("train and validation groups overlap")
        _validate_training_plan(data.manifest, configs)
    return records


def _validate_training_plan(manifest: dict, configs: tuple[PipelineConfig, ...]) -> None:
    plan = manifest.get("split_plan")
    if not isinstance(plan, dict) or not {"explicit_ids", "development_ratios"} <= plan.keys():
        raise ValueError("missing prepared split plan")
    try:
        expected_paths = {
            role: Path(details["path"]).resolve() for role, details in manifest["inputs"].items()
        }
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("invalid prepared input paths") from error
    # The preparation seed owns allocation. Each config seed owns fitting.
    for cfg in configs:
        if (
            _digest(cfg.split_ids) != _digest(plan["explicit_ids"])
            or cfg.development_ratios != plan["development_ratios"]
        ):
            raise ValueError("training configuration must match the prepared split plan")
        if cfg.paths and {role: path.resolve() for role, path in cfg.paths.items()} != expected_paths:
            raise ValueError("training configuration must match the prepared input paths")


def _digest(value: object) -> str:
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(content.encode("utf-8")).hexdigest()


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _nonblank_string(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def _identifier(value):
    return str(value) if type(value) is int else _nonblank_string(value)


def _read_row(raw, origin, explicit):
    try:
        encoding = "utf-8-sig" if origin["line"] == 1 else "utf-8"
        row = json.loads(
            raw.decode(encoding), object_pairs_hook=_unique_fields, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if not isinstance(row, dict):
        return None, "invalid_record"

    record_id = _identifier(row.get("id"))
    text = _nonblank_string(row.get("text"))
    role = origin["input_role"]
    if role == "development" and record_id is not None:
        role = explicit.get(record_id, role)
    label = row.get("label")
    reason = None
    if record_id is None:
        reason = "missing_or_invalid_id"
    else:
        origin.update(id=record_id, original_id=row["id"])
    if text is None:
        reason = reason or "missing_or_invalid_text"
    elif label is not None and (type(label) is not int or label not in (0, 1)):
        reason = reason or "invalid_label"
    elif role == "predict" and label is not None:
        reason = reason or "unexpected_predict_label"
    elif label is None and role not in ("predict", "adaptation"):
        reason = reason or "missing_label"

    groups = {key: row[key] for key in _GROUP_FIELDS if _identifier(row.get(key)) is not None}
    namespace = _nonblank_string(row.get("group_namespace"))
    group_keys = tuple((key, namespace or "", str(value)) for key, value in groups.items())
    source = _nonblank_string(row.get("source"))
    generator = _nonblank_string(row.get("generator")) or _nonblank_string(row.get("model"))
    origin.update(
        original_groups=groups,
        group_namespace=namespace,
        source=source,
        license=_nonblank_string(row.get("license")),
        version=_nonblank_string(row.get("version")),
    )
    if record_id is None and text is None and not group_keys:
        return None, reason
    exact_key = " ".join(unicodedata.normalize("NFKC", text).casefold().split()) if text else ""
    # Rejected rows can still link valid records through their usable identity or text.
    record = Record(record_id or "", text or "", label if reason is None else None, "", source, generator)
    return _Row(record, exact_key, origin, group_keys, reason), reason


def _read_inputs(inputs, explicit):
    rows, quarantine, manifest = [], [], {}
    for role, path in sorted(inputs.items()):
        raw_hash = sha256()
        file_rows = []
        line = 0
        with path.open("rb") as file:
            for line, raw in enumerate(file, 1):
                raw_hash.update(raw)
                origin = {
                    "input_role": role,
                    "line": line,
                    "id": None,
                    "raw_sha256": sha256(raw).hexdigest(),
                }
                row, reason = _read_row(raw, origin, explicit)
                if role == "final_test" and reason is not None:
                    raise ValueError(f"final_test {path}:{line}: {reason}")
                if row is not None:
                    file_rows.append(row)
                else:
                    quarantine.append(origin | {"reason": reason})
        if role == "final_test" and not file_rows:
            raise ValueError(f"final_test {path}: file has no records")
        rows.extend(file_rows)
        manifest[role] = {
            "path": str(path),
            "raw_sha256": raw_hash.hexdigest(),
            "rows": line,
            "sources": _known_values(file_rows, "source"),
            "licenses": _known_values(file_rows, "license"),
            "versions": _known_values(file_rows, "version"),
        }
    return rows, quarantine, manifest


def _known_values(rows, field):
    return sorted({row.origin[field] for row in rows if row.origin[field] is not None})


def _validate_explicit_assignments(explicit, cfg, rows, quarantine, has_official):
    if cfg.split_ids is None:
        return
    if has_official:
        actual = {row.record.id for row in rows if row.origin["input_role"] == "final_test"}
        requested = set(cfg.split_ids.get("final_test", actual))
        if requested != actual or any(explicit.get(record_id, "final_test") != "final_test" for record_id in actual):
            raise ValueError("explicit split_ids cannot change fixed final_test membership")
    supplied_ids = {row.record.id for row in rows if row.record.id} | {item["id"] for item in quarantine}
    unknown = explicit.keys() - supplied_ids
    if unknown:
        raise ValueError(f"explicit split_ids missing from inputs: {', '.join(sorted(unknown))}")


def _group_rows(rows):
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = sorted((root(left), root(right)))
        parent[right] = left

    by_id, by_exact, by_group = defaultdict(list), defaultdict(list), {}
    for index, row in enumerate(rows):
        if row.record.id:
            by_id[row.record.id].append(index)
        if row.exact_key:
            by_exact[row.exact_key].append(index)
        for key in row.group_keys:
            union(index, by_group.setdefault(key, index))

    for (field, namespace, value), index in by_group.items():
        if namespace:
            unscoped = by_group.get((field, "", value))
            if unscoped is not None:
                union(index, unscoped)

    id_conflicts = {}
    label_conflicts = set()
    for matches in by_id.values():
        if len(matches) > 1:
            official = _official(rows, matches)
            if len(official) > 1:
                raise ValueError(f"duplicate ID in final_test: {rows[official[0]].record.id}")
            labels = {rows[index].record.label for index in matches} - {None}
            reason = "conflicting_labels" if len(labels) > 1 else "duplicate_id"
            id_conflicts.update(dict.fromkeys(matches, reason))
    for matches in by_exact.values():
        official = _official(rows, matches)
        if len({rows[index].record.label for index in official}) > 1:
            raise ValueError("conflicting labels for normalized exact duplicates in final_test")
        labels = {rows[index].record.label for index in matches} - {None}
        if len(labels) > 1:
            label_conflicts.update(matches)
    for units in (by_id, by_exact):
        for matches in units.values():
            for index in matches[1:]:
                union(matches[0], index)

    near = _link_near_duplicates(rows, [members[0] for members in by_exact.values()], union)
    components = defaultdict(list)
    for index in range(len(rows)):
        components[root(index)].append(index)
    return components.values(), id_conflicts, label_conflicts, near


def _official(rows, indices):
    return [index for index in indices if rows[index].origin["input_role"] == "final_test"]


def _link_near_duplicates(rows, representatives, union):
    @lru_cache(maxsize=128)
    def shingles(index):
        words = rows[index].exact_key.split()
        return frozenset(zip(words, words[1:], words[2:]))

    fingerprints = {}
    buckets = defaultdict(list)
    for index in representatives:
        tokens = shingles(index)
        if len(tokens) < _NEAR_MIN_SHINGLES:
            continue
        keys = sorted(
            blake2b("\0".join(trigram).encode("utf-8"), digest_size=8).digest()
            for trigram in tokens
        )[:_NEAR_FINGERPRINTS]
        fingerprints[index] = keys
        for key in keys:
            buckets[key].append(index)

    crowded = {key for key, bucket in buckets.items() if len(bucket) > _NEAR_MAX_BUCKET}
    links = []
    candidates = 0
    for left, keys in fingerprints.items():
        neighbors = {
            right for key in keys if key not in crowded for right in buckets[key] if left < right
        }
        for right in sorted(neighbors):
            a, b = shingles(left), shingles(right)
            similarity = Fraction(len(a & b), len(a | b))
            candidates += 1
            if similarity >= _NEAR_THRESHOLD:
                union(left, right)
                links.append({
                    "left": _location(rows[left]),
                    "right": _location(rows[right]),
                    "jaccard": float(similarity),
                    "decision": "link",
                })
    return {
        "eligible_texts": len(fingerprints),
        "undersized_texts": len(representatives) - len(fingerprints),
        "oversized_buckets": len(crowded),
        "candidate_pairs": candidates,
        "below_threshold_pairs": candidates - len(links),
        "linked_pairs": len(links),
        "links": links,
    }


def _location(row):
    return {key: row.origin[key] for key in ("id", "input_role", "line")}


def _allocate(rows, components, id_conflicts, label_conflicts, explicit, cfg, quarantine):
    assigned = {}
    pending = []
    official_overlap = {}
    for indices in components:
        members = [rows[index] for index in indices]
        identity = {
            "ids": sorted({row.record.id for row in members if row.record.id}),
            "original_aliases": sorted({alias for row in members for alias in row.group_keys}),
        }
        if not (identity["ids"] or identity["original_aliases"]):
            # These rejected rows have no usable identifier. Their origins distinguish components.
            identity["rejected_origins"] = sorted(
                (row.origin["input_role"], row.origin["line"], row.origin["raw_sha256"])
                for row in members
            )
        group_id = "derived:" + _digest(identity)
        official = _official(rows, indices)
        survivors = []
        for index in indices:
            row = rows[index]
            input_role = row.origin["input_role"]
            if input_role == "final_test":
                assigned[index] = (group_id, input_role)
                continue
            reason = row.rejection
            if official:
                if group_id not in official_overlap:
                    official_overlap[group_id] = [rows[member].record.id for member in official]
                reason = reason or "official_test_overlap"
            elif reason is None:
                if index in label_conflicts:
                    reason = "conflicting_labels"
                else:
                    reason = id_conflicts.get(index)
            claimed = explicit.get(row.record.id)
            if reason is None and input_role == "development" and cfg.split_ids is not None and claimed is None:
                reason = "unassigned_development_id"
            if reason is None and input_role != "development" and cfg.split_ids is not None:
                if claimed is not None and claimed != input_role:
                    raise ValueError(f"{row.record.id}: input role {input_role} conflicts with explicit split {claimed}")
                if claimed is None and input_role in cfg.split_ids:
                    reason = "unassigned_explicit_id"
            if reason is None:
                survivors.append((index, claimed if input_role == "development" else input_role))
            else:
                quarantine.append(_rejection(row, group_id, reason))

        fixed_roles = {role for _, role in survivors} - {None}
        if len(fixed_roles) > 1:
            for index, _ in survivors:
                quarantine.append(_rejection(rows[index], group_id, "group_role_overlap"))
        elif fixed_roles:
            role = next(iter(fixed_roles))
            for index, claimed in survivors:
                if claimed is None and role not in DEVELOPMENT_ROLES:
                    quarantine.append(_rejection(rows[index], group_id, "group_role_overlap"))
                else:
                    assigned[index] = (group_id, role)
        elif survivors:
            pending.append((group_id, [index for index, _ in survivors]))

    if pending:
        _allocate_ratios(assigned, pending, cfg)
    records, allocations = {}, defaultdict(list)
    for index, (group_id, role) in sorted(assigned.items()):
        record = rows[index].record
        records[index] = replace(record, group_id=group_id)
        allocations[role].append(record.id)
    return records, allocations, official_overlap


def _rejection(row, group_id, reason):
    return row.origin | {"reason": reason, "group_id": group_id}


def _allocate_ratios(assigned, pending, cfg):
    counts = Counter(role for _, role in assigned.values() if role in DEVELOPMENT_ROLES)
    total = sum(counts.values()) + sum(len(indices) for _, indices in pending)
    targets = {role: cfg.development_ratios[role] * total for role in DEVELOPMENT_ROLES}
    pending.sort(key=lambda group: (-len(group[1]), _digest((cfg.seed, group[0]))))
    for position, (group_id, indices) in enumerate(pending):
        empty = [role for role in DEVELOPMENT_ROLES if counts[role] == 0]
        options = empty if len(pending) - position == len(empty) else DEVELOPMENT_ROLES
        role = max(options, key=lambda item: targets[item] - counts[item])
        counts[role] += len(indices)
        assigned.update((index, (group_id, role)) for index in indices)


def _provenance(lineage, fixed_final_test):
    missing = {
        field: sum(not origin[field] for origin in lineage.values())
        for field in ("original_groups", "source", "license", "version")
    }
    reasons = [f"missing_{field}" for field, count in missing.items() if count]
    if not fixed_final_test:
        reasons.append("no_fixed_final_test_input")
    return {
        "status": "exploratory" if reasons else "documented",
        "reasons": reasons,
        "missing_counts": missing,
    }
