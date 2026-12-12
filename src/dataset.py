"""Tokenization and batching for records whose split roles are already assigned."""

from collections.abc import Sequence
import json
import math

import torch
from torch.utils.data import DataLoader, Dataset

from src.artifacts import _json_sha256
from src.contracts import Record


class _TokenizedRecords(Dataset):
    def __init__(self, records: Sequence[Record], tokenizer, max_len: int):
        self._rows = tuple(records)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self._rows)

    def _value(self, index, field):
        return getattr(self._rows[index], field, None)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self._value(index, "text"),
            add_special_tokens=True,
            max_length=self.max_len,
            truncation=True,
            padding=False,
        )
        return {key: encoded[key] for key in ("input_ids", "attention_mask")}


class TextDetectionDataset(_TokenizedRecords):
    def __init__(
        self, records: Sequence[Record], tokenizer, max_len: int,
        *, domain_label: int | None = None, include_class_labels: bool = True,
        loss_weights: Sequence[float] | None = None, include_record_ids: bool = False,
    ):
        super().__init__(records, tokenizer, max_len)
        self.domain_label = domain_label
        self.include_class_labels = include_class_labels
        self.loss_weights = None if loss_weights is None else tuple(loss_weights)
        self.include_record_ids = include_record_ids
        if self.loss_weights is not None and (
            len(self.loss_weights) != len(self._rows)
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in self.loss_weights)
        ):
            raise ValueError("loss_weights must be positive finite values matching the record count")

    def __getitem__(self, index):
        features = super().__getitem__(index)
        label = self._value(index, "label")
        if self.include_class_labels and label is not None:
            features["labels_class"] = int(label)
        domain = self.domain_label
        if domain is None:
            domain = self._value(index, "domain_id")
        if domain is not None:
            features["labels_domain"] = int(domain)
        if self.loss_weights is not None:
            features["loss_weight"] = float(self.loss_weights[index])
        if self.include_record_ids:
            features["record_id"] = self._value(index, "id")
        return features


class InferenceDataset(_TokenizedRecords):
    def __init__(self, records: Sequence[Record], tokenizer, max_len: int):
        super().__init__(records, tokenizer, max_len)
        self.ids = tuple(self._value(index, "id") for index in range(len(self)))


class MultiTaskDataCollator:
    def __init__(self, tokenizer, pad_to_multiple_of: int | None = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        label_keys = ("labels_class", "labels_domain")
        metadata_keys = label_keys + ("loss_weight", "record_id")
        tokens = [{key: value for key, value in row.items() if key not in metadata_keys} for row in features]
        batch = self.tokenizer.pad(
            tokens, padding=True, pad_to_multiple_of=self.pad_to_multiple_of, return_tensors="pt"
        )
        for key in label_keys:
            if any(key in row for row in features):
                if not all(key in row for row in features):
                    raise ValueError(f"batch has incomplete {key}")
                batch[key] = torch.tensor([row[key] for row in features], dtype=torch.long)
        if any("loss_weight" in row for row in features):
            if not all("loss_weight" in row for row in features):
                raise ValueError("batch has incomplete loss_weight")
            weights = torch.tensor([row["loss_weight"] for row in features], dtype=torch.float32)
            if weights.ndim != 1 or not torch.isfinite(weights).all() or not (weights > 0).all():
                raise ValueError("loss_weight must contain positive finite scalars")
            batch["loss_weight"] = weights
        if any("record_id" in row for row in features):
            if not all(isinstance(row.get("record_id"), str) and row["record_id"].strip() for row in features):
                raise ValueError("batch has incomplete record_id")
            batch["record_id"] = [row["record_id"] for row in features]
        return batch


def make_loader(
    dataset,
    tokenizer,
    *,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    generator: torch.Generator | None = None,
    pad_to_multiple_of: int | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        collate_fn=MultiTaskDataCollator(tokenizer, pad_to_multiple_of),
    )


def tokenizer_sha256(tokenizer):
    """Fingerprint the tokenizer behavior used for encoding and padding."""
    kind = type(tokenizer)
    settings = {"type": f"{kind.__module__}.{kind.__qualname__}"}
    fingerprint = getattr(tokenizer, "training_fingerprint", None)
    if callable(fingerprint):
        value = fingerprint()
        if not isinstance(value, str) or not value.strip():
            raise ValueError("tokenizer training_fingerprint() must return a nonempty string")
        return _json_sha256(settings | {"fingerprint": value})

    from transformers import PreTrainedTokenizerFast

    if not isinstance(tokenizer, PreTrainedTokenizerFast) or not kind.__module__.startswith(
        "transformers."
    ):
        raise TypeError("custom tokenizers must implement training_fingerprint()")

    specification = json.loads(tokenizer.backend_tokenizer.to_str())
    # Calls set backend truncation and padding dynamically. Loader options govern both.
    specification.pop("truncation", None)
    specification.pop("padding", None)
    settings.update({
        name: getattr(tokenizer, name, None)
        for name in (
            "padding_side", "truncation_side", "all_special_ids", "pad_token_id",
            "pad_token_type_id", "model_input_names", "split_special_tokens",
            "special_tokens_map", "add_prefix_space", "add_bos_token", "add_eos_token",
        )
    })
    settings["backend"] = specification
    return _json_sha256(settings)
