"""Tokenization and batching for records whose split roles are already assigned."""

from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from src.contracts import Record


class _TokenizedRecords(Dataset):
    def __init__(self, records: Sequence[Record], tokenizer, max_len: int):
        # Transitional adapter for the legacy DataFrame callers in CLI, ablation, and reports.
        self._rows = tuple(records.to_dict("records") if hasattr(records, "columns") else records)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self._rows)

    def _value(self, index, field):
        row = self._rows[index]
        return row.get(field) if isinstance(row, dict) else getattr(row, field, None)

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
    ):
        super().__init__(records, tokenizer, max_len)
        self.domain_label = domain_label
        self.include_class_labels = include_class_labels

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
        tokens = [{key: value for key, value in row.items() if key not in label_keys} for row in features]
        batch = self.tokenizer.pad(
            tokens, padding=True, pad_to_multiple_of=self.pad_to_multiple_of, return_tensors="pt"
        )
        for key in label_keys:
            if any(key in row for row in features):
                if not all(key in row for row in features):
                    raise ValueError(f"batch has incomplete {key}")
                batch[key] = torch.tensor([row[key] for row in features], dtype=torch.long)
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


def make_loaders(
    train_ds, val_ds, target_ds, dev_ds, test_ds, submit_ds, tokenizer, use_dev_x15: bool,
    *, batch_size: int = 128, num_workers: int = 0, pin_memory: bool = False,
):
    """Compatibility entry point for the legacy ablation callers."""
    loader_options = {"num_workers": num_workers, "pin_memory": pin_memory, "pad_to_multiple_of": 8}
    train = make_loader(train_ds, tokenizer, batch_size=batch_size, shuffle=True, **loader_options)
    target = None
    if use_dev_x15:
        target = make_loader(target_ds, tokenizer, batch_size=batch_size, shuffle=True, **loader_options)
    validation, dev, test, submission = (
        make_loader(dataset, tokenizer, batch_size=batch_size * 2, **loader_options)
        for dataset in (val_ds, dev_ds, test_ds, submit_ds)
    )
    return train, validation, target, dev, test, submission
