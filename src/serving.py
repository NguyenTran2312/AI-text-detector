"""Cached local CUDA FP32 inference for an immutable GPU deployment package."""
from dataclasses import dataclass
import math
from threading import Lock

from src.artifacts import load_detector
from src.contracts import Record
from src.inference import DETECTOR, TOKENIZER, _local_tokenizer, _require_exportable_tokenizer, _require_scoring_records, token_batches
from src.serving_bundle import load_gpu_package, runtime_dependencies, serving_code_hashes


@dataclass(frozen=True)
class Prediction:
    id: str
    score: float
    prediction: int
    threshold: float | None
    input_tokens: int
    processed_tokens: int
    truncated: bool
    artifact_id: str
    model_hash: str


def _load_resources(package):
    import torch
    if runtime_dependencies() != package.manifest["dependencies"]:
        raise RuntimeError("inference dependency versions differ from the sealed package")
    if serving_code_hashes() != package.manifest["code_hashes"]:
        raise RuntimeError("inference code differs from the sealed package; re-verify and export a new package")
    if not torch.cuda.is_available():
        raise RuntimeError("this package requires CUDA; CPU fallback is not permitted")
    torch.set_float32_matmul_precision("highest")
    tokenizer = _local_tokenizer(package.model_root / TOKENIZER)
    _require_exportable_tokenizer(tokenizer)
    detector = load_detector(package.model_root / DETECTOR).float().to("cuda:0").eval().requires_grad_(False)
    return tokenizer, _CudaScorer(detector)


class _CudaScorer:
    def __init__(self, detector):
        self.detector = detector

    def __call__(self, batch):
        import torch
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("global FP32 matmul policy changed after startup")
        if self.detector.training:
            raise RuntimeError("serving detector must remain in eval mode")
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            logits, _ = self.detector(batch["input_ids"].to("cuda:0"), batch["attention_mask"].to("cuda:0"))
            return torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()


class FrozenGpuDetector:
    """Load once, serialize inference calls, and never fit, recalibrate, or reload per request."""
    def __init__(self, package_path):
        self.package = load_gpu_package(package_path)
        self._tokenizer, self._score_batch = _load_resources(self.package)
        self._lock = Lock()

    def predict(self, text: str):
        return self.predict_records((Record("request", text, None, "request"),))[0]

    def predict_records(self, records: tuple[Record, ...]):
        records = tuple(records)
        _require_scoring_records(records)
        if not records:
            return ()
        policy = self.package.manifest["runtime"]
        with self._lock:
            lengths = [len(self._tokenizer.encode(row.text, add_special_tokens=True, truncation=False, verbose=False)) for row in records]
            values = []
            for batch in token_batches(records, self._tokenizer, policy["max_len"], policy["batch_size"]):
                values.extend(self._score_batch(batch))
        if len(values) != len(records) or any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise FloatingPointError("invalid GPU inference scores")
        rule = self.package.threshold
        return tuple(Prediction(
            row.id, float(value), int(value >= rule.value) if rule.mode == "threshold" else 0,
            rule.value, size, min(size, policy["max_len"]), size > policy["max_len"],
            self.package.manifest["artifact_id"], self.package.manifest["model_hash"],
        ) for row, value, size in zip(records, values, lengths, strict=True))
