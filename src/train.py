"""Train and select detectors on the designated training and validation splits."""

from dataclasses import asdict
from hashlib import sha256
import logging
import math
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import f1_score

from configs.config import config_snapshot, validate_config
from src.artifacts import (
    _best_checkpoint_name, _environment_identity, _file_sha256, _json_sha256,
    _read_detector, _restore_detector_state, _save_training, _training_lock, _training_provenance,
    read_run_manifest, restore_training, save_detector,
    read_json, write_json_atomic,
)
from src.contracts import DANN_UNAVAILABLE, PipelineConfig, PreparedData, TrainingResult
from src.data import training_rows
from src.dataset import TextDetectionDataset, make_loader, tokenizer_sha256
from src.model import describe_model
from src.weighting import loss_weight_ledger

logger = logging.getLogger(__name__)
_AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def fit(
    model: torch.nn.Module, data: PreparedData, cfg: PipelineConfig, run_dir: Path,
    resume_from: Path | None = None, *, tokenizer: object, require_run_manifest: bool = False,
) -> TrainingResult:
    """Train and select a detector using the supplied tokenizer.

    Supply a built-in fast Transformers tokenizer or a custom tokenizer whose
    training_fingerprint() returns a stable string describing its encoding and padding.
    Managed runs require prepared rows that match the owning run's data and configuration.
    For an initialized run, the tokenizer must match the recorded initialization.
    """
    validate_config(cfg)
    description = describe_model(model)
    if cfg.use_dann or description["detector_config"]["use_dann"]:
        raise ValueError(DANN_UNAVAILABLE)
    if cfg.baseline_kind is not None:
        raise ValueError("fit trains the encoder head; use fit_baseline for a baseline_kind")
    config = config_snapshot(cfg)
    config["lora_target_modules"] = tuple(cfg.lora_target_modules)
    for key, value in description["detector_config"].items():
        if config[key] != value:
            raise ValueError(f"model and training configuration differ on {key}")

    device, precision = _training_precision(cfg.precision)
    logger.info("Training device=%s precision=%s validation_precision=fp32", device, precision)
    run_dir = Path(run_dir).resolve()
    last_checkpoint = run_dir / "last.pt"
    if resume_from is not None and Path(resume_from).resolve() != last_checkpoint:
        raise ValueError("resume_from must be the run directory's last.pt")

    with _training_lock(run_dir):
        owner = read_run_manifest(run_dir, required=require_run_manifest)
        managed = owner is not None and (require_run_manifest or "initialization" in owner)
        if managed and resume_from is not None and (run_dir / "model").exists():
            raise ValueError("the owning run already published its frozen model bundle")
        if resume_from is None and last_checkpoint.exists():
            raise FileExistsError(f"training checkpoint already exists: {last_checkpoint}")
        records = training_rows(data, configs=(cfg,) if managed else ())
        identity = _training_identity(
            config, data, records, description, tokenizer, device, precision,
        )
        if managed:
            if owner["data"] != {"manifest_sha256": identity["data"]["manifest_sha256"]}:
                raise ValueError("owning run data identity mismatch")
            if _json_sha256(owner["config"]) != identity["config_sha256"]:
                raise ValueError("owning run configuration differs from the training configuration")
            initialization = owner.get("initialization")
            if (
                initialization is not None
                and identity["tokenizer_sha256"] != initialization.get("tokenizer_sha256")
            ):
                raise ValueError("training tokenizer does not match the owning run initialization")
        identity.update(_training_provenance(run_dir, owner))
        return _fit_run(
            model, records, cfg, run_dir, last_checkpoint, resume_from is not None,
            tokenizer, device, precision, identity,
        )


def _fit_run(
    model, records, cfg, run_dir, last_checkpoint, resume, tokenizer, device, precision, identity,
):
    generators = {
        "train": torch.Generator().manual_seed(cfg.seed),
        "validation": torch.Generator().manual_seed(cfg.seed + 1),
    }
    weights, ledger = loss_weight_ledger(records["train"], cfg.loss_weighting)
    ledger_hash = _json_sha256(ledger)
    identity = identity | {"loss_weighting_sha256": ledger_hash}
    ledger_path = run_dir / "loss_weighting.json"
    if ledger_path.exists():
        if read_json(ledger_path) != ledger:
            raise ValueError("training identity mismatch: loss-weight ledger mismatch")
    elif resume:
        raise ValueError("resume requires the original loss-weight ledger")
    else:
        write_json_atomic(ledger_path, ledger)
    loaders = {
        role: make_loader(
            TextDetectionDataset(
                rows, tokenizer, cfg.max_len,
                loss_weights=weights if role == "train" else None,
                include_record_ids=role == "train",
            ), tokenizer,
            batch_size=cfg.batch_size, shuffle=role == "train", num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory, generator=generators[role],
        )
        for role, rows in records.items()
    }
    model.to(device=device, dtype=torch.float32)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    planned_updates = cfg.epochs * math.ceil(len(loaders["train"]) / cfg.accum_steps)
    warmup_updates = int(planned_updates * cfg.warmup_ratio)

    def lr_multiplier(update):
        if update < warmup_updates:
            return update / warmup_updates
        return max(0.0, (planned_updates - update) / (planned_updates - warmup_updates))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg.grad_scaler_init_scale) if precision == "fp16" else None
    epoch, global_step, patience_counter = 0, 0, 0
    best_metric, best_epoch, best_identity = None, None, None
    traces = []
    initial_model_hash = None
    if resume:
        saved = restore_training(last_checkpoint, model, identity)
        epoch = saved["epoch"]
        global_step = saved["global_step"]
        patience_counter = saved["patience_counter"]
        best_metric = saved["best_metric"]
        best_epoch = saved["best_epoch"]
        best_identity = saved["best_checkpoint"]
        traces = saved["training_traces"]
        initial_model_hash = saved["initial_model_sha256"]
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        if scaler is not None:
            scaler.load_state_dict(saved["scaler_state"])
        for role, generator in generators.items():
            generator.set_state(saved["sampler_states"][role])
        _restore_rng_states(saved["rng_states"])
        del saved  # Release the checkpoint's CPU tensors before training the next epoch.
    else:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        initial_model_hash = _state_dict_sha256(model.state_dict())

    while epoch < cfg.epochs and (patience_counter == 0 or patience_counter < cfg.patience):
        epoch += 1
        trace = {"epoch": epoch}
        train_loss, updates = _train_epoch(
            model, loaders["train"], optimizer, scheduler, scaler, parameters, cfg, device, precision,
            trace=trace,
        )
        global_step += updates
        traces.append(trace)
        validation_loss, validation_f1 = _validation_epoch(model, loaders["validation"], device)
        logger.info(
            "Epoch %d updates=%d/%d train_loss=%.6f validation_loss=%.6f validation_macro_f1=%.6f",
            epoch, global_step, planned_updates, train_loss, validation_loss, validation_f1,
        )
        if best_metric is None or validation_f1 > best_metric:
            best_metric, best_epoch, patience_counter = validation_f1, epoch, 0
            best_path = run_dir / _best_checkpoint_name(epoch)
            save_detector(best_path, model)
            best_identity = {"name": best_path.name, "sha256": _file_sha256(best_path)}
        else:
            patience_counter += 1

        # An improved best gets a new name before last is atomically replaced. A failed
        # write leaves the previous last file and its selected weights usable together.
        _save_training(last_checkpoint, {
            "identity": identity,
            "epoch": epoch,
            "global_step": global_step,
            "planned_updates": planned_updates,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "rng_states": _rng_states(device),
            "sampler_states": {role: generator.get_state() for role, generator in generators.items()},
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "best_checkpoint": best_identity,
            "patience_counter": patience_counter,
            "metrics": {
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_macro_f1": validation_f1,
            },
            "training_traces": traces,
            "initial_model_sha256": initial_model_hash,
        })

    best_path = run_dir / best_identity["name"]
    _restore_detector_state(model, _read_detector(best_path))
    model.eval()
    return TrainingResult(run_dir, best_path, last_checkpoint, best_epoch, best_metric)


def _train_epoch(model, loader, optimizer, scheduler, scaler, parameters, cfg, device, precision, *, trace=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    samples = window_samples = updates = 0
    loss_sum = 0.0
    batch_digest = sha256()
    update_trace = []

    def update(sample_count):
        lr_before = optimizer.param_groups[0]["lr"]
        scale_before = scaler.get_scale() if scaler is not None else None
        updated = _optimizer_update(optimizer, scheduler, scaler, parameters, sample_count, cfg.max_grad_norm)
        if trace is not None:
            update_trace.append({"samples": sample_count, "successful": updated,
                                 "lr_before": lr_before, "lr_after": optimizer.param_groups[0]["lr"],
                                 "scale_before": scale_before, "scale_after": scaler.get_scale() if scaler is not None else None})
        return updated

    for batch_index, batch in enumerate(loader, start=1):
        if cfg.loss_weighting != "natural" and "loss_weight" not in batch:
            raise ValueError("weighted training requires loss_weight on every batch")
        if trace is not None:
            if "record_id" not in batch:
                raise ValueError("training trace requires record IDs")
            batch_digest.update(bytes.fromhex(_json_sha256(batch["record_id"])))
        with torch.autocast(
            device_type=device.type, dtype=_AMP_DTYPES.get(precision), enabled=precision != "fp32",
        ):
            loss, _, labels = _classification_batch(model, batch, device, weighted=True)
        loss_sum += _finite_loss(loss, "training")
        samples += labels.numel()
        window_samples += labels.numel()
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        if batch_index % cfg.accum_steps == 0:
            updated = update(window_samples)
            updates += int(updated)
            window_samples = 0
    if not samples:
        raise ValueError("training loader is empty")
    if window_samples:
        updated = update(window_samples)
        updates += int(updated)
    if trace is not None:
        trace.update({"batch_sequence_sha256": batch_digest.hexdigest(), "samples": samples,
                      "microbatches": len(loader), "attempted_updates": len(update_trace),
                      "successful_updates": updates, "skipped_updates": len(update_trace) - updates,
                      "updates": update_trace})
    return loss_sum / samples, updates


def _optimizer_update(optimizer, scheduler, scaler, parameters, sample_count, max_grad_norm):
    if scaler is not None:
        scale_before = _usable_grad_scale(scaler)
        scaler.unscale_(optimizer)
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(sample_count)
    torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=scaler is None)
    if scaler is None:
        optimizer.step()
        updated = True
    else:
        scaler.step(optimizer)
        scaler.update()
        updated = _usable_grad_scale(scaler) >= scale_before
    if updated:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return updated


def _usable_grad_scale(scaler):
    scale = scaler.get_scale()
    if not math.isfinite(scale) or scale <= 0:
        raise FloatingPointError("gradient scale must be positive and finite")
    return scale


@torch.no_grad()
def _validation_epoch(model, loader, device):
    model.eval()
    labels, predictions = [], []
    loss_sum = 0.0
    with torch.autocast(device_type=device.type, enabled=False):
        for batch in loader:
            loss, logits, targets = _classification_batch(model, batch, device)
            loss_sum += _finite_loss(loss, "validation")
            labels.extend(targets.cpu().tolist())
            predictions.extend((logits.softmax(dim=-1)[:, 1] >= 0.5).cpu().tolist())
    if not labels:
        raise ValueError("validation loader is empty")
    macro_f1 = f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)
    return loss_sum / len(labels), float(macro_f1)


def _classification_batch(model, batch, device, *, weighted=False):
    labels = batch["labels_class"].to(device)
    logits, _ = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
    logits = logits.float()
    if weighted and "loss_weight" in batch:
        weights = batch["loss_weight"].to(device=device, dtype=torch.float32)
        if weights.shape != labels.shape or not torch.isfinite(weights).all() or not (weights > 0).all():
            raise ValueError("loss weights must match labels and be positive/finite")
        loss = (torch.nn.functional.cross_entropy(logits, labels, reduction="none") * weights).sum()
    else:
        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
    return loss, logits, labels


def _state_dict_sha256(state):
    digest = sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(bytes.fromhex(_json_sha256({"name": name, "dtype": str(value.dtype), "shape": list(value.shape)})))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _finite_loss(loss, role):
    value = loss.item()
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {role} loss")
    return value


def _training_precision(requested):
    if not torch.cuda.is_available():
        if requested not in ("auto", "fp32"):
            raise ValueError(f"{requested} training requires CUDA")
        return torch.device("cpu"), "fp32"
    device = torch.device("cuda", torch.cuda.current_device())
    if requested in ("auto", "bf16"):
        bf16_supported = torch.cuda.is_bf16_supported(including_emulation=False)
        if requested == "bf16" and not bf16_supported:
            raise ValueError("bf16 training requires native CUDA bf16 support")
        return device, "bf16" if bf16_supported else "fp16"
    return device, requested


def _training_identity(config, data, records, description, tokenizer, device, precision):
    selected_rows = {}
    for role, rows in records.items():
        digest = sha256()
        for row in rows:
            digest.update(bytes.fromhex(_json_sha256(asdict(row))))
        selected_rows[role] = digest.hexdigest()

    runtime = {
        "device": str(device),
        "precision": precision,
        "validation_precision": "fp32",
        "torch_threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }
    if device.type == "cuda":
        runtime["cuda"] = {
            "version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "devices": [
                {
                    "name": torch.cuda.get_device_name(index),
                    "capability": torch.cuda.get_device_capability(index),
                    "total_memory": torch.cuda.get_device_properties(index).total_memory,
                }
                for index in range(torch.cuda.device_count())
            ],
        }
    return {
        "config_sha256": _json_sha256(config),
        "data": {
            "manifest_sha256": _json_sha256(data.manifest),
            "split_ids_sha256": _json_sha256(data.split_ids),
            "selected_rows_sha256": selected_rows,
        },
        "model_sha256": _json_sha256(description),
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "environment": _environment_identity(),
        "runtime": runtime,
    }


def _rng_states(device):
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def _restore_rng_states(state):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
