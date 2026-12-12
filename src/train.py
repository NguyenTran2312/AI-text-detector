"""Train and select detectors on the designated training and validation splits."""

from dataclasses import asdict
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, roc_curve
from torch.amp import autocast
from transformers import PreTrainedTokenizerFast

from configs.config import CFG, validate_config
from src.artifacts import (
    _best_checkpoint_name, _environment_identity, _file_sha256, _json_sha256,
    _read_detector, _restore_detector_state, _save_training, _training_code_identity, _training_lock,
    restore_training, save_detector,
)
from src.contracts import PipelineConfig, PreparedData, TrainingResult
from src.data import get_split
from src.dataset import TextDetectionDataset, make_loader
from src.model import compute_lambda, describe_model

logger = logging.getLogger(__name__)
_AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def fit(
    model: torch.nn.Module, data: PreparedData, cfg: PipelineConfig, run_dir: Path,
    resume_from: Path | None = None, *, tokenizer: object,
) -> TrainingResult:
    """Train and select a detector using the supplied tokenizer.

    Supply a built-in fast Transformers tokenizer or a custom tokenizer whose
    training_fingerprint() returns a stable string describing its encoding and padding.
    """
    validate_config(cfg)
    description = describe_model(model)
    if cfg.use_dann or description["detector_config"]["use_dann"]:
        raise ValueError("DANN is unavailable in fit until the adaptation experiment is implemented")
    config = asdict(cfg)
    config["lora_target_modules"] = tuple(cfg.lora_target_modules)
    for key, value in description["detector_config"].items():
        if config[key] != value:
            raise ValueError(f"model and training configuration differ on {key}")

    records = {role: get_split(data, role) for role in ("train", "validation")}
    for role, rows in records.items():
        if not rows:
            raise ValueError(f"{role} split is empty")
        if any(type(row.label) is not int or row.label not in (0, 1) for row in rows):
            raise ValueError(f"{role} split requires binary labels")
    if set(data.split_ids["train"]) & set(data.split_ids["validation"]):
        raise ValueError("train and validation splits overlap")

    device, precision = _training_precision(cfg.precision)
    logger.info("Training device=%s precision=%s validation_precision=fp32", device, precision)
    run_dir = Path(run_dir).resolve()
    last_checkpoint = run_dir / "last.pt"
    if resume_from is not None and Path(resume_from).resolve() != last_checkpoint:
        raise ValueError("resume_from must be the run directory's last.pt")

    with _training_lock(run_dir):
        if resume_from is None and last_checkpoint.exists():
            raise FileExistsError(f"training checkpoint already exists: {last_checkpoint}")
        identity = _training_identity(
            config, data, records, description, tokenizer, device, precision,
        )
        identity["code"] = _training_code_identity(run_dir)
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
    loaders = {
        role: make_loader(
            TextDetectionDataset(rows, tokenizer, cfg.max_len), tokenizer,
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
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    epoch, global_step, patience_counter = 0, 0, 0
    best_metric, best_epoch, best_identity = None, None, None
    if resume:
        saved = restore_training(last_checkpoint, model, identity)
        epoch = saved["epoch"]
        global_step = saved["global_step"]
        patience_counter = saved["patience_counter"]
        best_metric = saved["best_metric"]
        best_epoch = saved["best_epoch"]
        best_identity = saved["best_checkpoint"]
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

    while epoch < cfg.epochs and (patience_counter == 0 or patience_counter < cfg.patience):
        epoch += 1
        train_loss, updates = _train_epoch(
            model, loaders["train"], optimizer, scheduler, scaler, parameters, cfg, device, precision,
        )
        global_step += updates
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
        })

    best_path = run_dir / best_identity["name"]
    _restore_detector_state(model, _read_detector(best_path))
    model.eval()
    return TrainingResult(run_dir, best_path, last_checkpoint, best_epoch, best_metric)


def _train_epoch(model, loader, optimizer, scheduler, scaler, parameters, cfg, device, precision):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    samples = window_samples = updates = 0
    loss_sum = 0.0
    for batch_index, batch in enumerate(loader, start=1):
        with torch.autocast(
            device_type=device.type, dtype=_AMP_DTYPES.get(precision), enabled=precision != "fp32",
        ):
            loss, _, labels = _classification_batch(model, batch, device)
        loss_sum += _finite_loss(loss, "training")
        samples += labels.numel()
        window_samples += labels.numel()
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        if batch_index % cfg.accum_steps == 0:
            updated = _optimizer_update(
                optimizer, scheduler, scaler, parameters, window_samples, cfg.max_grad_norm,
            )
            updates += int(updated)
            window_samples = 0
    if not samples:
        raise ValueError("training loader is empty")
    if window_samples:
        updated = _optimizer_update(
            optimizer, scheduler, scaler, parameters, window_samples, cfg.max_grad_norm,
        )
        updates += int(updated)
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


def _classification_batch(model, batch, device):
    labels = batch["labels_class"].to(device)
    logits, _ = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
    logits = logits.float()
    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
    return loss, logits, labels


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
    config["output_root"] = str(config["output_root"].resolve())
    config["paths"] = {role: str(path.resolve()) for role, path in config["paths"].items()}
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
        "tokenizer_sha256": _tokenizer_sha256(tokenizer),
        "environment": _environment_identity(),
        "runtime": runtime,
    }


def _tokenizer_sha256(tokenizer):
    kind = type(tokenizer)
    settings = {"type": f"{kind.__module__}.{kind.__qualname__}"}
    fingerprint = getattr(tokenizer, "training_fingerprint", None)
    if callable(fingerprint):
        value = fingerprint()
        if not isinstance(value, str) or not value.strip():
            raise ValueError("tokenizer training_fingerprint() must return a nonempty string")
        return _json_sha256(settings | {"fingerprint": value})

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


# Transitional ablation helpers. The supported pipeline uses fit.
def ckpt_path(run_id: str, tag: str) -> str:
    from configs.config import CFG
    
    # Lấy tên ngắn của model, ví dụ: "microsoft/deberta-v3-base" -> "deberta-v3-base"
    model_slug = CFG.MODEL_NAME.split("/")[-1]
    
    # Tạo thư mục con riêng cho từng model nếu chưa tồn tại
    model_ckpt_dir = os.path.join(CFG.CKPT_DIR, model_slug)
    os.makedirs(model_ckpt_dir, exist_ok=True)
    
    # Trả về đường dẫn hoàn chỉnh nằm trong thư mục của model đó
    return os.path.join(model_ckpt_dir, f"{run_id}_{tag}.pt")

def save_checkpoint(model, optimizer, scheduler, epoch: int, val_f1: float, run_id: str, tag: str = "best"):
    path = ckpt_path(run_id, tag)
    torch.save({
        "epoch":       epoch,
        "val_f1":      val_f1,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "sched_state": scheduler.state_dict(),
    }, path)
    print(f"  [CKPT] Saved {os.path.basename(path)} — epoch={epoch+1}, val_F1={val_f1:.4f}")

def load_checkpoint(path: str, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer  and "optim_state" in ckpt: optimizer.load_state_dict(ckpt["optim_state"])
    if scheduler  and "sched_state" in ckpt: scheduler.load_state_dict(ckpt["sched_state"])
    print(f"  [CKPT] Loaded {os.path.basename(path)} — epoch={ckpt.get('epoch',0)+1}, val_F1={ckpt.get('val_f1',0):.4f}")
    return ckpt.get("epoch", 0), ckpt.get("val_f1", 0.0)

def run_already_done(run_id: str) -> bool:
    return os.path.exists(ckpt_path(run_id, "final"))

# ── Train one epoch ───────────────────────────────────────────────────────────
def train_one_epoch(model, source_loader, target_loader, optimizer, scheduler, scaler,
                    epoch: int, total_epochs: int, global_step: int, use_dann: bool,
                    device):
    import wandb

    model.train()
    ce_class  = nn.CrossEntropyLoss()
    ce_domain = nn.CrossEntropyLoss()

    total_loss = total_class_loss = total_domain_loss = 0.0
    all_preds, all_labels = [], []

    if target_loader is not None:
        len_dl      = min(len(source_loader), len(target_loader))
        target_iter = iter(target_loader)
    else:
        len_dl      = len(source_loader)
        target_iter = None

    source_iter = iter(source_loader)
    optimizer.zero_grad()

    for step in range(len_dl):
        src = next(source_iter)
        lambda_ = compute_lambda(epoch, step, len_dl, total_epochs) if use_dann else 0.0
        model.update_alpha(lambda_)

        src_ids  = src["input_ids"].to(device)
        src_mask = src["attention_mask"].to(device)
        src_cls  = src["labels_class"].to(device)
        src_dom  = src["labels_domain"].to(device)

        # [ĐÃ SỬA LỖI] device_type=device.type để lấy String
        with autocast(device_type=device.type, dtype=torch.bfloat16):
            src_class_logits, src_domain_logits = model(src_ids, src_mask)
            loss_class = ce_class(src_class_logits, src_cls)
            loss       = loss_class
            loss_domain_val = 0.0

            if use_dann and src_domain_logits is not None:
                loss_domain_src = ce_domain(src_domain_logits, src_dom)
                if target_iter is not None:
                    tgt = next(target_iter)
                    tgt_ids  = tgt["input_ids"].to(device)
                    tgt_mask = tgt["attention_mask"].to(device)
                    tgt_dom  = tgt["labels_domain"].to(device)
                    _, tgt_domain_logits = model(tgt_ids, tgt_mask)
                    loss_domain = (loss_domain_src + ce_domain(tgt_domain_logits, tgt_dom)) / 2.0
                else:
                    loss_domain = loss_domain_src
                
                loss = loss_class + lambda_ * loss_domain
                loss_domain_val = loss_domain.item()

        scaler.scale(loss / CFG.ACCUM_STEPS).backward()

        total_loss        += loss.item()
        total_class_loss  += loss_class.item()
        total_domain_loss += loss_domain_val
        
        all_preds.extend(src_class_logits.argmax(-1).detach().float().cpu().numpy())
        all_labels.extend(src_cls.cpu().numpy())

        if (step + 1) % CFG.ACCUM_STEPS == 0 or (step + 1) == len_dl:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
            
            scaler.step(optimizer)
            scaler.update()
            
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            if global_step % CFG.LOG_EVERY_N_STEPS == 0:
                wandb.log({
                    "step/loss_total"  : total_loss  / (step + 1),
                    "step/loss_class"  : total_class_loss  / (step + 1),
                    "step/loss_domain" : total_domain_loss / (step + 1),
                    "step/lr"          : scheduler.get_last_lr()[0],
                    "step/grl_alpha"   : lambda_,
                }, step=global_step)
            global_step += 1

    train_f1  = f1_score(all_labels, all_preds, average="macro")
    train_acc = accuracy_score(all_labels, all_preds)
    return (total_loss / len_dl, total_class_loss / len_dl, total_domain_loss / len_dl, train_f1, train_acc, global_step)

# ── Evaluate ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ce = nn.CrossEntropyLoss()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0

    for batch in loader:
        ids    = batch["input_ids"].to(device)
        mask   = batch["attention_mask"].to(device)
        labels = batch["labels_class"].to(device)

        # [ĐÃ SỬA LỖI] device_type=device.type để lấy String
        with autocast(device_type=device.type, dtype=torch.bfloat16):
            class_logits, _ = model(ids, mask)
            total_loss += ce(class_logits, labels).item()

        probs = torch.softmax(class_logits, -1)[:, 1].float().cpu().numpy()
        preds = class_logits.argmax(-1).float().cpu().numpy()
        
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    f1  = f1_score(all_labels, all_preds, average="macro")
    acc = accuracy_score(all_labels, all_preds)
    return f1, acc, total_loss / len(loader), np.array(all_probs), np.array(all_labels)

# ── FPR / Threshold helpers ───────────────────────────────────────────────────
def compute_fpr_at_tpr(probs, labels, target_tpr: float = 0.95):
    fpr_arr, tpr_arr, thresholds = roc_curve(labels, probs, pos_label=1)
    idx = np.argmin(np.abs(tpr_arr - target_tpr))
    return float(fpr_arr[idx]), float(thresholds[idx])

def find_optimal_threshold(probs, labels, target_fpr: float = 0.05):
    fpr_arr, tpr_arr, thresholds = roc_curve(labels, probs, pos_label=1)
    mask = fpr_arr <= target_fpr
    if not mask.any(): return float(thresholds[0]), float(fpr_arr[0])
    best_idx = np.argmax(tpr_arr[mask])
    return float(thresholds[mask][best_idx]), float(fpr_arr[mask][best_idx])

# ── Generate submission ───────────────────────────────────────────────────────
@torch.no_grad()
def generate_submission(model, submit_loader, submit_ds, threshold: float, run_id: str, device) -> pd.DataFrame:
    model.eval()
    all_preds = []
    for batch in submit_loader:
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        
        # [ĐÃ SỬA LỖI] device_type=device.type để lấy String
        with autocast(device_type=device.type, dtype=torch.bfloat16):
            class_logits, _ = model(ids, mask)
            
        probs = torch.softmax(class_logits, -1)[:, 1].float().cpu().numpy()
        all_preds.extend((probs >= threshold).astype(int))

    df_sub = pd.DataFrame({"id": submit_ds.ids, "label": all_preds})
    out_path = os.path.join(CFG.SUB_DIR, f"submission_{run_id}.csv")
    df_sub.to_csv(out_path, index=False)
    print(f"  [SUB] {out_path} — {len(all_preds)} predictions, threshold={threshold:.4f}")
    return df_sub
