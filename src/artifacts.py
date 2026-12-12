"""Write run provenance and portable detector artifacts."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from typing import BinaryIO, TYPE_CHECKING

from configs.config import validate_config
from src.contracts import PipelineConfig

if TYPE_CHECKING:
    import torch

    from src.model import DANN_TextDetector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_MANIFEST_NAME = "run_manifest.json"
_DETECTOR_SCHEMA_VERSION = 1
_TRAINING_SCHEMA_VERSION = 1


def write_json_atomic(path: Path, payload: dict) -> None:
    """Replace a JSON file only after its complete, strict representation is written."""
    content = (json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )
    _write_atomic(path, lambda stream: stream.write(content))


def read_json(path: Path) -> dict:
    """Read a strict JSON artifact object."""
    def unique_fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"duplicate JSON fields in {path}")
        return result

    def reject_constant(value):
        raise ValueError(f"invalid JSON constant {value} in {path}")

    payload = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields,
        parse_constant=reject_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


@contextmanager
def publish_directory(path: Path):
    """Publish a complete artifact directory and reject a destination collision."""
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as staging:
        payload = Path(staging) / "payload"
        payload.mkdir()
        yield payload
        if path.exists():
            raise FileExistsError(f"artifact already exists: {path}")
        payload.rename(path)


def _write_atomic(path: Path, write: Callable[[BinaryIO], object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            write(temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_detector(path: Path, model: DANN_TextDetector) -> None:
    """Atomically save the complete detector, including frozen weights and outer heads."""
    import torch

    from src.model import describe_model

    payload = {
        "schema_version": _DETECTOR_SCHEMA_VERSION,
        "model": describe_model(model),
        "state_dict": model.state_dict(),
        "grl_alpha": model.grl.alpha if model.use_dann else None,
    }
    _write_atomic(path, lambda stream: torch.save(payload, stream))


def load_detector(path: Path) -> DANN_TextDetector:
    """Restore a detector on CPU in eval mode using only the given file."""
    import torch

    from src.model import DETECTOR_CONFIG_FIELDS, build_detector

    payload = _read_detector(path)
    description = payload.get("model")
    if not isinstance(description, dict):
        raise ValueError("detector artifact is missing model reconstruction metadata")
    config = description.get("detector_config")
    if not isinstance(config, dict):
        raise ValueError("detector artifact is missing detector_config")
    missing = set(DETECTOR_CONFIG_FIELDS) - config.keys()
    if missing:
        raise ValueError(f"detector artifact is missing configuration fields: {', '.join(sorted(missing))}")
    if config.keys() - set(DETECTOR_CONFIG_FIELDS):
        raise ValueError("detector artifact has unrecognized configuration fields")
    if not isinstance(description.get("backbone_config"), dict):
        raise ValueError("detector artifact is missing backbone_config")
    if not isinstance(payload.get("state_dict"), dict) or "grl_alpha" not in payload:
        raise ValueError("detector artifact is missing detector state")
    cfg = PipelineConfig(**config)
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        detector = build_detector(
            cfg, description["backbone_config"], initial_weights=None,
            require_complete_backbone_config=True,
        )
    _restore_detector_state(detector, payload)
    return detector.eval()


def _read_detector(path: Path) -> dict:
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema_version") != _DETECTOR_SCHEMA_VERSION:
        raise ValueError("unsupported detector artifact schema")
    return payload


def _restore_detector_state(detector: DANN_TextDetector, payload: dict) -> None:
    detector.load_state_dict(payload["state_dict"], strict=True)
    if detector.use_dann:
        detector.update_alpha(payload["grl_alpha"])


def _read_training_checkpoint(path: Path, *, mmap: bool = False) -> dict:
    import torch

    state = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=mmap)
    if (
        not isinstance(state, dict) or state.get("artifact_type") != "training"
        or state.get("schema_version") != _TRAINING_SCHEMA_VERSION
        or not isinstance(state.get("identity"), dict)
    ):
        raise ValueError("unsupported training checkpoint schema")
    return state


def restore_training(path: Path, model: torch.nn.Module, expected_identity: dict) -> dict:
    """Load an epoch-boundary state on CPU and restore its model weights strictly."""
    path = Path(path)
    state = _read_training_checkpoint(path)
    if state["identity"] != expected_identity:
        raise ValueError("training identity mismatch")
    _verify_training_best(path.parent, state["best_checkpoint"], state["best_epoch"])
    model.load_state_dict(state["model_state"], strict=True)
    return state


def _save_training(path: Path, state: dict) -> None:
    import torch

    payload = {"schema_version": _TRAINING_SCHEMA_VERSION, "artifact_type": "training", **state}
    _write_atomic(path, lambda stream: torch.save(payload, stream))


def _best_checkpoint_name(epoch: int) -> str:
    return f"best-epoch-{epoch:04d}.pt"


def _verify_training_best(run_dir: Path, identity: dict, epoch: int) -> Path:
    name = _best_checkpoint_name(epoch)
    if identity["name"] != name:
        raise ValueError("best checkpoint name does not match the selected epoch")
    path = run_dir / name
    if path.is_symlink():
        raise ValueError("best checkpoint must be a file in the run directory")
    if not path.is_file():
        raise ValueError(f"best checkpoint is missing: {path}")
    if _file_sha256(path) != identity["sha256"]:
        raise ValueError(f"best checkpoint hash mismatch: {path}")
    return path


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _training_lock(run_dir: Path):
    """Serialize writes to a run while allowing resume after a process exits."""
    return _directory_lock(run_dir, ".training.lock")


@contextmanager
def _directory_lock(run_dir: Path, filename: str):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / filename).open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"could not acquire the artifact lock for {run_dir}") from error
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(f"could not acquire the artifact lock for {run_dir}") from error
        # Closing the handle releases the lock on success, failure, and process exit.
        yield


def create_run(
    cfg: PipelineConfig, data_manifest: dict, *,
    run_dir: Path | None = None, initialization: dict | None = None,
) -> Path:
    """Create a run directory exclusively and save its provenance."""
    validate_config(cfg)
    output_root = cfg.output_root.resolve()
    config = asdict(cfg)
    config["output_root"] = str(output_root)
    config["paths"] = {role: str(path.resolve()) for role, path in cfg.paths.items()}
    identity = {
        "config": config,
        "code": _code_identity(),
        "environment": _environment_identity(),
        "data": {"manifest_sha256": _json_sha256(data_manifest)},
    }
    if initialization is not None:
        identity["initialization"] = initialization
    identity_hash = _json_sha256(identity)
    if run_dir is not None:
        run_dir = Path(run_dir).resolve()
        run_id = run_dir.name
        validate_config(replace(cfg, run_id=run_id))
        if cfg.run_id is not None and run_id != cfg.run_id:
            raise ValueError("run directory name must match the configured run_id")
    else:
        run_id = cfg.run_id or f"run-{identity_hash[:16]}"
        run_dir = output_root / run_id
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "identity_sha256": identity_hash,
        **identity,
    }

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    try:
        write_json_atomic(run_dir / RUN_MANIFEST_NAME, manifest)
    except BaseException:
        # Drop the reservation only if the directory still contains nothing.
        try:
            run_dir.rmdir()
        except OSError:
            pass
        raise
    return run_dir


def _json_sha256(payload: object) -> str:
    content = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return sha256(content.encode("utf-8")).hexdigest()


def _git(*args: str) -> bytes:
    try:
        return subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Git is required to capture the project commit and diff identity") from error


def _is_implementation_file(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in {".py", ".pyi", ".ipynb", ".sh", ".ps1", ".bat", ".toml", ".yaml", ".yml", ".ini"}:
        return True
    if suffix == ".json":
        return len(path.parts) == 1 or path.parts[0] in {".github", "configs"}
    return path.name in {".gitignore", ".gitattributes"} or path.match("requirements*.txt")


def _code_identity() -> dict:
    commit = _git("rev-parse", "HEAD").decode("ascii").strip()
    diff_args = ("diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--no-color", "--binary")
    paths = (
        "--", ".", ":(exclude,top)outputs", ":(exclude,top).venv",
        ":(exclude,top).superpowers", ":(exclude,glob)**/run_manifest.json",
    )
    staged = _git(*diff_args, "--cached", "HEAD", *paths)
    unstaged = _git(*diff_args, *paths)
    diff = sha256(sha256(staged).digest() + sha256(unstaged).digest())
    count = 0
    untracked = _git("ls-files", "--others", "--exclude-standard", "-z", *paths)
    for name in sorted(untracked.split(b"\0")):
        if not name:
            continue
        relative = Path(os.fsdecode(name))
        if not _is_implementation_file(relative):
            continue
        path = PROJECT_ROOT / relative
        if path.is_symlink():
            kind = b"link"
            digest = sha256(os.fsencode(os.readlink(path))).digest()
        else:
            kind = b"file"
            with path.open("rb") as handle:
                digest = file_digest(handle, "sha256").digest()
        diff.update(kind + sha256(name).digest() + digest)
        count += 1
    return {
        "commit": commit,
        "dirty": bool(staged or unstaged or count),
        "diff_sha256": diff.hexdigest(),
        "untracked_implementation_count": count,
    }


def read_run_manifest(run_dir: Path, *, required: bool = True) -> dict | None:
    """Read an owning run and verify its canonical provenance digest."""
    manifest_path = run_dir / RUN_MANIFEST_NAME
    if not manifest_path.is_file():
        if required or manifest_path.exists():
            raise ValueError(f"owning run manifest is missing: {manifest_path}")
        return None
    manifest = read_json(manifest_path)
    envelope = {"schema_version", "run_id", "created_at_utc", "identity_sha256"}
    identity = {key: value for key, value in manifest.items() if key not in envelope}
    required_fields = {"config", "code", "environment", "data"}
    if (
        manifest.get("schema_version") != 1 or manifest.get("run_id") != run_dir.name
        or not isinstance(manifest.get("created_at_utc"), str)
        or not required_fields <= identity.keys()
        or identity.keys() - (required_fields | {"initialization"})
        or not all(isinstance(value, dict) for value in identity.values())
        or manifest.get("identity_sha256") != _json_sha256(identity)
    ):
        raise ValueError(f"owning run manifest identity mismatch: {manifest_path}")
    return manifest


def _training_provenance(run_dir: Path, *, require_run_manifest: bool) -> dict:
    """Bind a checkpoint to its Git identity and, when present, its validated owner."""
    code = _code_identity()
    manifest = read_run_manifest(run_dir, required=require_run_manifest)
    if manifest is not None and manifest["code"] != code:
        raise ValueError(f"run manifest code identity mismatch: {run_dir / RUN_MANIFEST_NAME}")
    return {
        "code": code,
        "run_manifest_sha256": _json_sha256(manifest) if manifest is not None else None,
    }


def _environment_identity() -> dict:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "packages": {
            name: distribution.version
            for distribution in distributions()
            if (name := distribution.metadata.get("Name"))
        },
    }
