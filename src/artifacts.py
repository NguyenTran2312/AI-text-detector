"""Write strict JSON artifacts and capture the inputs that identify an offline run."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from configs.config import validate_config
from src.contracts import PipelineConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_MANIFEST_NAME = "run_manifest.json"


def write_json_atomic(path: Path, payload: dict) -> None:
    """Replace a JSON file only after its complete, strict representation is written."""
    path = Path(path)
    content = (json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def create_run(cfg: PipelineConfig, data_manifest: dict) -> Path:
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
    identity_hash = _json_sha256(identity)
    run_id = cfg.run_id or f"run-{identity_hash[:16]}"
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "identity_sha256": identity_hash,
        **identity,
    }

    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / run_id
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


def _json_sha256(payload: dict) -> str:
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
    code_suffixes = {".py", ".pyi", ".ipynb", ".sh", ".ps1", ".bat"}
    config_suffixes = {".json", ".toml", ".yaml", ".yml", ".ini"}
    if path.name == RUN_MANIFEST_NAME:
        return False
    if len(path.parts) == 1:
        return (
            path.suffix in code_suffixes | config_suffixes
            or path.match("requirements*.txt")
            or path.name == ".gitignore"
        )
    if path.parts[0] in {"src", "tests", "notebooks"}:
        return path.suffix in code_suffixes
    return path.parts[0] in {".github", "configs"} and path.suffix in code_suffixes | config_suffixes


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
    for name in sorted(_git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0")):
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
