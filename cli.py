"""Command-line entry point for the offline detector pipeline."""

import argparse
from pathlib import Path
import sys


def _parser() -> argparse.ArgumentParser:
    description = "Điều khiển Huấn luyện AI Text Detector và chấm điểm bằng các tệp cục bộ."
    try:
        description.encode(getattr(sys.stdout, "encoding", None) or "utf-8")
    except UnicodeEncodeError:
        description = "Prepare, train, calibrate, evaluate, or predict with local assets."
    parser = argparse.ArgumentParser(description=description)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="validate role inputs and write prepared shards")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True, help="new prepared data directory")

    train = commands.add_parser("train", help="select an encoder checkpoint using validation")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--prepared", type=Path, required=True)
    train.add_argument("--tokenizer", type=Path, required=True, help="local fast tokenizer directory")
    train.add_argument("--backbone-config", type=Path, required=True, help="local encoder config JSON")
    train.add_argument("--backend", choices=("encoder",), default="encoder")
    initialization = train.add_mutually_exclusive_group(required=True)
    initialization.add_argument("--initial-weights", type=Path, help="local raw encoder state_dict")
    initialization.add_argument("--allow-random-init", action="store_true", help="allow random encoder weights")
    initialization.add_argument("--resume-from", type=Path, help="last.pt in the owning training run")

    for name, help_text in (
        ("calibrate", "freeze a threshold from the calibration role"),
        ("evaluate", "apply a calibrated bundle to the registered final-test role"),
        ("predict", "apply a calibrated bundle to label-free records"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help={
            "calibrate": "new calibrated bundle directory",
            "evaluate": "evaluation audit directory",
            "predict": "new prediction directory",
        }[name])
        if name == "predict":
            inputs = command.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--input", type=Path, help="JSONL input with id and text")
            inputs.add_argument("--prepared", type=Path, help="prepared directory with a predict shard")
        else:
            command.add_argument("--prepared", type=Path, required=True)
    return parser


def _run(args):
    from configs.config import load_config
    from src.artifacts import read_json
    from src.pipeline import (
        TRAIN_ROLES, freeze_model_bundle, load_prepared, run_calibrate, run_evaluate, run_predict,
        run_prepare, run_train,
    )

    if args.command == "prepare":
        return run_prepare(load_config(args.config, {}), args.output)
    if args.command == "train":
        from src.inference import _local_tokenizer, _require_exportable_tokenizer

        cfg = load_config(args.config, {})
        if cfg.use_dann:
            raise ValueError("DANN is unavailable in the encoder pipeline until the adaptation gate")
        if args.resume_from is not None and (args.resume_from.resolve().parent / "model").exists():
            raise ValueError("the owning run already published its frozen model bundle")
        data = load_prepared(args.prepared, TRAIN_ROLES)
        tokenizer = _local_tokenizer(args.tokenizer)
        _require_exportable_tokenizer(tokenizer)
        result = run_train(
            cfg, data, None, args.resume_from, tokenizer=tokenizer,
            backbone_config=read_json(args.backbone_config), initial_weights=args.initial_weights,
            allow_random_init=args.allow_random_init,
        )
        return freeze_model_bundle(cfg, data, result, tokenizer=tokenizer).root
    if args.command == "calibrate":
        return run_calibrate(args.bundle, args.prepared, args.output).root
    if args.command == "evaluate":
        return run_evaluate(args.bundle, args.prepared, args.output)
    return run_predict(args.bundle, args.output, input_path=args.input, prepared=args.prepared)


def main(argv: list[str] | None = None) -> int:
    """Dispatch an explicit stage, returning an exit status to callers."""
    argv = sys.argv[1:] if argv is None else argv
    retired = {"--is_threshold_only", "--is-threshold-only", "--threshold-only"}
    if any(option.split("=", 1)[0] in retired for option in argv):
        print("Threshold-only mode was retired. Use calibrate with a model-stage bundle.", file=sys.stderr)
        return 2
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as result:
        return int(result.code)
    try:
        print(_run(args))
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    # Redirected Windows stdout may use an encoding without Vietnamese characters.
    if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
