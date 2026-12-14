"""Package a validation-selected GPU artifact without training or calibration."""
import argparse
from pathlib import Path

from src.serving_bundle import export_gpu_package, select_validation_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = select_validation_artifact(args.candidates, args.artifact_root)
    package = export_gpu_package(args.output, selection)
    print(f"Selected {selection.selected.id}, validation macro-F1={selection.selected.metric:.8f}")
    print(f"Package {package.root}; frozen threshold={package.threshold.value!r}")


if __name__ == "__main__":
    main()
