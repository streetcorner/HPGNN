"""Run main.py with the recorded HPGNN hyperparameters for one dataset."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    """Load a dataset preset and forward training options to the original CLI."""
    root = Path(__file__).resolve().parent
    presets = json.loads((root / "configs/hpgnn.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dataset", choices=presets)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Overrides for main.py")
    args = parser.parse_args()

    # Pass the recorded values first so explicit command-line overrides take priority.
    command = [sys.executable, "main.py", "--dataset", args.dataset]
    for key, value in presets[args.dataset].items():
        command.extend([f"--{key}", str(value)])
    return subprocess.call(command + args.options, cwd=root)


if __name__ == "__main__":
    sys.exit(main())
