from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the Horizon Europe instrument-differentiation analysis.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Existing extracted CORDIS directory.")
    parser.add_argument("--skip-download", action="store_true", help="Require --raw-dir and do not download CORDIS.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    raw_dir = args.raw_dir.resolve() if args.raw_dir else root / "data_raw"
    python = sys.executable

    if args.skip_download:
        if args.raw_dir is None:
            raise SystemExit("--skip-download requires --raw-dir")
    else:
        run([python, "scripts/00_download_data.py", "--raw-dir", str(raw_dir)], root)

    run([python, "scripts/01_build_dataset.py", "--raw-dir", str(raw_dir)], root)
    run([python, "scripts/02_statistical_analysis.py"], root)
    run([python, "scripts/03_model_analysis.py"], root)
    run([python, "scripts/04_robustness.py"], root)
    print("Reproduction complete. See outputs/, supplementary/, and notes/.")


if __name__ == "__main__":
    main()
