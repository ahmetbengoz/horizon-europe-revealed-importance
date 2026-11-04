"""Download the official source and fail closed if it is not the frozen version."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio.core import sha256


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=root / "data_raw" / "cordis-HORIZONprojects-csv.zip")
    args = parser.parse_args()
    expected = json.loads((root / "config/source_snapshot.json").read_text())
    target = args.destination.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != expected["archive_sha256"]:
            raise SystemExit("Existing archive differs from the frozen source; it was not overwritten.")
        print(f"Verified existing frozen source: {target}")
        return
    partial = target.with_suffix(target.suffix + ".part")
    if partial.exists():
        raise SystemExit(f"An earlier partial download exists at {partial}; inspect it before retrying.")
    with urllib.request.urlopen(expected["source_url"], timeout=60) as response, partial.open("xb") as output:
        while chunk := response.read(2**20):
            output.write(chunk)
    actual = sha256(partial)
    if actual != expected["archive_sha256"]:
        raise SystemExit(
            f"The public CORDIS archive has changed. Download retained at {partial}; "
            f"SHA-256 {actual}. Frozen outputs were not changed. Obtain the matching "
            "snapshot, or run a later-snapshot replication with --allow-new-snapshot "
            "and a separate --output-dir."
        )
    partial.rename(target)
    print(f"Downloaded and verified frozen source: {target}")


if __name__ == "__main__":
    main()
