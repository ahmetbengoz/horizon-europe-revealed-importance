from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path


CORDIS_URL = "https://cordis.europa.eu/data/cordis-HORIZONprojects-csv.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official CORDIS Horizon Europe CSV snapshot.")
    parser.add_argument("--raw-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data_raw")
    parser.add_argument("--force", action="store_true", help="Replace an existing archive and extracted files.")
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    archive = args.raw_dir / "cordis-HORIZONprojects-csv.zip"
    if args.force or not archive.exists():
        print(f"Downloading {CORDIS_URL}")
        urllib.request.urlretrieve(CORDIS_URL, archive)
    else:
        print(f"Using existing archive: {archive}")

    with zipfile.ZipFile(archive) as bundle:
        required = {"project.csv", "organization.csv", "euroSciVoc.csv", "policyPriorities.csv"}
        missing = required.difference(bundle.namelist())
        if missing:
            raise RuntimeError(f"CORDIS archive is missing required files: {sorted(missing)}")
        bundle.extractall(args.raw_dir)

    (args.raw_dir / "snapshot_manifest.txt").write_text(
        f"source_url={CORDIS_URL}\narchive_sha256={sha256(archive)}\n",
        encoding="utf-8",
    )
    print(f"Archive SHA-256: {sha256(archive)}")


if __name__ == "__main__":
    main()
