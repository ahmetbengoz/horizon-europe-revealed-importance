from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SEED = 20260811
SNAPSHOT_DATE = "2026-08-06"
INSTRUMENT_ORDER = ["MSCA", "ERC", "RIA", "CSA", "IA", "EIC"]

FEATURE_GROUPS = {
    "Finance and scale": [
        "log_ec_contribution",
        "log_total_cost",
        "funding_rate",
        "duration_months",
    ],
    "Collaboration": [
        "log_consortium_size",
        "log_country_count",
        "associated_partner_share",
    ],
    "Organisation mix": [
        "share_hes",
        "share_prc",
        "share_rec",
        "share_pub",
        "coordinator_sme",
        "coordinator_activity",
    ],
    "Thematic orientation": [
        "log_euroscivoc_terms",
        "euroscivoc_domains",
        "euroscivoc_entropy",
        "priority_ai",
        "priority_biodiversity",
        "priority_clean_air",
        "priority_climate",
        "priority_digital",
    ],
    "Text structure": [
        "log_objective_tokens",
        "objective_lexical_diversity",
        "log_objective_sentences",
        "log_keyword_count",
        "objective_missing",
        "keywords_missing",
    ],
}

NUMERIC_FEATURES = [
    feature
    for features in FEATURE_GROUPS.values()
    for feature in features
    if feature != "coordinator_activity"
]
CATEGORICAL_FEATURES = ["coordinator_activity"]


def ensure_dirs(root: Path) -> dict[str, Path]:
    paths = {
        "processed": root / "data_processed",
        "tables": root / "outputs" / "tables",
        "figures": root / "outputs" / "figures",
        "diagnostics": root / "outputs" / "diagnostics",
        "supplementary": root / "supplementary",
        "notes": root / "notes",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_project_csv(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read the occasionally malformed CORDIS project CSV deterministically.

    The current extract has 22 columns. A small number of objective fields
    contain unescaped semicolons; the first 15 and final 6 fields remain stable,
    so surplus fragments can be rejoined without shifting metadata columns.
    """
    rows: list[list[str]] = []
    repairs = {"short_rows": 0, "long_rows": 0, "unrecoverable_rows": 0}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";", quotechar='"')
        header = next(reader)
        expected = len(header)
        for line_no, row in enumerate(reader, start=2):
            if len(row) < expected:
                repairs["short_rows"] += 1
                row = row + [""] * (expected - len(row))
            elif len(row) > expected:
                repairs["long_rows"] += 1
                row = row[:15] + [";".join(row[15:-6])] + row[-6:]
            if len(row) != expected:
                repairs["unrecoverable_rows"] += 1
                raise ValueError(
                    f"Could not normalize project.csv line {line_no}: "
                    f"expected {expected}, found {len(row)}"
                )
            rows.append(row)
    return pd.DataFrame(rows, columns=header), repairs


def read_cordis_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=";",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def euro_number(series: pd.Series) -> pd.Series:
    def convert(value: object) -> float:
        text = str(value).strip().replace("€", "").replace(" ", "")
        if not text:
            return np.nan
        if "," in text:
            text = text.replace(".", "").replace(",", ".")
        try:
            return float(text)
        except ValueError:
            return np.nan

    return series.map(convert).astype(float)


TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", flags=re.UNICODE)


def text_features(value: object) -> tuple[int, float, int]:
    text = str(value).strip()
    if not text:
        return 0, 0.0, 0
    tokens = [token.lower() for token in TOKEN_RE.findall(text)]
    count = len(tokens)
    lexical = len(set(tokens)) / count if count else 0.0
    sentences = len([part for part in re.split(r"[.!?]+", text) if part.strip()])
    return count, lexical, max(sentences, 1)


def keyword_count(value: object) -> int:
    text = str(value).strip()
    if not text:
        return 0
    return len([part for part in re.split(r"[;,|]", text) if part.strip()])


def instrument_family(value: object) -> str | None:
    scheme = str(value).strip().upper()
    if "MSCA" in scheme:
        return "MSCA"
    if scheme in {"HORIZON-ERC", "HORIZON-ERC-POC", "HORIZON-ERC-SYG"}:
        return "ERC"
    if scheme in {"HORIZON-RIA", "HORIZON-JU-RIA", "EURATOM-RIA"}:
        return "RIA"
    if scheme in {"HORIZON-CSA", "HORIZON-JU-CSA", "EURATOM-CSA"}:
        return "CSA"
    if scheme in {"HORIZON-IA", "HORIZON-JU-IA", "EURATOM-IA"}:
        return "IA"
    if scheme in {"HORIZON-EIC", "HORIZON-EIC-ACC", "HORIZON-EIC-ACC-BF"}:
        return "EIC"
    return None


def shannon_entropy(values: Iterable[str]) -> float:
    counts = pd.Series(list(values), dtype="object").value_counts()
    if counts.empty:
        return 0.0
    probabilities = counts.to_numpy(dtype=float) / counts.sum()
    return float(-(probabilities * np.log(probabilities)).sum())


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def save_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

