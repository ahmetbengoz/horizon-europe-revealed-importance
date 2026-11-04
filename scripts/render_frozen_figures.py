"""Recreate publication figures from the versioned aggregate tables, without raw data."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from portfolio.pipeline import make_figures


root = Path(__file__).resolve().parents[1]
out = root / "outputs"
tables = out / "tables"
make_figures(
    out,
    pd.read_csv(tables / "classification_coverage_family.csv"),
    pd.read_csv(tables / "domain_portfolios.csv"),
    pd.read_csv(tables / "thematic_overlap_all_pairs.csv"),
    pd.read_csv(tables / "shared_context_overlap.csv"),
)
print("Recreated figures from frozen aggregate tables; no raw-data or row-level cache required.")
