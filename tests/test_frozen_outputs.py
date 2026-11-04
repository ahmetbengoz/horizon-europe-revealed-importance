import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio.core import sha256
from portfolio.pipeline import run_pipeline


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


class FrozenOutputTests(unittest.TestCase):
    def test_cohort_matches_fingerprint(self):
        source = json.loads((ROOT / "config/source_snapshot.json").read_text())
        coverage = pd.read_csv(OUT / "tables/classification_coverage_family.csv")
        self.assertEqual(coverage.projects_n.sum(), source["primary_horizon_only_cohort_n"])
        self.assertEqual(coverage.classified_n.sum(), source["primary_classified_projects_n"])
        self.assertTrue((coverage.classified_n+coverage.unclassified_n == coverage.projects_n).all())

    def test_domain_rows_sum_to_one(self):
        table = pd.read_csv(OUT / "tables/domain_portfolios.csv")
        self.assertTrue(np.allclose(table.groupby("family").fractional_share.sum(), 1))

    def test_missingness_bounds_include_observed_mass(self):
        table = pd.read_csv(OUT / "tables/unclassified_project_domain_bounds.csv")
        self.assertTrue(table.all_project_share_lower.ge(-1e-12).all())
        self.assertTrue(table.all_project_share_upper.le(1+1e-12).all())
        self.assertTrue((table.all_project_share_upper >= table.all_project_share_lower).all())

    def test_shared_context_weights_sum_to_one(self):
        table = pd.read_csv(OUT / "tables/shared_context_support.csv")
        sums = table[table.eligible].groupby(["family_a", "family_b", "context"]).pooled_reference_weight.sum()
        self.assertTrue(np.allclose(sums, 1))

    def test_random_reference_uses_the_same_observed_metrics(self):
        comparison = pd.read_csv(OUT / "tables/shared_context_overlap.csv")
        comparison = comparison[(comparison.family_a == "RIA") & (comparison.family_b == "IA") & (comparison.context == "masterCall")].set_index("level")
        reference = pd.read_csv(OUT / "tables/primary_random_allocation_reference.csv")
        for row in reference.itertuples():
            self.assertAlmostEqual(row.observed_overlap, comparison.at[row.level, row.metric], places=8)

    def test_all_frozen_checksums(self):
        manifest = json.loads((OUT / "diagnostics/output_checksums.json").read_text())
        actual_paths = {str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file() and p.name != "output_checksums.json"}
        self.assertEqual(set(manifest), actual_paths)
        for relative, digest in manifest.items():
            self.assertEqual(sha256(OUT / relative), digest, relative)

    def test_later_snapshot_cannot_overwrite_frozen_output(self):
        args = SimpleNamespace(archive=Path("does-not-exist.zip"), output_dir=None, allow_new_snapshot=True)
        with self.assertRaisesRegex(ValueError, "separate --output-dir"):
            run_pipeline(args)


if __name__ == "__main__":
    unittest.main()
