import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio.pipeline import random_allocation_reference
from portfolio.core import DOMAINS


class RandomAllocationTests(unittest.TestCase):
    def data(self, separated):
        ids = [f"p{i}" for i in range(20)]
        projects = pd.DataFrame({"id": ids, "family": ["RIA"]*10+["IA"]*10,
                                 "masterCall": ["call1"]*20, "cluster": ["CL4"]*20}).set_index("id", drop=False)
        domain = pd.DataFrame(0., index=ids, columns=DOMAINS)
        if separated:
            domain.iloc[:10, 0] = 1
            domain.iloc[10:, 1] = 1
        else:
            domain.iloc[:, 0] = 1
        return projects, SimpleNamespace(domain=domain, field=domain.iloc[:, :2].rename(columns={DOMAINS[0]: "field1", DOMAINS[1]: "field2"}))

    def test_identical_theme_vectors_stay_identical(self):
        projects, themes = self.data(False)
        table, _ = random_allocation_reference(projects, themes, 100, 19)
        self.assertTrue(np.allclose(table["observed_overlap"], 1))
        self.assertTrue(np.allclose(table["reference_mean"], 1))

    def test_complete_separation_is_not_explained_by_finite_cells(self):
        projects, themes = self.data(True)
        table, _ = random_allocation_reference(projects, themes, 100, 19)
        within = table[table["metric"] == "weighted_within_context_overlap"]
        self.assertTrue(np.allclose(within["observed_overlap"], 0))
        self.assertTrue(within["reference_mean"].gt(.5).all())

    def test_seeded_reference_is_reproducible(self):
        projects, themes = self.data(True)
        a, da = random_allocation_reference(projects, themes, 100, 19)
        b, db = random_allocation_reference(projects, themes, 100, 19)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(da, db)


if __name__ == "__main__":
    unittest.main()
