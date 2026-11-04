import csv
import io
import unittest
import zipfile

import numpy as np
import pandas as pd

from portfolio.core import (
    DOMAINS, build_themes, common_support, euro_number, family_for,
    matched_theme_profiles, missing_share_bounds, overlap, read_projects, weighted_quantile,
)


HEADER = ["id", "acronym", "status", "title", "startDate", "endDate", "totalCost",
          "ecMaxContribution", "topics", "ecSignatureDate", "frameworkProgramme", "masterCall",
          "subCall", "fundingScheme", "nature", "objective", "contentUpdateDate", "rcn",
          "grantDoi", "keywords", "Human-validated", "legalBasis"]


def bundle_with(files):
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as z:
        for filename, value in files.items():
            z.writestr(filename, value)
    memory.seek(0)
    return zipfile.ZipFile(memory)


def csv_text(header, rows):
    output = io.StringIO()
    w = csv.writer(output, delimiter=";", lineterminator="\n")
    w.writerow(header); w.writerows(rows)
    return output.getvalue()


def raw_project(objective="Plain objective", keywords="Plain keywords", doi="10.3030/101"):
    row = ["101", "TEST", "SIGNED", "A title", "2022-01-01", "2025-12-31", "100,00", "70,00",
           "HORIZON-CL4-2021-TEST-01-01", "2021-11-01", "HORIZON", "HORIZON-CL4-2021-TEST-01",
           "HORIZON-CL4-2021-TEST-01", "HORIZON-IA", "", objective, "2026-10-05 19:41:00",
           "12345", doi, keywords, "false", "HORIZON.2.4"]
    return ";".join(HEADER) + "\n" + ";".join(row) + "\n"


class ProjectCsvTests(unittest.TestCase):
    def test_clean_record(self):
        frame, repairs = read_projects(bundle_with({"project.csv": raw_project()}))
        self.assertEqual(len(frame), 1); self.assertTrue(repairs.empty)
        self.assertEqual(frame.iloc[0]["rcn"], "12345")

    def test_objective_delimiter_repair(self):
        frame, repairs = read_projects(bundle_with({"project.csv": raw_project(objective="Alpha;beta;gamma")}))
        self.assertEqual(frame.iloc[0]["objective"], "Alpha;beta;gamma")
        self.assertEqual(repairs.iloc[0]["objective_fragments"], 3)
        self.assertEqual(frame.iloc[0]["keywords"], "Plain keywords")

    def test_keyword_delimiter_repair_does_not_shift_metadata(self):
        frame, repairs = read_projects(bundle_with({"project.csv": raw_project(keywords="Alpha;beta;gamma")}))
        self.assertEqual(frame.iloc[0]["objective"], "Plain objective")
        self.assertEqual(frame.iloc[0]["keywords"], "Alpha;beta;gamma")
        self.assertEqual(repairs.iloc[0]["keyword_fragments"], 3)
        self.assertEqual(frame.iloc[0]["Human-validated"], "false")

    def test_both_objective_and_keyword_repair(self):
        frame, _ = read_projects(bundle_with({"project.csv": raw_project(objective="A;B", keywords="C;D")}))
        self.assertEqual(frame.iloc[0]["objective"], "A;B")
        self.assertEqual(frame.iloc[0]["keywords"], "C;D")

    def test_missing_grant_doi_is_permitted(self):
        frame, _ = read_projects(bundle_with({"project.csv": raw_project(objective="A;B", doi="")}))
        self.assertEqual(frame.iloc[0]["grantDoi"], "")

    def test_short_record_fails(self):
        text = raw_project().rsplit(";", 1)[0] + "\n"
        with self.assertRaisesRegex(ValueError, "Short project"):
            read_projects(bundle_with({"project.csv": text}))

    def test_ambiguous_anchor_fails(self):
        text = raw_project(objective="A;B").replace("2026-10-05 19:41:00", "unknown")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            read_projects(bundle_with({"project.csv": text}))

    def test_duplicates_fail(self):
        text = raw_project() + raw_project().split("\n")[1] + "\n"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_projects(bundle_with({"project.csv": text}))

    def test_euratom_not_mapped(self):
        self.assertIsNone(family_for("EURATOM-RIA"))
        self.assertEqual(family_for("HORIZON-RIA"), "RIA")
        self.assertIsNone(family_for("X-MSCA-WRONG"))


class ThemeTests(unittest.TestCase):
    def setUp(self):
        header = ["projectID", "euroSciVocCode", "euroSciVocPath"]
        rows = [["p1", "1", "natural sciences/physical sciences/optics"],
                ["p1", "2", "natural sciences/chemical sciences/electrochemistry"],
                ["p1", "3", "engineering and technology/electrical engineering/robotics"],
                ["p1", "3", "engineering and technology/electrical engineering/robotics"],
                ["p3", "4", "natural sciences/physical sciences/quantum physics"]]
        self.themes = build_themes(bundle_with({"euroSciVoc.csv": csv_text(header, rows)}), pd.Index(["p1", "p2", "p3"]))

    def test_no_annotation_is_missing_not_zero(self):
        self.assertTrue(self.themes.domain.loc["p2"].isna().all())
        self.assertTrue(self.themes.field.loc["p2"].isna().all())

    def test_each_classified_project_has_unit_mass(self):
        for matrix in [self.themes.domain, self.themes.field, self.themes.flat_field, self.themes.leaf_weighted_domain]:
            self.assertTrue(np.allclose(matrix.dropna(how="all").sum(axis=1), 1))

    def test_hierarchical_fractional_counting(self):
        self.assertAlmostEqual(self.themes.domain.at["p1", "natural sciences"], .5)
        self.assertAlmostEqual(self.themes.field.at["p1", "natural sciences/physical sciences"], .25)
        self.assertAlmostEqual(self.themes.field.at["p1", "engineering and technology/electrical engineering"], .5)

    def test_tag_multiplicity_sensitivity_is_different(self):
        self.assertAlmostEqual(self.themes.leaf_weighted_domain.at["p1", "natural sciences"], 2/3)
        self.assertAlmostEqual(self.themes.flat_field.at["p1", "natural sciences/physical sciences"], 1/3)

    def test_unknown_domain_is_rejected(self):
        text = csv_text(["projectID", "euroSciVocCode", "euroSciVocPath"], [["p1", "1", "unknown/unknown"]])
        with self.assertRaisesRegex(ValueError, "Unrecognised"):
            build_themes(bundle_with({"euroSciVoc.csv": text}), pd.Index(["p1"]))

    def test_broad_only_tag_gets_explicit_unspecified_field(self):
        text = csv_text(["projectID", "euroSciVocCode", "euroSciVocPath"], [["p1", "1", "natural sciences"]])
        themes = build_themes(bundle_with({"euroSciVoc.csv": text}), pd.Index(["p1"]))
        self.assertEqual(themes.domain.at["p1", "natural sciences"], 1)
        self.assertEqual(themes.field.at["p1", "natural sciences/[unspecified second-level field]"], 1)

    def test_broad_tag_does_not_double_count_a_known_field(self):
        text = csv_text(["projectID", "euroSciVocCode", "euroSciVocPath"],
                        [["p1", "1", "natural sciences"], ["p1", "2", "natural sciences/physical sciences"]])
        themes = build_themes(bundle_with({"euroSciVoc.csv": text}), pd.Index(["p1"]))
        self.assertNotIn("natural sciences/[unspecified second-level field]", themes.field.columns)
        self.assertEqual(themes.field.at["p1", "natural sciences/physical sciences"], 1)


class ComparisonTests(unittest.TestCase):
    def test_overlap_symmetric_and_bounded(self):
        a, b = np.array([.8, .2]), np.array([.4, .6])
        self.assertAlmostEqual(overlap(a, b), .6)
        self.assertAlmostEqual(overlap(a, b), overlap(b, a))
        self.assertAlmostEqual(overlap(a, a), 1)
        self.assertEqual(overlap(np.array([1, 0]), np.array([0, 1])), 0)

    def test_overlap_rejects_nonprobabilities(self):
        with self.assertRaises(ValueError):
            overlap(np.array([1, 1]), np.array([.5, .5]))

    def test_marginal_overlap_can_hide_complete_local_separation(self):
        p = pd.DataFrame({"id": ["a1", "b1", "a2", "b2"], "family": ["RIA", "IA", "RIA", "IA"],
                          "masterCall": ["c1", "c1", "c2", "c2"], "cluster": ["CL4"]*4}).set_index("id", drop=False)
        matrix = pd.DataFrame([[1,0], [0,1], [0,1], [1,0]], index=p.index, columns=["x", "y"])
        match = common_support(p, matrix, ("RIA", "IA"), "masterCall", 1, 1)
        profiles, within = matched_theme_profiles(p, matrix, match, "masterCall")
        self.assertAlmostEqual(overlap(profiles["RIA"], profiles["IA"]), 1)
        self.assertAlmostEqual(within, 0)
        for weights in match.project_weights.values():
            self.assertAlmostEqual(weights.sum(), 1)

    def test_common_support_uses_classified_and_total_minimum(self):
        p = pd.DataFrame({"id": ["a1", "b1", "a2", "b2"], "family": ["RIA", "IA", "RIA", "IA"],
                          "masterCall": ["c1", "c1", "c2", "c2"], "cluster": ["CL4"]*4}).set_index("id", drop=False)
        matrix = pd.DataFrame([[1,0], [0,1], [1,0], [np.nan,np.nan]], index=p.index)
        match = common_support(p, matrix, ("RIA", "IA"), "masterCall", 1, 1)
        self.assertEqual(list(match.stratum_weights.index), ["c1"])

    def test_missingness_bounds_do_not_assume_random_missingness(self):
        self.assertEqual(missing_share_bounds(.6, 100, 100), (.6, .6))
        lo, hi = missing_share_bounds(.6, 50, 100)
        self.assertAlmostEqual(lo, .3); self.assertAlmostEqual(hi, .8)
        self.assertEqual(missing_share_bounds(0, 0, 100), (0, 1))

    def test_weighted_quantile_ignores_missing(self):
        self.assertEqual(weighted_quantile([1, 3, np.nan], [.8, .2, 100], .5), 1)

    def test_european_currency_format(self):
        result = euro_number(pd.Series(["1.234,56", "1234.56", "0", ""]))
        self.assertAlmostEqual(result[0], 1234.56)
        self.assertAlmostEqual(result[1], 1234.56)
        self.assertTrue(np.isnan(result[3]))


if __name__ == "__main__":
    unittest.main()
