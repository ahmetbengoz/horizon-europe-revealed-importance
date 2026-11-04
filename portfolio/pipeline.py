from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import (
    DOMAINS, FAMILIES, Themes, build_projects, build_themes, common_support,
    matched_theme_profiles, missing_share_bounds, organisation_profiles, overlap,
    sha256, weighted_quantile,
)


def save_csv(frame: pd.DataFrame, path: Path):
    frame.to_csv(path, index=False, float_format="%.10g", na_rep="", lineterminator="\n")


def write_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def coverage_tables(projects: pd.DataFrame, themes: Themes):
    tagged = themes.domain.notna().any(axis=1)
    frame = projects.assign(classified=tagged)
    outputs = {}
    for name, keys in [("family", ["family"]), ("family_year", ["family", "start_year"]),
                       ("subtype", ["family", "subtype", "fundingScheme"])]:
        out = frame.groupby(keys, sort=True).agg(
            projects_n=("id", "size"), classified_n=("classified", "sum"),
            human_validated_n=("human_validated", "sum"),
        ).reset_index()
        out["unclassified_n"] = out["projects_n"] - out["classified_n"]
        out["coverage_pct"] = 100 * out["classified_n"] / out["projects_n"]
        out["human_validated_pct"] = 100 * out["human_validated_n"] / out["projects_n"]
        outputs[name] = out
    return outputs


ARCHITECTURE_COLUMNS = [
    "grant_eur", "total_cost_eur", "duration_months", "beneficiary_n", "beneficiary_country_n",
    "beneficiary_prc_share", "beneficiary_type_unknown_share", "all_participant_n",
    "all_participant_country_n", "all_participant_prc_share", "not_ended_beneficiary_n",
    "not_ended_beneficiary_prc_share",
]


def architecture_table(projects):
    rows = []
    for fam in FAMILIES:
        group = projects[projects["family"] == fam]
        for col in ARCHITECTURE_COLUMNS:
            data = group[col].dropna()
            rows.append({"family": fam, "variable": col, "total_projects_n": len(group),
                         "observed_n": len(data), "missing_n": len(group)-len(data),
                         "mean": data.mean(), "q25": data.quantile(.25),
                         "median": data.median(), "q75": data.quantile(.75)})
    return pd.DataFrame(rows)


def thematic_profile(projects, matrix, presence=None, keys=None):
    keys = keys or ["family"]
    rows = []
    for key, group in projects.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        data = matrix.loc[group.index].dropna(how="all")
        if data.empty:
            continue
        means = data.mean()
        for field, value in means.items():
            row = dict(zip(keys, key))
            row.update({"field": field, "total_projects_n": len(group), "classified_n": len(data),
                        "fractional_share": value, "fractional_share_pct": 100*value})
            if presence is not None:
                row["project_presence_pct"] = 100 * presence.loc[data.index, field].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def pairwise_table(projects, matrix, level, sensitivity="primary"):
    rows = []
    for a, b in itertools.combinations(FAMILIES, 2):
        da = matrix.loc[projects.index[projects["family"] == a]].dropna(how="all")
        db = matrix.loc[projects.index[projects["family"] == b]].dropna(how="all")
        if len(da) < 5 or len(db) < 5:
            continue
        pa, pb = da.mean().to_numpy(), db.mean().to_numpy()
        rows.append({"family_a": a, "family_b": b, "level": level, "specification": sensitivity,
                     "classified_a_n": len(da), "classified_b_n": len(db),
                     "overlap": overlap(pa, pb), "total_variation_distance": 1-overlap(pa, pb)})
    return pd.DataFrame(rows)


def missing_bounds_table(projects, themes):
    rows = []
    for fam in FAMILIES:
        ids = projects.index[projects["family"] == fam]
        data = themes.domain.loc[ids].dropna(how="all")
        for field, observed in data.mean().items():
            lo, hi = missing_share_bounds(float(observed), len(data), len(ids))
            rows.append({"family": fam, "field": field, "total_n": len(ids), "classified_n": len(data),
                         "conditional_classified_share": observed,
                         "all_project_share_lower": lo, "all_project_share_upper": hi})
    bounds = pd.DataFrame(rows)
    diffs = []
    for a, b in [("RIA", "IA"), ("RIA", "CSA"), ("IA", "CSA")]:
        ta = bounds[bounds["family"] == a].set_index("field")
        tb = bounds[bounds["family"] == b].set_index("field")
        for field in DOMAINS:
            lower = ta.at[field, "all_project_share_lower"] - tb.at[field, "all_project_share_upper"]
            upper = ta.at[field, "all_project_share_upper"] - tb.at[field, "all_project_share_lower"]
            diffs.append({"family_a": a, "family_b": b, "field": field,
                          "observed_difference_pp": 100*(ta.at[field, "conditional_classified_share"]-tb.at[field, "conditional_classified_share"]),
                          "worst_case_difference_lower_pp": 100*lower,
                          "worst_case_difference_upper_pp": 100*upper,
                          "direction_survives_unrestricted_missingness": lower > 0 or upper < 0})
    return bounds, pd.DataFrame(diffs)


def matched_analysis(projects, themes, min_total=5, min_classified=5):
    comparisons, cells, fields, architecture, local = [], [], [], [], []
    for pair in [("RIA", "IA"), ("RIA", "CSA"), ("IA", "CSA")]:
        for stratum, cutoff in [("masterCall", min_total), ("cluster_call_year", 10), ("start_year", 10)]:
            match = common_support(projects, themes.domain, pair, stratum, cutoff, min_classified)
            detail = match.cells.copy()
            detail.insert(0, "family_a", pair[0]); detail.insert(1, "family_b", pair[1])
            detail.insert(2, "context", stratum)
            # Put different strata in one explicit, type-consistent column.
            detail = detail.rename(columns={stratum: "stratum"})
            cells.append(detail)
            if match.stratum_weights.empty:
                continue
            for level, matrix in [("domain", themes.domain), ("field", themes.field)]:
                profiles, within = matched_theme_profiles(projects, matrix, match, stratum)
                a, b = pair
                da = matrix.loc[match.ids[a]].dropna(how="all")
                db = matrix.loc[match.ids[b]].dropna(how="all")
                comparisons.append({
                    "family_a": a, "family_b": b, "context": stratum, "level": level,
                    "eligible_cells_n": len(match.stratum_weights),
                    "family_a_total_n": len(match.ids[a]), "family_b_total_n": len(match.ids[b]),
                    "family_a_classified_n": len(da), "family_b_classified_n": len(db),
                    "family_a_share_of_full_family_pct": 100*len(match.ids[a])/(projects["family"] == a).sum(),
                    "family_b_share_of_full_family_pct": 100*len(match.ids[b])/(projects["family"] == b).sum(),
                    "common_sample_marginal_overlap": overlap(da.mean().to_numpy(), db.mean().to_numpy()),
                    "standardised_pooled_overlap": overlap(profiles[a], profiles[b]),
                    "weighted_within_context_overlap": within,
                })
                for field, va, vb in zip(matrix.columns, profiles[a], profiles[b]):
                    fields.append({"family_a": a, "family_b": b, "context": stratum, "level": level,
                                   "field": field, "a_standardised_share": va, "b_standardised_share": vb,
                                   "a_minus_b_pp": 100*(va-vb)})
                for cell, weight in match.stratum_weights.items():
                    qa = matrix.loc[match.ids[a][projects.loc[match.ids[a], stratum] == cell]].dropna(how="all")
                    qb = matrix.loc[match.ids[b][projects.loc[match.ids[b], stratum] == cell]].dropna(how="all")
                    local.append({"family_a": a, "family_b": b, "context": stratum, "stratum": cell,
                                  "level": level, "a_classified_n": len(qa), "b_classified_n": len(qb),
                                  "reference_weight": weight,
                                  "within_context_overlap": overlap(qa.mean().to_numpy(), qb.mean().to_numpy())})
            for col in ARCHITECTURE_COLUMNS:
                row = {"family_a": pair[0], "family_b": pair[1], "context": stratum, "variable": col}
                for suffix, fam in zip(["a", "b"], pair):
                    values = projects.loc[match.ids[fam], col]
                    weights = match.project_weights[fam]
                    valid = values.notna()
                    row[f"{suffix}_observed_n"] = int(valid.sum())
                    row[f"{suffix}_weighted_mean"] = np.average(values[valid], weights=weights[valid]) if valid.any() else np.nan
                    row[f"{suffix}_weighted_median"] = weighted_quantile(values, weights, .5)
                row["a_minus_b_mean"] = row["a_weighted_mean"] - row["b_weighted_mean"]
                architecture.append(row)
    return (pd.DataFrame(comparisons), pd.concat(cells, ignore_index=True), pd.DataFrame(fields),
            pd.DataFrame(architecture), pd.DataFrame(local))


def random_allocation_reference(projects, themes, replicates, seed, cutoff=5):
    """Finite-cell reference under within-call exchangeability, not a causal test.

    Theme vectors are randomly reassigned to the two action labels while every
    call's classified group sizes and its pooled project distribution stay fixed.
    This accounts for low empirical overlap caused by sparse field counts alone.
    """
    pair, stratum = ("RIA", "IA"), "masterCall"
    match = common_support(projects, themes.domain, pair, stratum, cutoff, cutoff)
    if match.stratum_weights.empty:
        raise ValueError("No eligible shared calls for the primary analysis")
    combined = pd.concat([themes.domain.add_prefix("domain:"), themes.field.add_prefix("field:")], axis=1)
    rng = np.random.default_rng(seed)
    dimension = combined.shape[1]
    splits = {"domain": slice(0, len(DOMAINS)), "field": slice(len(DOMAINS), dimension)}
    standardised = {f: np.zeros((replicates, dimension)) for f in pair}
    within = {level: np.zeros(replicates) for level in splits}
    for cell, weight in match.stratum_weights.items():
        data = {}
        for fam in pair:
            ids = match.ids[fam][projects.loc[match.ids[fam], stratum] == cell]
            data[fam] = combined.loc[ids].dropna(how="all").to_numpy()
        n_a, n_b = len(data[pair[0]]), len(data[pair[1]])
        pooled = np.vstack([data[pair[0]], data[pair[1]]])
        selected = np.argsort(rng.random((replicates, n_a+n_b)), axis=1)[:, :n_a]
        sums_a = pooled[selected].sum(axis=1)
        means = {pair[0]: sums_a/n_a, pair[1]: (pooled.sum(axis=0)-sums_a)/n_b}
        for fam in pair:
            standardised[fam] += weight*means[fam]
        for level, sl in splits.items():
            within[level] += weight*np.minimum(means[pair[0]][:, sl], means[pair[1]][:, sl]).sum(axis=1)
    rows, distributions = [], []
    for level, sl in splits.items():
        pooled_overlap = np.minimum(standardised[pair[0]][:, sl], standardised[pair[1]][:, sl]).sum(axis=1)
        observed_profiles, observed_within = matched_theme_profiles(
            projects, themes.domain if level == "domain" else themes.field, match, stratum)
        observed_pooled = overlap(observed_profiles[pair[0]], observed_profiles[pair[1]])
        observed = {"standardised_pooled_overlap": observed_pooled,
                    "weighted_within_context_overlap": observed_within}
        values = {"standardised_pooled_overlap": pooled_overlap,
                  "weighted_within_context_overlap": within[level],
                  }
        for metric, distribution in values.items():
            low, median, high = np.quantile(distribution, [.025, .5, .975])
            rows.append({"family_a": pair[0], "family_b": pair[1], "context": stratum, "level": level,
                         "metric": metric, "replicates": replicates, "seed": seed,
                         "observed_overlap": observed[metric], "reference_mean": distribution.mean(),
                         "reference_q025": low, "reference_median": median, "reference_q975": high,
                         "observed_minus_reference_mean": observed[metric]-distribution.mean(),
                         "lower_tail_random_allocation_p": (1+int((distribution <= observed[metric]+1e-12).sum()))/(replicates+1),
                         "interpretation": "conditional within-call random-allocation reference; no causal interpretation or missing-at-random assumption"})
            for i, value in enumerate(distribution):
                distributions.append({"replicate": i+1, "level": level, "metric": metric, "value": value})
    return pd.DataFrame(rows), pd.DataFrame(distributions)


def make_figures(out, coverage, profiles, pairwise, matched):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white"})
    figure_dir = out / "figures"
    captions = []

    def finish(fig, stem, title, alt):
        fig.savefig(figure_dir / f"{stem}.jpg", dpi=600, bbox_inches="tight")
        plt.close(fig)
        captions.append({"file": f"{stem}.jpg", "caption": title, "alt_text": alt, "dpi": 600})

    ordered = coverage.set_index("family").loc[FAMILIES]
    fig, ax = plt.subplots(figsize=(8, 4))
    covered = ordered["coverage_pct"].to_numpy()
    y = np.arange(len(FAMILIES))
    ax.barh(y, covered, color="#286789", label="Classified")
    ax.barh(y, 100-covered, left=covered, color="#d9d9d9", label="Unclassified")
    ax.set(yticks=y, yticklabels=FAMILIES, xlim=(0, 100), xlabel="Share of projects (%)")
    ax.invert_yaxis()
    for i, fam in enumerate(FAMILIES):
        r = ordered.loc[fam]
        ax.text(1.5, i, f"{int(r.classified_n):,}/{int(r.projects_n):,} ({r.coverage_pct:.1f}%)", color="white", va="center", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False)
    fig.tight_layout()
    finish(fig, "Figure_1_classification_coverage", "EuroSciVoc classification coverage by descriptive funding family.",
           "Horizontal stacked bars show classified and unclassified project shares. Labels give classified counts, total counts and percentages. Missing classification is largest for CSA.")

    short = {"natural sciences": "Natural sciences", "engineering and technology": "Engineering and technology",
             "medical and health sciences": "Medical and health", "agricultural sciences": "Agricultural sciences",
             "social sciences": "Social sciences", "humanities": "Humanities"}
    values = profiles.pivot(index="family", columns="field", values="fractional_share_pct").loc[FAMILIES, DOMAINS]
    fig, ax = plt.subplots(figsize=(9, 4.1))
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(6), [short[d].replace(" and ", " & ") for d in DOMAINS], rotation=22, ha="right")
    ax.set_yticks(np.arange(6), FAMILIES)
    for i in range(6):
        for j in range(6):
            v = values.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 55 else "black")
    fig.colorbar(im, ax=ax, label="Fractional share of classified projects (%)", fraction=.035, pad=.025)
    fig.tight_layout()
    finish(fig, "Figure_2_domain_portfolios", "Research-domain portfolios conditional on available EuroSciVoc classification.",
           "A six by six heatmap compares funding families and scientific domains. Each classified project contributes total mass one across its distinct domains. Rows sum to 100 percent; unclassified projects are excluded, not assigned zero.")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, level, label in zip(axes, ["domain", "field"], ["Six scientific domains", "Second-level research fields"]):
        mat = pd.DataFrame(np.eye(6), index=FAMILIES, columns=FAMILIES)
        subset = pairwise[(pairwise["level"] == level) & (pairwise["specification"] == "primary")]
        for r in subset.itertuples():
            mat.loc[r.family_a, r.family_b] = mat.loc[r.family_b, r.family_a] = r.overlap
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(np.arange(6), FAMILIES, rotation=45, ha="right")
        ax.set_yticks(np.arange(6), FAMILIES)
        ax.set_title(label, fontsize=11)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{mat.iloc[i,j]:.2f}", ha="center", va="center", color="white" if mat.iloc[i,j] > .6 else "black", fontsize=9)
    fig.tight_layout()
    finish(fig, "Figure_3_thematic_overlap", "Pairwise thematic overlap among classified projects.",
           "Two matrices show the sum of minimum field shares for every pair of funding families. A value of one means identical distributions and zero means no shared thematic mass. The panels use broad domains and second-level fields.")

    subset = matched[(matched["family_a"] == "RIA") & (matched["family_b"] == "IA") & (matched["context"] == "masterCall")]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    labels = ["Same projects,\npooled", "Common call mix,\npooled", "Within shared calls,\nweighted mean"]
    keys = ["common_sample_marginal_overlap", "standardised_pooled_overlap", "weighted_within_context_overlap"]
    for i, (level, label, colour) in enumerate([("domain", "Domains", "#286789"), ("field", "Research fields", "#9a6535")]):
        row = subset[subset["level"] == level].iloc[0]
        vals = [100*row[k] for k in keys]
        bars = ax.bar(np.arange(3)+(i-.5)*.32, vals, width=.32, label=label, color=colour)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, value-4.5, f"{value:.1f}", ha="center", va="top", fontsize=9, color="white")
        reference = pd.read_csv(out / "tables/primary_random_allocation_reference.csv")
        for j, key in [(1, keys[1]), (2, keys[2])]:
            ref = reference[(reference["level"] == level) & (reference["metric"] == key)].iloc[0]
            mean = 100*ref.reference_mean
            ax.errorbar(j+(i-.5)*.32, mean,
                        yerr=[[mean-100*ref.reference_q025], [100*ref.reference_q975-mean]],
                        fmt="o", color="black", markersize=3, capsize=4, linewidth=1,
                        label="Random-allocation reference (95% range)" if i == 0 and j == 1 else None)
    ax.set(xticks=np.arange(3), xticklabels=labels, ylim=(0, 105), ylabel="Thematic overlap (%)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.23), ncol=3, fontsize=8.5)
    fig.tight_layout()
    finish(fig, "Figure_4_shared_call_comparison", "RIA-IA overlap before and after conditioning on shared calls.",
           "Grouped bars compare domain and field overlap for RIA and IA in 38 shared calls: the common sample pooled, the pooled distributions with a common call mix, and the weighted within-call overlaps. Black points and whiskers show the mean and central 95 percent range of a within-call random-allocation reference that preserves classified group sizes. These ranges are not confidence intervals or causal effects.")
    save_csv(pd.DataFrame(captions), figure_dir / "captions_and_alt_text.csv")


def run_pipeline(args):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/analysis.json").read_text())
    archive = args.archive.resolve()
    out = args.output_dir.resolve() if args.output_dir else root / "outputs"
    if args.allow_new_snapshot and out == root / "outputs":
        raise ValueError("--allow-new-snapshot requires a separate --output-dir; do not replace frozen outputs")
    digest = sha256(archive)
    expected_path = root / "config/source_snapshot.json"
    if expected_path.exists() and not args.allow_new_snapshot:
        expected = json.loads(expected_path.read_text())
        if digest != expected["archive_sha256"]:
            raise ValueError("CORDIS archive differs from frozen source. Use the recorded snapshot or --allow-new-snapshot with a separate --output-dir.")
    for dirname in ["tables", "diagnostics", "figures"]:
        (out / dirname).mkdir(parents=True, exist_ok=True)
    tables, diagnostics = out / "tables", out / "diagnostics"
    print("Reading CORDIS and auditing the project cohort", flush=True)
    with zipfile.ZipFile(archive) as bundle:
        projects, raw, repairs, flow = build_projects(bundle, *config["primary_start_years"])
        org, org_audit = organisation_profiles(bundle, projects.index)
        projects = projects.join(org)
        themes = build_themes(bundle, projects.index)
        source = {"source_url": "https://cordis.europa.eu/data/cordis-HORIZONprojects-csv.zip",
                  "archive_sha256": digest, "archive_bytes": archive.stat().st_size,
                  "raw_projects_n": len(raw), "raw_project_columns_n": len(raw.columns),
                  "raw_unique_project_ids_n": raw["id"].nunique(), "repaired_project_records_n": len(repairs),
                  "member_dates": {n: list(bundle.getinfo(n).date_time) for n in bundle.namelist()},
                  "csv_sha256": {n: __import__("hashlib").sha256(bundle.read(n)).hexdigest()
                                 for n in ["project.csv", "organization.csv", "euroSciVoc.csv", "topics.csv", "legalBasis.csv"]}}
    # Private project-level caches are ignored by Git and not published.
    processed = root / "data_processed"
    processed.mkdir(exist_ok=True)
    save_csv(projects.reset_index(drop=True), processed / "analytic_projects.csv")
    save_csv(repairs, processed / "project_csv_repairs.csv")
    save_csv(themes.assignments, processed / "theme_assignments.csv")
    write_json(source, diagnostics / "source_fingerprint.json")
    save_csv(flow, diagnostics / "cohort_flow.csv")
    save_csv(org_audit, diagnostics / "organisation_audit.csv")
    save_csv(raw.groupby(["fundingScheme", "frameworkProgramme"]).size().rename("n").reset_index(), diagnostics / "raw_scheme_counts.csv")
    coverage = coverage_tables(projects, themes)
    for name, df in coverage.items():
        save_csv(df, tables / f"classification_coverage_{name}.csv")
    architecture = architecture_table(projects)
    save_csv(architecture, tables / "portfolio_architecture.csv")
    domains = thematic_profile(projects, themes.domain, themes.presence)
    fields = thematic_profile(projects, themes.field)
    save_csv(domains, tables / "domain_portfolios.csv")
    save_csv(fields, tables / "field_portfolios.csv")
    unspecified_cols = themes.field.columns.str.contains("[unspecified second-level field]", regex=False)
    unspecified = themes.field.loc[:, unspecified_cols].sum(axis=1, min_count=1).gt(0)
    taxonomy_detail = projects.assign(
        only_or_partly_unspecified_field=unspecified,
        classified=themes.domain.notna().any(axis=1),
    ).groupby("family").agg(
        projects_n=("id", "size"), classified_n=("classified", "sum"),
        projects_with_unspecified_second_level_n=("only_or_partly_unspecified_field", "sum"),
    ).reset_index()
    save_csv(taxonomy_detail, tables / "classification_granularity.csv")
    save_csv(thematic_profile(projects, themes.domain, keys=["family", "start_year"]), tables / "domain_portfolios_by_start_year.csv")
    save_csv(thematic_profile(projects, themes.domain, keys=["family", "subtype"]), tables / "domain_portfolios_by_subtype.csv")
    pairwise = pd.concat([pairwise_table(projects, themes.domain, "domain"), pairwise_table(projects, themes.field, "field")], ignore_index=True)
    save_csv(pairwise, tables / "thematic_overlap_all_pairs.csv")
    bounds, difference_bounds = missing_bounds_table(projects, themes)
    save_csv(bounds, tables / "unclassified_project_domain_bounds.csv")
    save_csv(difference_bounds, tables / "unclassified_project_difference_bounds.csv")
    print("Comparing shared-call portfolios", flush=True)
    matched, cells, matched_fields, matched_architecture, local = matched_analysis(projects, themes)
    for name, df in [("shared_context_overlap", matched), ("shared_context_support", cells),
                     ("shared_context_field_differences", matched_fields), ("shared_context_architecture", matched_architecture),
                     ("shared_context_local_overlap", local)]:
        save_csv(df, tables / f"{name}.csv")
    print(f"Finite-cell random-allocation reference: {args.replicates} replicates", flush=True)
    reference, draws = random_allocation_reference(projects, themes, args.replicates, config["seed"])
    save_csv(reference, tables / "primary_random_allocation_reference.csv")
    save_csv(draws, processed / "primary_random_allocation_draws.csv")
    print("Running transparent sensitivity specifications", flush=True)
    sensitivity = [
        pairwise_table(projects, themes.leaf_weighted_domain, "domain", "leaf-frequency allocation"),
        pairwise_table(projects, themes.flat_field, "field", "equal distinct second-level fields"),
    ]
    sensitivity_matches = []
    for label, subset in [
        ("human-validated project flag only", projects[projects["human_validated"]]),
        ("terminated projects excluded", projects[projects["status"].str.upper() != "TERMINATED"]),
        ("ERC PoC and Synergy excluded", projects[~projects["fundingScheme"].isin(["HORIZON-ERC-POC", "HORIZON-ERC-SYG"])]),
        ("joint undertaking action codes excluded", projects[~projects["fundingScheme"].str.startswith("HORIZON-JU-")]),
        ("starts 2022-2024 only", projects[projects["start_year"].between(2022, 2024)]),
        ("unspecified second-level fields excluded", projects.loc[~unspecified]),
    ]:
        for level, matrix in [("domain", themes.domain), ("field", themes.field)]:
            sensitivity.append(pairwise_table(subset, matrix, level, label))
            match = common_support(subset, themes.domain, ("RIA", "IA"), "masterCall", 5, 5)
            if not match.stratum_weights.empty:
                profiles, within = matched_theme_profiles(subset, matrix, match, "masterCall")
                sensitivity_matches.append({"specification": label, "level": level,
                                            "eligible_calls_n": len(match.stratum_weights),
                                            "RIA_total_n": len(match.ids["RIA"]), "IA_total_n": len(match.ids["IA"]),
                                            "standardised_pooled_overlap": overlap(profiles["RIA"], profiles["IA"]),
                                            "weighted_within_call_overlap": within})
    for cutoff in [1, 3, 5, 10, 20]:
        match = common_support(projects, themes.domain, ("RIA", "IA"), "masterCall", cutoff, cutoff)
        if match.stratum_weights.empty:
            continue
        for level, matrix in [("domain", themes.domain), ("field", themes.field)]:
            profiles, within = matched_theme_profiles(projects, matrix, match, "masterCall")
            sensitivity_matches.append({"specification": f"shared-call minimum {cutoff} per family", "level": level,
                                        "eligible_calls_n": len(match.stratum_weights),
                                        "RIA_total_n": len(match.ids["RIA"]), "IA_total_n": len(match.ids["IA"]),
                                        "standardised_pooled_overlap": overlap(profiles["RIA"], profiles["IA"]),
                                        "weighted_within_call_overlap": within})
    save_csv(pd.concat(sensitivity, ignore_index=True), tables / "sensitivity_pairwise_overlap.csv")
    save_csv(pd.DataFrame(sensitivity_matches), tables / "sensitivity_shared_call_overlap.csv")
    make_figures(out, coverage["family"], domains, pairwise, matched)
    tests = {
        "unique_project_ids": not projects.index.duplicated().any(),
        "no_euratom_in_primary_cohort": not projects["fundingScheme"].str.startswith("EURATOM").any(),
        "primary_year_window": bool(projects["start_year"].between(2021, 2025).all()),
        "family_coverage_totals": int(coverage["family"]["projects_n"].sum()) == len(projects),
        "domain_mass_one_per_classified_project": bool(np.allclose(themes.domain.dropna(how="all").sum(axis=1), 1)),
        "field_mass_one_per_classified_project": bool(np.allclose(themes.field.dropna(how="all").sum(axis=1), 1)),
        "unclassified_theme_rows_are_all_missing": bool(themes.domain.loc[~themes.domain.notna().any(axis=1)].isna().all().all()),
        "all_overlap_estimates_in_unit_interval": bool(pairwise["overlap"].between(0, 1+1e-12).all()),
        "within_context_not_above_pooled_overlap": bool((matched["weighted_within_context_overlap"] <= matched["standardised_pooled_overlap"]+1e-12).all()),
        "positive_beneficiary_counts_where_observed": bool(projects["beneficiary_n"].dropna().ge(1).all()),
        "random_allocation_replicates": bool(reference["replicates"].eq(args.replicates).all()),
    }
    write_json({"checks": tests, "all_passed": all(tests.values()), "cohort_n": len(projects),
                "classified_n": int(themes.domain.notna().any(axis=1).sum()),
                "second_level_categories_including_unspecified_n": len(themes.field.columns),
                "specified_second_level_fields_n": int((~unspecified_cols).sum()),
                "unspecified_second_level_categories_n": int(unspecified_cols.sum()),
                "python": sys.version.split()[0], "platform": platform.platform(),
                "packages": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__}},
               diagnostics / "validation_report.json")
    if not all(tests.values()):
        raise AssertionError(f"Failed analysis invariants: {[k for k,v in tests.items() if not v]}")
    write_json({str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*"))
                if p.is_file() and p.name != "output_checksums.json"}, diagnostics / "output_checksums.json")
    print(json.dumps({"cohort_n": len(projects), "classified_n": int(themes.domain.notna().any(axis=1).sum()),
                      "second_level_categories_including_unspecified_n": len(themes.field.columns), "all_checks_passed": True}))


def main():
    parser = argparse.ArgumentParser(description="Describe thematic overlap and shared-call portfolio structure, not instrument prediction.")
    parser.add_argument("--archive", type=Path, required=True, help="Official CORDIS ZIP; checked against config/source_snapshot.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--allow-new-snapshot", action="store_true")
    args = parser.parse_args()
    if args.replicates < 100:
        parser.error("Use at least 100 random-allocation replicates")
    run_pipeline(args)
