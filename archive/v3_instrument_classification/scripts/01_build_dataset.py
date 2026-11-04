from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    FEATURE_GROUPS,
    INSTRUMENT_ORDER,
    SNAPSHOT_DATE,
    ensure_dirs,
    euro_number,
    instrument_family,
    keyword_count,
    read_cordis_csv,
    read_project_csv,
    sha256,
    shannon_entropy,
    text_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the leakage-controlled CORDIS analytic dataset.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    return parser.parse_args()


def project_features(projects: pd.DataFrame) -> pd.DataFrame:
    frame = projects.copy()
    frame["instrument_family"] = frame["fundingScheme"].map(instrument_family)
    frame["start_date"] = pd.to_datetime(frame["startDate"], errors="coerce")
    frame["end_date"] = pd.to_datetime(frame["endDate"], errors="coerce")
    frame["start_year"] = frame["start_date"].dt.year
    frame["ec_contribution"] = euro_number(frame["ecMaxContribution"])
    frame["total_cost"] = euro_number(frame["totalCost"])
    frame["duration_months"] = (
        (frame["end_date"] - frame["start_date"]).dt.days / 30.4375
    )
    frame["funding_rate"] = frame["ec_contribution"] / frame["total_cost"].replace(0, np.nan)
    frame["funding_rate"] = frame["funding_rate"].clip(lower=0, upper=1.5)
    frame["log_ec_contribution"] = np.log1p(frame["ec_contribution"].clip(lower=0))
    frame["log_total_cost"] = np.log1p(frame["total_cost"].clip(lower=0))

    text_matrix = frame["objective"].map(text_features)
    frame[["objective_tokens", "objective_lexical_diversity", "objective_sentences"]] = pd.DataFrame(
        text_matrix.tolist(), index=frame.index
    )
    frame["keyword_count"] = frame["keywords"].map(keyword_count)
    frame["objective_missing"] = (frame["objective_tokens"] == 0).astype(int)
    frame["keywords_missing"] = (frame["keyword_count"] == 0).astype(int)
    frame["log_objective_tokens"] = np.log1p(frame["objective_tokens"])
    frame["log_objective_sentences"] = np.log1p(frame["objective_sentences"])
    frame["log_keyword_count"] = np.log1p(frame["keyword_count"])
    return frame


def organisation_features(raw_dir: Path) -> pd.DataFrame:
    org = read_cordis_csv(raw_dir / "organization.csv")
    org["projectID"] = org["projectID"].astype(str)
    org["activity"] = org["activityType"].replace("", "OTH")
    org["role_clean"] = org["role"].str.lower()
    org["sme_flag"] = org["SME"].str.lower().eq("true").astype(int)

    dedupe = org.sort_values(["projectID", "organisationID", "order"]).drop_duplicates(
        ["projectID", "organisationID"], keep="first"
    )
    base = dedupe.groupby("projectID").agg(
        consortium_size=("organisationID", "nunique"),
        country_count=("country", lambda s: s.replace("", np.nan).nunique()),
    )
    for code in ["HES", "PRC", "REC", "PUB"]:
        shares = dedupe.assign(flag=dedupe["activity"].eq(code).astype(float)).groupby("projectID")["flag"].mean()
        base[f"share_{code.lower()}"] = shares
    associated = dedupe.assign(
        associated=dedupe["role_clean"].isin(["associatedpartner", "thirdparty"]).astype(float)
    ).groupby("projectID")["associated"].mean()
    base["associated_partner_share"] = associated

    coordinators = org[org["role_clean"].eq("coordinator")].copy()
    coordinators["order_num"] = pd.to_numeric(coordinators["order"], errors="coerce")
    coordinators = coordinators.sort_values(["projectID", "order_num"]).drop_duplicates("projectID")
    coordinator = coordinators.set_index("projectID")[["activity", "sme_flag"]].rename(
        columns={"activity": "coordinator_activity", "sme_flag": "coordinator_sme"}
    )
    base = base.join(coordinator, how="left")
    base["log_consortium_size"] = np.log1p(base["consortium_size"])
    base["log_country_count"] = np.log1p(base["country_count"])
    return base.reset_index()


def thematic_features(raw_dir: Path) -> pd.DataFrame:
    esv = read_cordis_csv(raw_dir / "euroSciVoc.csv")
    esv["domain"] = esv["euroSciVocPath"].str.split("/").str[0].replace("", "unknown")
    grouped = esv.groupby("projectID")
    esv_features = grouped.agg(
        euroscivoc_terms=("euroSciVocTitle", "size"),
        euroscivoc_domains=("domain", "nunique"),
    )
    esv_features["euroscivoc_entropy"] = grouped["domain"].apply(shannon_entropy)
    esv_features["log_euroscivoc_terms"] = np.log1p(esv_features["euroscivoc_terms"])

    priorities = read_cordis_csv(raw_dir / "policyPriorities.csv")
    rename = {
        "ai": "priority_ai",
        "biodiversity": "priority_biodiversity",
        "cleanAir": "priority_clean_air",
        "climate": "priority_climate",
        "digitalAgenda": "priority_digital",
    }
    for source, target in rename.items():
        priorities[target] = pd.to_numeric(priorities[source], errors="coerce")
    priority_features = priorities.groupby("projectID")[list(rename.values())].max().fillna(0.0) / 100.0
    return esv_features.join(priority_features, how="outer").reset_index()


def leakage_purity(frame: pd.DataFrame, variable: str) -> tuple[float, int]:
    usable = frame[[variable, "instrument_family"]].dropna()
    usable = usable[usable[variable].astype(str).str.strip().ne("")]
    if usable.empty:
        return np.nan, 0
    table = pd.crosstab(usable[variable], usable["instrument_family"])
    purity = table.max(axis=1).sum() / table.to_numpy().sum()
    return float(purity), int(table.shape[0])


def main() -> None:
    args = parse_args()
    paths = ensure_dirs(args.project_root)
    project_path = args.raw_dir / "project.csv"
    projects, repairs = read_project_csv(project_path)
    enriched = project_features(projects)

    org = organisation_features(args.raw_dir)
    thematic = thematic_features(args.raw_dir)
    enriched = enriched.merge(org, left_on="id", right_on="projectID", how="left").drop(columns=["projectID"])
    enriched = enriched.merge(thematic, left_on="id", right_on="projectID", how="left").drop(columns=["projectID"])

    valid = enriched[enriched["instrument_family"].isin(INSTRUMENT_ORDER)].copy()
    valid = valid[valid["start_year"].between(2021, 2027)].copy()
    valid = valid[valid["duration_months"].gt(0) & valid["ec_contribution"].ge(0)].copy()
    valid["instrument_family"] = pd.Categorical(
        valid["instrument_family"], categories=INSTRUMENT_ORDER, ordered=True
    )

    for column in [
        "euroscivoc_terms", "euroscivoc_domains", "euroscivoc_entropy", "log_euroscivoc_terms",
        "priority_ai", "priority_biodiversity", "priority_clean_air", "priority_climate", "priority_digital",
    ]:
        valid[column] = pd.to_numeric(valid[column], errors="coerce").fillna(0.0)
    valid["coordinator_activity"] = valid["coordinator_activity"].fillna("Unknown")
    valid["coordinator_sme"] = pd.to_numeric(valid["coordinator_sme"], errors="coerce").fillna(0).astype(int)

    keep = [
        "id", "acronym", "fundingScheme", "instrument_family", "start_year", "status",
        "ec_contribution", "total_cost", "duration_months", "funding_rate",
        "log_ec_contribution", "log_total_cost", "consortium_size", "country_count",
        "log_consortium_size", "log_country_count", "associated_partner_share",
        "share_hes", "share_prc", "share_rec", "share_pub", "coordinator_activity", "coordinator_sme",
        "euroscivoc_terms", "euroscivoc_domains", "euroscivoc_entropy", "log_euroscivoc_terms",
        "priority_ai", "priority_biodiversity", "priority_clean_air", "priority_climate", "priority_digital",
        "objective_tokens", "objective_lexical_diversity", "objective_sentences", "keyword_count",
        "log_objective_tokens", "log_objective_sentences", "log_keyword_count",
        "objective_missing", "keywords_missing",
    ]
    analytic = valid[keep].copy()
    analytic.to_csv(paths["processed"] / "analytic_dataset.csv", index=False, encoding="utf-8-sig")

    class_distribution = (
        analytic.groupby(["instrument_family", "fundingScheme"], observed=True)
        .size().rename("n").reset_index()
    )
    class_totals = analytic["instrument_family"].value_counts(sort=False).rename_axis("instrument_family").reset_index(name="n")
    class_totals["share_pct"] = 100 * class_totals["n"] / len(analytic)
    class_totals.to_csv(paths["diagnostics"] / "class_distribution_family_totals.csv", index=False)
    class_distribution.to_csv(paths["diagnostics"] / "class_distribution_scheme_mapping.csv", index=False)

    role_rows = [
        ("instrument_family", "derived from fundingScheme", "No", "Institutional context", "No", "No", "Yes", "Target; never a predictor"),
        ("fundingScheme", "project.csv", "No", "Institutional context", "No", "No", "Yes", "Target source; excluded from predictors"),
        ("masterCall/subCall/topics", "project.csv", "No", "Institutional context", "No", "No", "Yes", "Excluded: call-code leakage"),
        ("legalBasis", "project.csv/legalBasis.csv", "No", "Institutional context", "No", "No", "High", "Excluded from predictors"),
        ("start_year", "startDate", "Yes", "No", "Yes", "No", "Low", "Split/stratification variable only"),
        ("finance and duration", "project.csv", "Yes", "No", "No", "No", "Low", "Predictor family"),
        ("collaboration structure", "organization.csv", "Yes", "No", "No", "No", "Low", "Predictor family"),
        ("organisation composition", "organization.csv", "Yes", "No", "No", "No", "Low", "Predictor family"),
        ("EuroSciVoc breadth", "euroSciVoc.csv", "Yes", "No", "No", "Derived annotation", "Moderate", "Predictor; removed in sensitivity check"),
        ("policy-priority trackers", "policyPriorities.csv", "Yes", "No", "No", "Derived annotation", "Moderate", "Predictor; removed in sensitivity check"),
        ("objective/keyword structure", "project.csv", "Yes", "No", "No", "Text structure", "Low", "Predictor; no lexical content used"),
        ("id/acronym/title", "project.csv", "Identifier", "No", "No", "Text", "High", "Excluded from predictors"),
        ("status", "project.csv", "Post-award state", "No", "Yes", "No", "Moderate", "Descriptive only"),
    ]
    roles = pd.DataFrame(role_rows, columns=[
        "Variable", "Source field", "Project attribute", "Institutional context", "Time variable",
        "Text feature", "Leakage risk", "Final role",
    ])
    roles.to_csv(paths["diagnostics"] / "variable_role_audit.csv", index=False)

    leakage_rows = []
    for variable in ["fundingScheme", "subCall", "masterCall", "topics", "legalBasis", "id", "acronym"]:
        purity, categories = leakage_purity(valid, variable)
        leakage_rows.append({
            "variable": variable,
            "weighted_category_purity_for_target": purity,
            "n_categories": categories,
            "main_model_role": "excluded",
            "reason": "direct target source" if variable == "fundingScheme" else "identifier or institutional code",
        })
    leakage = pd.DataFrame(leakage_rows)
    leakage.to_csv(paths["diagnostics"] / "leakage_audit.csv", index=False)

    missingness = analytic.isna().mean().mul(100).rename("missing_pct").rename_axis("variable").reset_index()
    exact_schemes = projects["fundingScheme"].replace("", "<missing>").value_counts().rename_axis("fundingScheme").reset_index(name="n")
    year_counts = analytic["start_year"].value_counts().sort_index().rename_axis("start_year").reset_index(name="n")
    overview = pd.DataFrame([
        ("snapshot_date", SNAPSHOT_DATE),
        ("raw_project_rows", len(projects)),
        ("unique_project_ids", projects["id"].nunique()),
        ("duplicate_project_ids", projects["id"].duplicated().sum()),
        ("analytic_rows", len(analytic)),
        ("excluded_rare_scheme_rows", projects["fundingScheme"].map(instrument_family).isna().sum()),
        ("project_csv_sha256", sha256(project_path)),
        ("long_rows_repaired", repairs["long_rows"]),
        ("short_rows_repaired", repairs["short_rows"]),
    ], columns=["metric", "value"])
    overview.to_csv(paths["diagnostics"] / "data_audit_overview.csv", index=False)
    missingness.to_csv(paths["diagnostics"] / "data_audit_missingness.csv", index=False)
    exact_schemes.to_csv(paths["diagnostics"] / "data_audit_funding_schemes.csv", index=False)
    year_counts.to_csv(paths["diagnostics"] / "data_audit_start_years.csv", index=False)

    log = [
        "CORDIS instrument differentiation data build",
        f"Snapshot: {SNAPSHOT_DATE}",
        f"Raw rows: {len(projects):,}",
        f"Analytic rows: {len(analytic):,}",
        f"Raw unique IDs: {projects['id'].nunique():,}",
        f"CSV repairs: {repairs}",
        "Instrument families: " + ", ".join(f"{row.instrument_family}={row.n}" for row in class_totals.itertuples()),
        "Excluded predictor codes: fundingScheme, masterCall, subCall, topics, legalBasis, id, acronym, title",
        "Status: GO",
    ]
    (paths["diagnostics"] / "audit_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
