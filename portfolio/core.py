from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FAMILIES = ["MSCA", "ERC", "RIA", "CSA", "IA", "EIC"]
DOMAINS = [
    "natural sciences", "engineering and technology", "medical and health sciences",
    "agricultural sciences", "social sciences", "humanities",
]
SCHEMES = {
    "HORIZON-ERC": "ERC", "HORIZON-ERC-POC": "ERC", "HORIZON-ERC-SYG": "ERC",
    "HORIZON-RIA": "RIA", "HORIZON-JU-RIA": "RIA",
    "HORIZON-IA": "IA", "HORIZON-JU-IA": "IA",
    "HORIZON-CSA": "CSA", "HORIZON-JU-CSA": "CSA",
    "HORIZON-EIC": "EIC", "HORIZON-EIC-ACC": "EIC", "HORIZON-EIC-ACC-BF": "EIC",
}
MSCA_SCHEMES = {
    "HORIZON-TMA-MSCA-PF-EF", "HORIZON-TMA-MSCA-PF-GF", "HORIZON-TMA-MSCA-DN",
    "HORIZON-TMA-MSCA-DN-ID", "HORIZON-TMA-MSCA-DN-JD", "HORIZON-TMA-MSCA-SE",
    "HORIZON-TMA-MSCA-Cofund-D", "HORIZON-TMA-MSCA-Cofund-P", "HORIZON-TMA-MSCA-Cofund-CE",
}


def family_for(scheme: str) -> str | None:
    return "MSCA" if scheme in MSCA_SCHEMES else SCHEMES.get(scheme)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_projects(bundle: zipfile.ZipFile) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repair surplus delimiters in objective/keywords; reject ambiguous rows.

    Header positions are discovered rather than assumed. Leading metadata and
    trailing metadata must both pass structural checks after a proposed repair.
    Short records are never padded silently.
    """
    rows, repairs = [], []
    with io.TextIOWrapper(bundle.open("project.csv"), encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=";", quotechar='"')
        header = next(reader)
        required = {"id", "objective", "fundingScheme", "startDate", "endDate", "rcn"}
        if not required.issubset(header) or len(header) != len(set(header)):
            raise ValueError("Unexpected project.csv schema")
        objective_at = header.index("objective")
        expected_tail = ["contentUpdateDate", "rcn", "grantDoi", "keywords", "Human-validated", "legalBasis"]
        if header[objective_at + 1:] != expected_tail:
            raise ValueError("Changed trailing project.csv schema; inspect the export")
        for logical_record, original in enumerate(reader, start=2):
            row = original
            if len(row) < len(header):
                raise ValueError(f"Short project record {logical_record}; manual investigation required")
            if len(row) > len(header):
                anchors = [j for j in range(objective_at+1, len(row)-4)
                           if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", row[j])
                           and row[j+1].isdigit() and row[j+2] in {"", f"10.3030/{row[0]}"}]
                if len(anchors) != 1 or row[-2] not in {"true", "false", "NA", ""}:
                    raise ValueError(f"Ambiguous surplus delimiters at record {logical_record}")
                j = anchors[0]
                objective_fragments = j-objective_at
                keyword_fragments = len(row)-2-(j+3)
                row = (row[:objective_at] + [";".join(row[objective_at:j])] + row[j:j+3]
                       + [";".join(row[j+3:-2])] + row[-2:])
                repairs.append({"logical_record": logical_record, "project_id": row[0],
                                "surplus_fragments": len(original) - len(header),
                                "objective_fragments": objective_fragments,
                                "keyword_fragments": keyword_fragments,
                                "repair": "metadata-anchored objective and keyword reconstruction"})
            rec = dict(zip(header, row))
            if len(row) != len(header) or not rec["id"].isdigit() or not rec["rcn"].isdigit():
                raise ValueError(f"Invalid project metadata at record {logical_record}")
            for date_field in ["startDate", "endDate"]:
                if rec[date_field] and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", rec[date_field]):
                    raise ValueError(f"Invalid {date_field} at record {logical_record}")
            rows.append(row)
    result = pd.DataFrame(rows, columns=header)
    if result["id"].duplicated().any():
        raise ValueError("Duplicate project IDs; refusing an implicit selection")
    return result, pd.DataFrame(repairs, columns=["logical_record", "project_id", "surplus_fragments", "objective_fragments", "keyword_fragments", "repair"])


def read_csv(bundle: zipfile.ZipFile, name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(bundle.open(name), sep=";", dtype=str, keep_default_na=False, **kwargs)


def euro_number(series: pd.Series) -> pd.Series:
    def convert(value: str) -> float:
        value = str(value).strip().replace(" ", "").replace("€", "")
        if "," in value:
            value = value.replace(".", "").replace(",", ".")
        try:
            return float(value)
        except ValueError:
            return np.nan
    return series.map(convert).astype(float)


def subtype_for(scheme: str, call: str) -> str:
    if scheme.startswith("HORIZON-ERC"):
        return {"HORIZON-ERC": "ERC frontier grants", "HORIZON-ERC-POC": "ERC Proof of Concept",
                "HORIZON-ERC-SYG": "ERC Synergy"}[scheme]
    if scheme in MSCA_SCHEMES:
        if "-PF-" in scheme:
            return "MSCA postdoctoral fellowships"
        if "-DN" in scheme:
            return "MSCA doctoral networks"
        if "-SE" in scheme:
            return "MSCA staff exchanges"
        return "MSCA cofund"
    if SCHEMES.get(scheme) == "EIC":
        if "PATHFINDER" in call.upper():
            return "EIC Pathfinder"
        if "TRANSITION" in call.upper():
            return "EIC Transition"
        if "ACCELERATOR" in call.upper():
            return "EIC Accelerator"
        return "EIC unresolved subtype"
    return scheme


def build_projects(bundle: zipfile.ZipFile, start_year: int = 2021, end_year: int = 2025):
    raw, repairs = read_projects(bundle)
    frame = raw.copy()
    frame["family"] = frame["fundingScheme"].map(family_for)
    frame["start_date"] = pd.to_datetime(frame["startDate"], errors="coerce")
    frame["end_date"] = pd.to_datetime(frame["endDate"], errors="coerce")
    frame["start_year"] = frame["start_date"].dt.year
    frame["grant_eur"] = euro_number(frame["ecMaxContribution"])
    frame["total_cost_eur"] = euro_number(frame["totalCost"])
    frame["duration_months"] = (frame["end_date"] - frame["start_date"]).dt.days / 30.4375
    checks = [
        ("all raw records", pd.Series(True, index=frame.index)),
        ("Horizon scheme codes only (Euratom excluded)", frame["fundingScheme"].str.startswith("HORIZON-")),
        ("six mapped descriptive families", frame["family"].notna()),
        (f"project starts {start_year}-{end_year}", frame["start_year"].between(start_year, end_year)),
    ]
    mask = pd.Series(True, index=frame.index)
    audit = []
    for reason, rule in checks:
        before = int(mask.sum())
        mask &= rule
        audit.append({"stage": reason, "remaining_n": int(mask.sum()), "excluded_at_stage_n": before-int(mask.sum())})
    frame = frame.loc[mask].copy()
    # Financial or duration missingness does not exclude a project from thematic analysis.
    frame.loc[frame["grant_eur"].lt(0), "grant_eur"] = np.nan
    # A zero totalCost is not evidence that a unit-funded fellowship costs zero.
    frame.loc[frame["total_cost_eur"].le(0), "total_cost_eur"] = np.nan
    frame.loc[frame["duration_months"].le(0), "duration_months"] = np.nan
    frame["subtype"] = [subtype_for(s, c) for s, c in zip(frame["fundingScheme"], frame["masterCall"])]
    frame["call_year"] = pd.to_numeric(frame["masterCall"].str.extract(r"(20\d{2})", expand=False), errors="coerce")
    direct_cluster = frame["masterCall"].str.extract(r"^HORIZON-(CL[2-6]|HLTH)-", expand=False).replace({"HLTH": "CL1"})
    frame["cluster"] = direct_cluster
    frame["cluster_call_year"] = direct_cluster.fillna("") + ":" + frame["call_year"].astype("Int64").astype(str)
    frame.loc[frame["cluster"].isna() | frame["call_year"].isna(), "cluster_call_year"] = ""
    frame["human_validated"] = frame["Human-validated"].eq("true")
    frame = frame.set_index("id", drop=False)
    return frame, raw, repairs, pd.DataFrame(audit)


def organisation_profiles(bundle: zipfile.ZipFile, ids: pd.Index):
    keep = ["projectID", "organisationID", "role", "activityType", "country", "active", "endOfParticipation"]
    org = read_csv(bundle, "organization.csv", usecols=keep)
    org = org[org["projectID"].isin(ids)].copy()
    if org["organisationID"].eq("").any():
        raise ValueError("Missing organisation ID; participant counts are ambiguous")
    org["role"] = org["role"].str.lower()
    if not set(org["role"]).issubset({"coordinator", "participant", "associatedpartner", "thirdparty"}):
        raise ValueError("New organisation roles require an explicit inclusion rule")
    org["beneficiary"] = org["role"].isin(["coordinator", "participant"])
    if not set(org["endOfParticipation"]).issubset({"true", "false", ""}):
        raise ValueError("Unexpected endOfParticipation flags")
    not_ended = org["endOfParticipation"].eq("false")
    contradictions = org.groupby(["projectID", "organisationID"]).agg(
        role_variants=("role", "nunique"), type_variants=("activityType", "nunique"),
        country_variants=("country", "nunique"))
    audit = pd.DataFrame([
        {"metric": "organisation rows", "value": len(org)},
        {"metric": "duplicate project-organisation pairs", "value": org.duplicated(["projectID", "organisationID"]).sum()},
        {"metric": "conflicting activity types", "value": contradictions["type_variants"].gt(1).sum()},
        {"metric": "conflicting countries", "value": contradictions["country_variants"].gt(1).sum()},
        {"metric": "missing active-field rows (not interpreted)", "value": org["active"].eq("").sum()},
        {"metric": "participation marked ended rows", "value": org["endOfParticipation"].eq("true").sum()},
        {"metric": "missing endOfParticipation rows", "value": org["endOfParticipation"].eq("").sum()},
    ])
    if contradictions[["type_variants", "country_variants"]].gt(1).any().any():
        raise ValueError("Conflicting organisation attributes; inspect rather than pick a row")
    # Primary summaries cover all reported beneficiaries, including ended participation.
    # Retaining beneficiaries not marked as ended is a labelled sensitivity.
    # The entirely empty active field is never interpreted as true or false.
    result = pd.DataFrame(index=ids)
    for label, rows in [("beneficiary", org[org["beneficiary"]]), ("all_participant", org),
                        ("not_ended_beneficiary", org[org["beneficiary"] & not_ended])]:
        rows = rows.drop_duplicates(["projectID", "organisationID"])
        n = rows.groupby("projectID")["organisationID"].nunique()
        result[f"{label}_n"] = n.reindex(ids)
        result[f"{label}_country_n"] = rows[rows["country"].ne("")].groupby("projectID")["country"].nunique().reindex(ids)
        valid_type = rows["activityType"].isin(["HES", "PRC", "REC", "PUB", "OTH"])
        known = rows[valid_type]
        result[f"{label}_prc_share"] = known.assign(flag=known["activityType"].eq("PRC")).groupby("projectID")["flag"].mean().reindex(ids)
        result[f"{label}_type_unknown_share"] = rows.assign(flag=~valid_type).groupby("projectID")["flag"].mean().reindex(ids)
    return result, audit


@dataclass
class Themes:
    domain: pd.DataFrame
    field: pd.DataFrame
    presence: pd.DataFrame
    leaf_weighted_domain: pd.DataFrame
    flat_field: pd.DataFrame
    assignments: pd.DataFrame


def build_themes(bundle: zipfile.ZipFile, ids: pd.Index) -> Themes:
    esv = read_csv(bundle, "euroSciVoc.csv")
    esv = esv[esv["projectID"].isin(ids)].drop_duplicates(["projectID", "euroSciVocCode"]).copy()
    parts = esv["euroSciVocPath"].str.strip("/").str.split("/")
    esv["domain"] = parts.str[0]
    esv["field"] = parts.map(lambda p: "/".join(p[:2]) if len(p) >= 2 else "")
    if not set(esv["domain"]).issubset(DOMAINS):
        raise ValueError("Unrecognised EuroSciVoc first/second level; inspect the taxonomy")
    distinct_domains = esv[["projectID", "domain"]].drop_duplicates()
    domain_presence = pd.crosstab(distinct_domains["projectID"], distinct_domains["domain"]).reindex(columns=DOMAINS, fill_value=0).reindex(index=ids)
    # Missing classification is NaN, never a zero vector. Absent fields in a
    # classified project are genuine zeros.
    domain_presence.loc[domain_presence.notna().any(axis=1)] = domain_presence.loc[domain_presence.notna().any(axis=1)].fillna(0)
    domain = domain_presence.div(domain_presence.sum(axis=1, min_count=1), axis=0)
    pairs = esv[["projectID", "domain", "field"]].drop_duplicates()
    has_specific = pairs["field"].ne("").groupby([pairs["projectID"], pairs["domain"]]).transform("any")
    pairs = pairs[pairs["field"].ne("") | ~has_specific].copy()
    unspecified = pairs["field"].eq("")
    pairs.loc[unspecified, "field"] = pairs.loc[unspecified, "domain"] + "/[unspecified second-level field]"
    pairs["n_domains"] = pairs["projectID"].map(distinct_domains.groupby("projectID").size())
    pairs["n_fields_in_domain"] = pairs.groupby(["projectID", "domain"])["field"].transform("size")
    pairs["weight"] = 1 / (pairs["n_domains"] * pairs["n_fields_in_domain"])
    field = pairs.pivot(index="projectID", columns="field", values="weight").fillna(0).reindex(ids)
    flat = pd.crosstab(pairs["projectID"], pairs["field"]).reindex(ids)
    flat = flat.div(flat.sum(axis=1, min_count=1), axis=0)
    leaf = pd.crosstab(esv["projectID"], esv["domain"]).reindex(columns=DOMAINS, fill_value=0).reindex(index=ids)
    leaf = leaf.div(leaf.sum(axis=1, min_count=1), axis=0)
    for matrix in [domain, field, flat, leaf]:
        tagged = matrix.notna().any(axis=1)
        if not np.allclose(matrix.loc[tagged].sum(axis=1), 1):
            raise AssertionError("Project theme masses must equal one")
    return Themes(domain, field, domain_presence, leaf, flat, esv)


def overlap(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.shape != q.shape or not np.isclose(p.sum(), 1) or not np.isclose(q.sum(), 1):
        raise ValueError("Overlap needs two probability vectors with identical fields")
    if (p < -1e-12).any() or (q < -1e-12).any():
        raise ValueError("Negative theme masses")
    return float(np.minimum(p, q).sum())


def weighted_quantile(values, weights, quantile: float) -> float:
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return np.nan
    values, weights = values[ok], weights[ok]
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    cdf = np.cumsum(weights) / weights.sum()
    return float(values[min(np.searchsorted(cdf, quantile), len(values)-1)])


@dataclass
class MatchedPair:
    families: tuple[str, str]
    cells: pd.DataFrame
    ids: dict[str, pd.Index]
    stratum_weights: pd.Series
    project_weights: dict[str, pd.Series]


def common_support(projects: pd.DataFrame, themes: pd.DataFrame, pair: tuple[str, str],
                   stratum: str, min_total: int, min_classified: int) -> MatchedPair:
    subset = projects[projects["family"].isin(pair) & projects[stratum].fillna("").ne("")].copy()
    # Exact shared-call comparisons are confined to the main six cluster calls.
    if stratum in {"masterCall", "cluster_call_year"}:
        subset = subset[subset["cluster"].notna()]
    subset["tagged"] = themes.reindex(subset.index).notna().any(axis=1)
    counts = subset.groupby([stratum, "family"]).agg(total_n=("id", "size"), tagged_n=("tagged", "sum"))
    index = counts.index.get_level_values(0).unique()
    cells = pd.DataFrame(index=index)
    for fam in pair:
        fam_counts = counts.xs(fam, level="family") if fam in counts.index.get_level_values("family") else pd.DataFrame()
        for col in ["total_n", "tagged_n"]:
            cells[f"{fam}_{col}"] = fam_counts[col].reindex(index).fillna(0).astype(int) if len(fam_counts) else 0
    eligible = np.ones(len(cells), dtype=bool)
    for fam in pair:
        eligible &= cells[f"{fam}_total_n"].ge(min_total) & cells[f"{fam}_tagged_n"].ge(min_classified)
    cells["eligible"] = eligible
    cells.index.name = stratum
    pooled = cells.loc[eligible, [f"{f}_total_n" for f in pair]].sum(axis=1)
    target_weights = pooled / pooled.sum() if len(pooled) else pd.Series(dtype=float)
    cells["pooled_reference_weight"] = target_weights.reindex(index).fillna(0)
    ids, pweights = {}, {}
    for fam in pair:
        selected = subset[(subset["family"] == fam) & subset[stratum].isin(target_weights.index)].index
        ids[fam] = selected
        counts_per_cell = cells[f"{fam}_total_n"]
        pweights[fam] = subset.loc[selected, stratum].map(target_weights / counts_per_cell).astype(float)
    return MatchedPair(pair, cells.reset_index(), ids, target_weights, pweights)


def matched_theme_profiles(projects: pd.DataFrame, matrix: pd.DataFrame, matched: MatchedPair, stratum: str):
    if matched.stratum_weights.empty:
        return {}, np.nan
    profiles, cell_profiles = {}, {}
    for fam in matched.families:
        ids = matched.ids[fam]
        data = matrix.loc[ids].join(projects.loc[ids, stratum])
        means = data.groupby(stratum)[matrix.columns].mean().reindex(matched.stratum_weights.index)
        if means.isna().any().any():
            raise ValueError("Missing classification in an eligible comparison cell")
        cell_profiles[fam] = means
        profiles[fam] = means.mul(matched.stratum_weights, axis=0).sum(axis=0).to_numpy()
    a, b = matched.families
    within = np.minimum(cell_profiles[a].to_numpy(), cell_profiles[b].to_numpy()).sum(axis=1)
    return profiles, float(np.dot(matched.stratum_weights.to_numpy(), within))


def missing_share_bounds(observed_share: float, classified_n: int, total_n: int):
    """Worst-case marginal field-mass bounds; no missing-at-random assumption."""
    if not 0 <= classified_n <= total_n or total_n <= 0 or not 0 <= observed_share <= 1:
        raise ValueError("Invalid coverage or observed share")
    coverage = classified_n / total_n
    lower = coverage * observed_share
    return lower, lower + (1-coverage)
