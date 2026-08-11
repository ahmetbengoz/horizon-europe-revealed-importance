from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyBboxPatch
from scipy.stats import kruskal, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from common import (
    INSTRUMENT_ORDER,
    NUMERIC_FEATURES,
    SEED,
    ensure_dirs,
    holm_adjust,
)


PALETTE = {
    "MSCA": "#0072B2",
    "ERC": "#E69F00",
    "RIA": "#009E73",
    "CSA": "#CC79A7",
    "IA": "#D55E00",
    "EIC": "#56B4E9",
}

DISPLAY = {
    "ec_contribution": "EU contribution (EUR)",
    "duration_months": "Duration (months)",
    "consortium_size": "Organisations",
    "country_count": "Countries",
    "funding_rate": "Funding rate",
    "share_hes": "Higher-education share",
    "share_prc": "Private-sector share",
    "share_rec": "Research-organisation share",
    "euroscivoc_domains": "EuroSciVoc domains",
    "objective_tokens": "Objective length (tokens)",
    "keyword_count": "Keywords",
}

SELECTED_RAW = [
    "ec_contribution",
    "duration_months",
    "consortium_size",
    "country_count",
    "funding_rate",
    "share_hes",
    "share_prc",
    "euroscivoc_domains",
    "objective_tokens",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate descriptive and multivariate instrument differentiation.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--permutations", type=int, default=999)
    return parser.parse_args()


def formatted_median_iqr(values: pd.Series, money: bool = False) -> str:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    median, q1, q3 = clean.median(), clean.quantile(0.25), clean.quantile(0.75)
    if money:
        return f"{median / 1_000_000:.2f} ({q1 / 1_000_000:.2f}-{q3 / 1_000_000:.2f})"
    if median >= 100:
        return f"{median:.0f} ({q1:.0f}-{q3:.0f})"
    return f"{median:.2f} ({q1:.2f}-{q3:.2f})"


def omnibus_tests(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    features = list(dict.fromkeys(NUMERIC_FEATURES + SELECTED_RAW))
    for feature in features:
        groups = [
            pd.to_numeric(data.loc[data["instrument_family"] == family, feature], errors="coerce").dropna()
            for family in INSTRUMENT_ORDER
        ]
        combined = pd.concat(groups, ignore_index=True)
        if combined.nunique(dropna=True) < 2:
            h_stat, p_value = 0.0, 1.0
        else:
            h_stat, p_value = kruskal(*groups)
        n = sum(len(group) for group in groups)
        k = len(groups)
        epsilon_sq = max(0.0, (h_stat - k + 1) / (n - k))
        rows.append({
            "feature": feature,
            "label": DISPLAY.get(feature, feature.replace("_", " ").title()),
            "H": h_stat,
            "p_value": p_value,
            "epsilon_squared": epsilon_sq,
            "n": n,
        })
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_adjust(result["p_value"])
    result["effect_interpretation"] = pd.cut(
        result["epsilon_squared"],
        bins=[-np.inf, 0.01, 0.06, 0.14, np.inf],
        labels=["negligible", "small", "moderate", "large"],
        right=False,
    ).astype(str)
    return result.sort_values("epsilon_squared", ascending=False)


def pairwise_tests(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in SELECTED_RAW:
        for first, second in combinations(INSTRUMENT_ORDER, 2):
            x = pd.to_numeric(data.loc[data["instrument_family"] == first, feature], errors="coerce").dropna()
            y = pd.to_numeric(data.loc[data["instrument_family"] == second, feature], errors="coerce").dropna()
            u_stat, p_value = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
            rank_biserial = 2 * u_stat / (len(x) * len(y)) - 1
            rows.append({
                "feature": feature,
                "family_1": first,
                "family_2": second,
                "n_1": len(x),
                "n_2": len(y),
                "median_1": x.median(),
                "median_2": y.median(),
                "rank_biserial": rank_biserial,
                "abs_rank_biserial": abs(rank_biserial),
                "p_value": p_value,
            })
    result = pd.DataFrame(rows)
    result["p_holm_within_feature"] = result.groupby("feature")["p_value"].transform(holm_adjust)
    return result


def robust_matrix(data: pd.DataFrame) -> np.ndarray:
    numeric = data[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan)
    imputed = SimpleImputer(strategy="median").fit_transform(numeric)
    scaled = RobustScaler(quantile_range=(25, 75)).fit_transform(imputed)
    scaled = np.clip(scaled, -8, 8)
    return scaled - scaled.mean(axis=0, keepdims=True)


def pseudo_f_stat(x: np.ndarray, labels: np.ndarray, n_groups: int) -> tuple[float, float, float, float]:
    n = len(labels)
    total_ss = float(np.sum(x * x))
    sums = np.zeros((n_groups, x.shape[1]), dtype=float)
    np.add.at(sums, labels, x)
    counts = np.bincount(labels, minlength=n_groups).astype(float)
    means = sums / counts[:, None]
    between_ss = float(np.sum(counts[:, None] * means * means))
    within_ss = total_ss - between_ss
    pseudo_f = (between_ss / (n_groups - 1)) / (within_ss / (n - n_groups))
    r_squared = between_ss / total_ss
    return pseudo_f, r_squared, between_ss, within_ss


def permanova(data: pd.DataFrame, permutations: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = robust_matrix(data)
    labels = pd.Categorical(data["instrument_family"], categories=INSTRUMENT_ORDER).codes
    observed_f, r_squared, between_ss, within_ss = pseudo_f_stat(x, labels, len(INSTRUMENT_ORDER))
    rng = np.random.default_rng(SEED)
    strata = data["start_year"].to_numpy()
    rows = []
    for scheme in ["unrestricted", "within_start_year"]:
        permuted = np.empty(permutations, dtype=float)
        for index in range(permutations):
            if scheme == "unrestricted":
                permuted_labels = rng.permutation(labels)
            else:
                permuted_labels = labels.copy()
                for year in np.unique(strata):
                    mask = strata == year
                    permuted_labels[mask] = rng.permutation(labels[mask])
            permuted[index] = pseudo_f_stat(x, permuted_labels, len(INSTRUMENT_ORDER))[0]
        rows.append({
            "permutation_scheme": scheme,
            "n": len(data),
            "dimensions": x.shape[1],
            "groups": len(INSTRUMENT_ORDER),
            "pseudo_F": observed_f,
            "R_squared": r_squared,
            "between_ss": between_ss,
            "within_ss": within_ss,
            "permutations": permutations,
            "p_value": (1 + np.sum(permuted >= observed_f)) / (permutations + 1),
        })
    result = pd.DataFrame(rows)

    centroids = np.vstack([x[labels == index].mean(axis=0) for index in range(len(INSTRUMENT_ORDER))])
    within_distances = np.linalg.norm(x - centroids[labels], axis=1)
    pair_rows = []
    for first, second in combinations(range(len(INSTRUMENT_ORDER)), 2):
        pair_rows.append({
            "family_1": INSTRUMENT_ORDER[first],
            "family_2": INSTRUMENT_ORDER[second],
            "centroid_distance": float(np.linalg.norm(centroids[first] - centroids[second])),
        })
    pairwise = pd.DataFrame(pair_rows)
    result["mean_within_centroid_distance"] = within_distances.mean()
    result["mean_between_centroid_distance"] = pairwise["centroid_distance"].mean()
    result["between_to_within_ratio"] = result["mean_between_centroid_distance"] / result["mean_within_centroid_distance"]
    return result, pairwise


def make_workflow_figure(path: Path, primary_n: int, provisional_n: int) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.02, f"Primary cohort\n{primary_n:,} projects (2021-2025)"),
        (0.22, "Role audit\nRemove identifiers and call codes"),
        (0.42, "Portfolio features\nScale, collaboration, mix, theme, text"),
        (0.62, "Differentiation tests\nEffects, PERMANOVA, classification"),
        (0.82, "Evaluation diagnostic\nMagnitude, stability, interpretation"),
    ]
    for index, (x, label) in enumerate(boxes):
        patch = FancyBboxPatch(
            (x, 0.34), 0.16, 0.34,
            boxstyle="round,pad=0.018,rounding_size=0.02",
            facecolor="#F3F7FA", edgecolor="#2F5597", linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + 0.08, 0.51, label, ha="center", va="center", fontsize=9.5, color="#1F2937")
        if index < len(boxes) - 1:
            ax.annotate("", xy=(x + 0.20, 0.51), xytext=(x + 0.16, 0.51),
                        arrowprops=dict(arrowstyle="->", color="#2F5597", lw=1.7))
    ax.text(0.5, 0.86, "Leakage-resistant evaluation of funding-instrument differentiation",
            ha="center", va="center", fontsize=14, weight="bold", color="#16324F")
    ax.text(0.5, 0.14, f"{provisional_n:,} projects starting in 2026-2027 are reserved for a forward sensitivity test; no causal selection effect is identified.",
            ha="center", va="center", fontsize=9, color="#4B5563")
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_heatmap(data: pd.DataFrame, path: Path) -> None:
    selected = ["log_ec_contribution", "duration_months", "log_consortium_size", "log_country_count",
                "share_hes", "share_prc", "euroscivoc_domains", "log_objective_tokens"]
    matrix = data.groupby("instrument_family", observed=True)[selected].median().reindex(INSTRUMENT_ORDER)
    standardized = (matrix - data[selected].median()) / data[selected].apply(lambda s: s.quantile(.75) - s.quantile(.25)).replace(0, 1)
    standardized = standardized.clip(-3, 3)
    labels = [
        "EU contribution", "Duration", "Consortium size", "Country count",
        "Higher-education share", "Private-sector share", "Thematic domains", "Objective length",
    ]
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    image = ax.imshow(standardized.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-2.5, vmax=2.5)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=35, ha="right")
    ax.set_yticks(range(len(INSTRUMENT_ORDER)), labels=INSTRUMENT_ORDER)
    for row in range(len(INSTRUMENT_ORDER)):
        for column in range(len(labels)):
            value = standardized.iloc[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 1.2 else "black", fontsize=8)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.82)
    colorbar.set_label("Median relative to pooled IQR")
    ax.set_title("Standardized portfolio profiles by instrument family", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_pca(data: pd.DataFrame, path: Path) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    indices = []
    for family in INSTRUMENT_ORDER:
        available = data.index[data["instrument_family"] == family].to_numpy()
        indices.extend(rng.choice(available, size=min(700, len(available)), replace=False))
    sample = data.loc[indices].copy()
    x = robust_matrix(sample)
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(x)
    sample["PC1"] = coords[:, 0]
    sample["PC2"] = coords[:, 1]

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    for family in INSTRUMENT_ORDER:
        subset = sample[sample["instrument_family"] == family]
        color = PALETTE[family]
        ax.scatter(subset["PC1"], subset["PC2"], s=8, alpha=0.17, color=color, label=family, rasterized=True)
        center = subset[["PC1", "PC2"]].mean().to_numpy()
        cov = np.cov(subset[["PC1", "PC2"]].to_numpy(), rowvar=False)
        values, vectors = np.linalg.eigh(cov)
        order = values.argsort()[::-1]
        values, vectors = values[order], vectors[:, order]
        angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
        width, height = 2 * np.sqrt(values * 4.605)  # approximate 90% ellipse
        ax.add_patch(Ellipse(center, width, height, angle=angle, facecolor="none", edgecolor=color, lw=1.6))
        ax.scatter(*center, s=60, color=color, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color="#D1D5DB", lw=0.7)
    ax.axvline(0, color="#D1D5DB", lw=0.7)
    ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% variance)")
    ax.set_title("Portfolio separation in leakage-controlled feature space", fontsize=13, weight="bold")
    ax.legend(ncol=3, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pd.DataFrame({
        "component": ["PC1", "PC2"],
        "explained_variance_ratio": pca.explained_variance_ratio_,
    })


def main() -> None:
    args = parse_args()
    paths = ensure_dirs(args.project_root)
    all_data = pd.read_csv(paths["processed"] / "analytic_dataset.csv")
    all_data["instrument_family"] = pd.Categorical(all_data["instrument_family"], INSTRUMENT_ORDER, ordered=True)
    data = all_data[all_data["start_year"] <= 2025].copy()
    provisional = all_data[all_data["start_year"] >= 2026].copy()

    descriptive_numeric = data.groupby("instrument_family", observed=True)[SELECTED_RAW].agg(["count", "median", "quantile"])
    formatted_rows = []
    for family in INSTRUMENT_ORDER:
        row = {"instrument_family": family, "n": int((data["instrument_family"] == family).sum())}
        for feature in SELECTED_RAW:
            row[DISPLAY[feature]] = formatted_median_iqr(
                data.loc[data["instrument_family"] == family, feature], money=feature == "ec_contribution"
            )
        formatted_rows.append(row)
    formatted = pd.DataFrame(formatted_rows)

    omnibus = omnibus_tests(data)
    pairwise = pairwise_tests(data)
    permanova_result, centroid_distances = permanova(data, args.permutations)

    family_counts = data["instrument_family"].value_counts(sort=False).rename_axis("instrument_family").reset_index(name="n")
    family_counts["share_pct"] = 100 * family_counts["n"] / len(data)
    year_counts = pd.crosstab(data["instrument_family"], data["start_year"]).reindex(INSTRUMENT_ORDER)

    family_counts.to_csv(paths["tables"] / "Table_1a_instrument_families.csv", index=False)
    year_counts.to_csv(paths["tables"] / "Table_1b_start_years.csv")
    pd.DataFrame([
        {"cohort": "Primary (start year 2021-2025)", "n": len(data), "role": "Description, omnibus tests, PERMANOVA, random cross-validation"},
        {"cohort": "Provisional forward cohort (start year 2026-2027)", "n": len(provisional), "role": "Sensitivity analysis only"},
    ]).to_csv(paths["tables"] / "Table_1c_cohort_roles.csv", index=False)
    formatted.to_csv(paths["tables"] / "Table_2a_portfolio_profiles_formatted.csv", index=False)
    data.groupby("instrument_family", observed=True)[SELECTED_RAW].quantile([.25, .5, .75]).unstack().to_csv(
        paths["tables"] / "Table_2b_portfolio_profile_quartiles.csv"
    )
    omnibus.to_csv(paths["tables"] / "Table_3_omnibus_effects.csv", index=False)
    permanova_result.to_csv(paths["tables"] / "Table_4a_permanova.csv", index=False)
    centroid_distances.to_csv(paths["tables"] / "Table_4b_centroid_distances.csv", index=False)
    pairwise.to_csv(paths["supplementary"] / "Table_S1_pairwise_effects.csv", index=False)

    make_workflow_figure(paths["figures"] / "Figure_1_workflow.png", len(data), len(provisional))
    make_heatmap(data, paths["figures"] / "Figure_2_portfolio_heatmap.png")
    pca_summary = make_pca(data, paths["figures"] / "Figure_3_pca_separation.png")
    pca_summary.to_csv(paths["supplementary"] / "Table_S2_pca_summary.csv", index=False)

    print(f"Primary cohort: {len(data):,}; provisional sensitivity cohort: {len(provisional):,}")
    print(f"Omnibus tests: {len(omnibus)} features; Holm-significant={(omnibus['p_holm'] < .05).sum()}")
    print(permanova_result.to_string(index=False))
    print("Largest effects:")
    print(omnibus[["feature", "epsilon_squared", "p_holm"]].head(10).to_string(index=False))
    print("Status: GO" if permanova_result.loc[0, "R_squared"] >= .10 else "Status: REVISION REQUIRED")


if __name__ == "__main__":
    main()
