from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from common import CATEGORICAL_FEATURES, FEATURE_GROUPS, INSTRUMENT_ORDER, NUMERIC_FEATURES, SEED, ensure_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Robustness checks for instrument-family classification.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    return parser.parse_args()


def model_pipeline(numeric: list[str], categorical: list[str], balanced: bool = True) -> Pipeline:
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ], remainder="drop")
    classifier = HistGradientBoostingClassifier(
        learning_rate=.08,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=.1,
        class_weight="balanced" if balanced else None,
        random_state=SEED,
    )
    return Pipeline([("preprocess", prep), ("classifier", classifier)])


def evaluate(
    data: pd.DataFrame,
    specification: str,
    train_mask: pd.Series,
    test_mask: pd.Series,
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    balanced: bool = True,
) -> tuple[dict[str, object], pd.DataFrame]:
    numeric = numeric or NUMERIC_FEATURES
    categorical = categorical if categorical is not None else CATEGORICAL_FEATURES
    columns = numeric + categorical
    train = data[train_mask].copy()
    test = data[test_mask].copy()
    model = model_pipeline(numeric, categorical, balanced=balanced)
    model.fit(train[columns], train["instrument_family"].astype(str))
    probabilities = model.predict_proba(test[columns])
    predicted = model.predict(test[columns])
    truth = test["instrument_family"].astype(str)
    row = {
        "specification": specification,
        "train_n": len(train),
        "test_n": len(test),
        "n_classes": truth.nunique(),
        "macro_f1": f1_score(truth, predicted, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
        "log_loss": log_loss(truth, probabilities, labels=model.classes_),
        "class_weight": "balanced" if balanced else "none",
    }
    labels = [label for label in INSTRUMENT_ORDER if label in set(truth)]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0
    )
    class_rows = pd.DataFrame({
        "specification": specification,
        "instrument_family": labels,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })
    print(f"{specification}: macro-F1={row['macro_f1']:.4f}, balanced accuracy={row['balanced_accuracy']:.4f}")
    return row, class_rows


def main() -> None:
    args = parse_args()
    paths = ensure_dirs(args.project_root)
    data = pd.read_csv(paths["processed"] / "analytic_dataset.csv")
    data["instrument_family"] = pd.Categorical(data["instrument_family"], INSTRUMENT_ORDER, ordered=True)
    rows: list[dict[str, object]] = []
    class_frames: list[pd.DataFrame] = []

    primary_train = data["start_year"] <= 2024
    primary_test = data["start_year"] == 2025
    row, classes = evaluate(data, "Primary 2025 holdout", primary_train, primary_test)
    rows.append(row); class_frames.append(classes)
    row, classes = evaluate(data, "No class weighting", primary_train, primary_test, balanced=False)
    rows.append(row); class_frames.append(classes)

    active = data["status"].isin(["SIGNED", "CLOSED"])
    row, classes = evaluate(data, "Exclude terminated projects", primary_train & active, primary_test & active)
    rows.append(row); class_frames.append(classes)

    contribution_limit = data.loc[primary_train, "ec_contribution"].quantile(.99)
    cost_limit = data.loc[primary_train, "total_cost"].quantile(.99)
    trimmed = data["ec_contribution"].le(contribution_limit) & (
        data["total_cost"].isna() | data["total_cost"].le(cost_limit)
    )
    row, classes = evaluate(data, "Trim top 1% financial outliers", primary_train & trimmed, primary_test & trimmed)
    rows.append(row); class_frames.append(classes)

    complete_text = data["objective_missing"].eq(0) & data["keywords_missing"].eq(0)
    row, classes = evaluate(data, "Complete objective and keyword fields", primary_train & complete_text, primary_test & complete_text)
    rows.append(row); class_frames.append(classes)

    finance_complete = data["funding_rate"].notna()
    row, classes = evaluate(data, "Complete financial fields", primary_train & finance_complete, primary_test & finance_complete)
    rows.append(row); class_frames.append(classes)

    non_finance_groups = [group for group in FEATURE_GROUPS if group != "Finance and scale"]
    non_finance_columns = [feature for group in non_finance_groups for feature in FEATURE_GROUPS[group]]
    non_finance_numeric = [feature for feature in non_finance_columns if feature != "coordinator_activity"]
    row, classes = evaluate(
        data, "Non-financial structure only", primary_train, primary_test,
        numeric=non_finance_numeric, categorical=["coordinator_activity"],
    )
    rows.append(row); class_frames.append(classes)

    no_annotations_groups = [group for group in FEATURE_GROUPS if group != "Thematic orientation"]
    no_annotations_columns = [feature for group in no_annotations_groups for feature in FEATURE_GROUPS[group]]
    no_annotations_numeric = [feature for feature in no_annotations_columns if feature != "coordinator_activity"]
    row, classes = evaluate(
        data, "Exclude derived thematic annotations", primary_train, primary_test,
        numeric=no_annotations_numeric, categorical=["coordinator_activity"],
    )
    rows.append(row); class_frames.append(classes)

    collaborative_families = ["RIA", "CSA", "IA", "EIC"]
    collaborative = data["instrument_family"].isin(collaborative_families)
    row, classes = evaluate(
        data, "Collaborative-family subset (RIA/CSA/IA/EIC)",
        primary_train & collaborative, primary_test & collaborative,
    )
    rows.append(row); class_frames.append(classes)

    row, classes = evaluate(data, "Rolling 2024 holdout", data["start_year"] <= 2023, data["start_year"] == 2024)
    rows.append(row); class_frames.append(classes)
    row, classes = evaluate(data, "Provisional 2026-2027 holdout", primary_train, data["start_year"] >= 2026)
    rows.append(row); class_frames.append(classes)

    robustness = pd.DataFrame(rows)
    primary_score = robustness.loc[robustness["specification"] == "Primary 2025 holdout", "macro_f1"].iloc[0]
    robustness["macro_f1_change_from_primary"] = robustness["macro_f1"] - primary_score
    per_class = pd.concat(class_frames, ignore_index=True)

    robustness.to_csv(paths["tables"] / "Table_7_robustness.csv", index=False)
    per_class.to_csv(paths["supplementary"] / "Table_S5_robustness_per_class.csv", index=False)
    print("Status: GO" if robustness.loc[robustness["specification"].str.startswith("Collaborative"), "macro_f1"].iloc[0] >= .60 else "Status: REVISION REQUIRED")


if __name__ == "__main__":
    main()
