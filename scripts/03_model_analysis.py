from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from common import (
    CATEGORICAL_FEATURES,
    FEATURE_GROUPS,
    INSTRUMENT_ORDER,
    NUMERIC_FEATURES,
    SEED,
    ensure_dirs,
)


PALETTE = {
    "MSCA": "#0072B2", "ERC": "#E69F00", "RIA": "#009E73",
    "CSA": "#CC79A7", "IA": "#D55E00", "EIC": "#56B4E9",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage-controlled classification and explainability analysis.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--importance-repeats", type=int, default=30)
    return parser.parse_args()


def preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scaler", RobustScaler(quantile_range=(25, 75))))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], remainder="drop", verbose_feature_names_out=False)


def make_model(name: str, numeric: list[str], categorical: list[str]) -> Pipeline:
    if name == "Majority baseline":
        classifier = DummyClassifier(strategy="most_frequent", random_state=SEED)
        scale = False
    elif name == "Logistic regression":
        classifier = LogisticRegression(
            solver="lbfgs", max_iter=2000, class_weight="balanced", random_state=SEED
        )
        scale = True
    elif name == "Random forest":
        classifier = RandomForestClassifier(
            n_estimators=350, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
        )
        scale = False
    elif name == "Extra Trees":
        classifier = ExtraTreesClassifier(
            n_estimators=350, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )
        scale = False
    elif name == "Histogram gradient boosting":
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=250, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=0.1,
            class_weight="balanced", random_state=SEED,
        )
        scale = False
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", preprocessor(numeric, categorical, scale)), ("classifier", classifier)])


def multiclass_brier(y_true: pd.Series | np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> float:
    mapping = {label: index for index, label in enumerate(classes)}
    one_hot = np.zeros_like(probabilities)
    for row, label in enumerate(y_true):
        one_hot[row, mapping[label]] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def top_label_ece(y_true: pd.Series | np.ndarray, probabilities: np.ndarray, classes: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    predicted = classes[probabilities.argmax(axis=1)]
    correct = predicted == np.asarray(y_true)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high) if low > 0 else (confidence >= low) & (confidence <= high)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def metrics(y_true: pd.Series | np.ndarray, predicted: np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "macro_f1": f1_score(y_true, predicted, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, predicted, average="macro", zero_division=0),
        "log_loss": log_loss(y_true, probabilities, labels=classes),
        "top_2_accuracy": top_k_accuracy_score(y_true, probabilities, k=2, labels=classes),
        "multiclass_brier": multiclass_brier(y_true, probabilities, classes),
        "top_label_ece": top_label_ece(y_true, probabilities, classes),
    }


def cross_validate_models(data: pd.DataFrame, folds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data["instrument_family"].astype(str)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    model_names = [
        "Majority baseline", "Logistic regression", "Random forest", "Extra Trees", "Histogram gradient boosting"
    ]
    rows = []
    for model_name in model_names:
        started = time.time()
        for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y), start=1):
            model = make_model(model_name, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
            model.fit(x.iloc[train_idx], y.iloc[train_idx])
            probabilities = model.predict_proba(x.iloc[test_idx])
            predicted = model.predict(x.iloc[test_idx])
            row = metrics(y.iloc[test_idx], predicted, probabilities, model.classes_)
            row.update({"model": model_name, "fold": fold})
            rows.append(row)
        print(f"CV complete: {model_name} ({time.time() - started:.1f}s)")
    detail = pd.DataFrame(rows)
    summary = detail.groupby("model").agg(
        n_folds=("fold", "count"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        log_loss_mean=("log_loss", "mean"),
        log_loss_sd=("log_loss", "std"),
        top_2_accuracy_mean=("top_2_accuracy", "mean"),
        top_label_ece_mean=("top_label_ece", "mean"),
    ).reset_index().sort_values("macro_f1_mean", ascending=False)
    return summary, detail


def temporal_evaluation(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train = data[data["start_year"] <= 2024]
    test_sets = {
        "2025 holdout": data[data["start_year"] == 2025],
        "2026-2027 provisional": data[data["start_year"] >= 2026],
    }
    model_names = [
        "Majority baseline", "Logistic regression", "Random forest", "Extra Trees", "Histogram gradient boosting"
    ]
    rows = []
    fitted = {}
    for model_name in model_names:
        model = make_model(model_name, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
        model.fit(train[feature_columns], train["instrument_family"].astype(str))
        fitted[model_name] = model
        for label, test in test_sets.items():
            probabilities = model.predict_proba(test[feature_columns])
            predicted = model.predict(test[feature_columns])
            row = metrics(test["instrument_family"].astype(str), predicted, probabilities, model.classes_)
            row.update({
                "model": model_name,
                "test_period": label,
                "train_years": "2021-2024",
                "train_n": len(train),
                "test_n": len(test),
            })
            rows.append(row)
        print(f"Temporal evaluation complete: {model_name}")
    return pd.DataFrame(rows), fitted


def per_class_metrics(y_true: pd.Series, predicted: np.ndarray, label: str, model_name: str) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predicted, labels=INSTRUMENT_ORDER, zero_division=0
    )
    return pd.DataFrame({
        "model": model_name,
        "test_period": label,
        "instrument_family": INSTRUMENT_ORDER,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })


def grouped_permutation_importance(
    model: Pipeline, test: pd.DataFrame, repeats: int
) -> pd.DataFrame:
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    x = test[feature_columns].copy()
    y = test["instrument_family"].astype(str)
    baseline = f1_score(y, model.predict(x), average="macro", zero_division=0)
    rng = np.random.default_rng(SEED)
    rows = []
    for group_name, group_columns in FEATURE_GROUPS.items():
        usable = [column for column in group_columns if column in x.columns]
        for repeat in range(repeats):
            permuted = x.copy()
            order = rng.permutation(len(permuted))
            permuted.loc[:, usable] = permuted[usable].to_numpy()[order]
            score = f1_score(y, model.predict(permuted), average="macro", zero_division=0)
            rows.append({
                "feature_group": group_name,
                "repeat": repeat + 1,
                "baseline_macro_f1": baseline,
                "permuted_macro_f1": score,
                "macro_f1_drop": baseline - score,
            })
        print(f"Permutation importance complete: {group_name}")
    return pd.DataFrame(rows)


def ablation_analysis(data: pd.DataFrame, model_name: str) -> pd.DataFrame:
    train = data[data["start_year"] <= 2024]
    test = data[data["start_year"] == 2025]
    configurations: dict[str, list[str]] = {"Full": list(FEATURE_GROUPS)}
    for excluded in FEATURE_GROUPS:
        configurations[f"Without {excluded.lower()}"] = [group for group in FEATURE_GROUPS if group != excluded]
    configurations["Non-financial structure only"] = [
        "Collaboration", "Organisation mix", "Thematic orientation", "Text structure"
    ]
    rows = []
    for specification, included_groups in configurations.items():
        columns = [feature for group in included_groups for feature in FEATURE_GROUPS[group]]
        numeric = [feature for feature in columns if feature != "coordinator_activity"]
        categorical = [feature for feature in columns if feature == "coordinator_activity"]
        model = make_model(model_name, numeric, categorical)
        model.fit(train[columns], train["instrument_family"].astype(str))
        probabilities = model.predict_proba(test[columns])
        predicted = model.predict(test[columns])
        row = metrics(test["instrument_family"].astype(str), predicted, probabilities, model.classes_)
        row.update({"specification": specification, "model": model_name, "n_features": len(columns)})
        rows.append(row)
        print(f"Ablation complete: {specification}")
    result = pd.DataFrame(rows)
    full_score = result.loc[result["specification"] == "Full", "macro_f1"].iloc[0]
    result["macro_f1_change_from_full"] = result["macro_f1"] - full_score
    return result.sort_values("macro_f1", ascending=False)


def make_confusion_figure(y_true: pd.Series, predicted: np.ndarray, path: Path) -> None:
    matrix = confusion_matrix(y_true, predicted, labels=INSTRUMENT_ORDER, normalize="true")
    fig, ax = plt.subplots(figsize=(7.2, 6.1))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(INSTRUMENT_ORDER)), labels=INSTRUMENT_ORDER)
    ax.set_yticks(range(len(INSTRUMENT_ORDER)), labels=INSTRUMENT_ORDER)
    ax.set_xlabel("Predicted instrument family")
    ax.set_ylabel("Observed instrument family")
    ax.set_title("Forward-time classification: 2025 holdout", fontsize=13, weight="bold")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > .55 else "black", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized share")
    fig.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_importance_figure(detail: pd.DataFrame, path: Path) -> None:
    summary = detail.groupby("feature_group")["macro_f1_drop"].agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(summary.index, summary["mean"], xerr=summary["std"], color="#2F5597", alpha=.88, capsize=3)
    ax.axvline(0, color="#6B7280", lw=.8)
    ax.set_xlabel("Decrease in macro-F1 after grouped permutation")
    ax.set_title("Which feature families sustain instrument differentiation?", fontsize=13, weight="bold")
    ax.grid(axis="x", color="#E5E7EB", linewidth=.7)
    fig.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_calibration_figure(y_true: pd.Series, probabilities: np.ndarray, classes: np.ndarray, path: Path) -> None:
    confidence = probabilities.max(axis=1)
    predicted = classes[probabilities.argmax(axis=1)]
    correct = predicted == y_true.to_numpy()
    edges = np.linspace(0, 1, 11)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high) if low > 0 else (confidence >= low) & (confidence <= high)
        if mask.any():
            rows.append((confidence[mask].mean(), correct[mask].mean(), mask.sum()))
    calibration = pd.DataFrame(rows, columns=["mean_confidence", "observed_accuracy", "n"])
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", label="Perfect calibration")
    ax.plot(calibration["mean_confidence"], calibration["observed_accuracy"], marker="o", color="#2F5597", label="Model")
    for row in calibration.itertuples():
        ax.annotate(str(row.n), (row.mean_confidence, row.observed_accuracy), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean top-class probability")
    ax.set_ylabel("Observed accuracy")
    ax.set_title("Top-label calibration on the 2025 holdout", fontsize=12, weight="bold")
    ax.legend(frameon=False)
    ax.grid(color="#E5E7EB", linewidth=.7)
    fig.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    paths = ensure_dirs(args.project_root)
    data = pd.read_csv(paths["processed"] / "analytic_dataset.csv")
    data["instrument_family"] = pd.Categorical(data["instrument_family"], INSTRUMENT_ORDER, ordered=True)

    primary_data = data[data["start_year"] <= 2025].copy()
    cv_summary, cv_detail = cross_validate_models(primary_data, args.cv_folds)
    temporal, fitted = temporal_evaluation(data)
    temporal_2025 = temporal[temporal["test_period"] == "2025 holdout"]
    best_name = temporal_2025[temporal_2025["model"] != "Majority baseline"].sort_values("macro_f1", ascending=False).iloc[0]["model"]
    best_model = fitted[best_name]
    test_2025 = data[data["start_year"] == 2025]
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    probabilities = best_model.predict_proba(test_2025[feature_columns])
    predicted = best_model.predict(test_2025[feature_columns])
    class_metrics = per_class_metrics(test_2025["instrument_family"].astype(str), predicted, "2025 holdout", best_name)

    importance_detail = grouped_permutation_importance(best_model, test_2025, args.importance_repeats)
    importance_summary = importance_detail.groupby("feature_group")["macro_f1_drop"].agg(
        mean_drop="mean", sd_drop="std", min_drop="min", max_drop="max"
    ).reset_index().sort_values("mean_drop", ascending=False)
    ablation = ablation_analysis(data, best_name)

    cv_summary.to_csv(paths["tables"] / "Table_5a_random_cv_summary.csv", index=False)
    temporal.to_csv(paths["tables"] / "Table_5b_temporal_validation.csv", index=False)
    cv_detail.to_csv(paths["tables"] / "Table_5c_cv_fold_detail.csv", index=False)
    importance_summary.to_csv(paths["tables"] / "Table_6a_grouped_importance.csv", index=False)
    ablation.to_csv(paths["tables"] / "Table_6b_ablation.csv", index=False)
    class_metrics.to_csv(paths["supplementary"] / "Table_S3_per_class_performance.csv", index=False)
    importance_detail.to_csv(paths["supplementary"] / "Table_S4_permutation_detail.csv", index=False)

    make_confusion_figure(test_2025["instrument_family"].astype(str), predicted, paths["figures"] / "Figure_4_confusion_matrix.png")
    make_importance_figure(importance_detail, paths["figures"] / "Figure_5_grouped_importance.png")
    make_calibration_figure(
        test_2025["instrument_family"].astype(str), probabilities, best_model.classes_,
        paths["figures"] / "Figure_S1_calibration.png",
    )

    best_temporal = temporal_2025[temporal_2025["model"] == best_name].iloc[0]
    baseline = temporal_2025[temporal_2025["model"] == "Majority baseline"].iloc[0]
    print(f"Best temporal model: {best_name}")
    print(f"2025 macro-F1: {best_temporal.macro_f1:.4f}; balanced accuracy: {best_temporal.balanced_accuracy:.4f}")
    print(f"Majority macro-F1: {baseline.macro_f1:.4f}")
    print("Per-class results:")
    print(class_metrics.to_string(index=False))
    print("Grouped importance:")
    print(importance_summary.to_string(index=False))
    decision = "GO" if best_temporal.macro_f1 >= .65 and class_metrics["recall"].min() >= .40 else "REVISION REQUIRED"
    print(f"Status: {decision}")


if __name__ == "__main__":
    main()
