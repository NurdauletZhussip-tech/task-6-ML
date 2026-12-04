from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


VARIANT = 1
DATA_DIR = Path("data") / f"variant_{VARIANT}"
TARGET = "churned"
ID = "customer_id"
LEAK = "days_since_last_login"
NUMERIC = [
    "age",
    "tenure_months",
    "monthly_fee_tg",
    "data_used_gb",
    "support_calls_90d",
    "late_payments_12m",
    "outages_90d",
]
CATEGORICAL = ["city", "plan", "contract"]
FEATURES = NUMERIC + CATEGORICAL
ENGINEERED = ["fee_per_gb", "support_per_tenure", "late_payments_per_exposure"]

KNOWABILITY = {
    ID: "No: identifier only; excluded",
    "city": "Yes: customer location at snapshot",
    "plan": "Yes: subscribed plan at snapshot",
    "contract": "Yes: contract type at snapshot",
    "age": "Yes: customer attribute at snapshot",
    "tenure_months": "Yes: account tenure as of snapshot",
    "monthly_fee_tg": "Yes: fee at snapshot",
    "data_used_gb": "Yes: usage as of snapshot",
    "support_calls_90d": "Yes: trailing 90-day history ending at snapshot",
    "late_payments_12m": "Yes: trailing 12-month history ending at snapshot",
    "outages_90d": "Yes: trailing 90-day history ending at snapshot",
    LEAK: "No: measured at later export date; future information leakage",
    TARGET: "No: outcome label; unavailable for test customers",
}


def add_domain_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["fee_per_gb"] = result["monthly_fee_tg"] / result["data_used_gb"].clip(lower=0.1)
    result["support_per_tenure"] = result["support_calls_90d"] / result["tenure_months"].clip(lower=1)
    exposure_months = result["tenure_months"].clip(lower=1, upper=12)
    result["late_payments_per_exposure"] = result["late_payments_12m"] / exposure_months
    return result


def make_pipeline(model, use_engineered: bool = False) -> Pipeline:
    numeric = NUMERIC + (ENGINEERED if use_engineered else [])
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL,
            ),
        ],
        sparse_threshold=0,
    )
    return Pipeline(
        [
            (
                "feature_builder",
                FunctionTransformer(add_domain_features if use_engineered else None, validate=False),
            ),
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def models():
    return {
        "LogisticRegression": LogisticRegression(
            C=0.5, max_iter=1000, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_leaf=20,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=42,
        ),
    }


def precision_at_top_ten_percent(y_true, scores) -> float:
    count = max(1, math.ceil(len(y_true) * 0.10))
    top = np.argpartition(scores, -count)[-count:]
    return float(np.asarray(y_true)[top].mean())


def evaluate(x: pd.DataFrame, y: pd.Series, use_engineered: bool = False):
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    results = {}
    for model_name, estimator in models().items():
        fold_scores = []
        for train_indices, validation_indices in splitter.split(x, y):
            pipeline = make_pipeline(estimator, use_engineered)
            pipeline.fit(x.iloc[train_indices], y.iloc[train_indices])
            probabilities = pipeline.predict_proba(x.iloc[validation_indices])[:, 1]
            fold_scores.append(
                precision_at_top_ten_percent(y.iloc[validation_indices], probabilities)
            )
        results[model_name] = (float(np.mean(fold_scores)), float(np.std(fold_scores, ddof=1)))
        print(
            f"{'Engineered ' if use_engineered else ''}{model_name}: "
            f"precision@10% mean={results[model_name][0]:.4f}, "
            f"std={results[model_name][1]:.4f} (25 validation folds)"
        )
    return results


def print_data_review(train: pd.DataFrame, test: pd.DataFrame) -> None:
    print(f"Student ID: 24072729; variant: {VARIANT}")
    print(f"Train shape: {train.shape}; test shape: {test.shape}")
    print(f"Train missing values: {int(train.isna().sum().sum())}; test missing values: {int(test.isna().sum().sum())}")
    print(f"Churn rate: {train[TARGET].mean():.4f}; counts: {train[TARGET].value_counts().sort_index().to_dict()}")
    print("\nColumn types:")
    print(train.dtypes.to_string())

    print("\nSnapshot availability:")
    for column in train.columns:
        print(f"{column}: {KNOWABILITY[column]}")

    print("\nTrain/test predictor distributions (numeric: mean, std, median; categorical: proportions):")
    for column in FEATURES + [LEAK]:
        if pd.api.types.is_numeric_dtype(train[column]):
            train_stats = train[column].agg(["mean", "std", "median"]).to_dict()
            test_stats = test[column].agg(["mean", "std", "median"]).to_dict()
            print(f"{column}: train={train_stats}; test={test_stats}")
        else:
            train_rates = train[column].value_counts(normalize=True).sort_index().round(3).to_dict()
            test_rates = test[column].value_counts(normalize=True).sort_index().round(3).to_dict()
            print(f"{column}: train={train_rates}; test={test_rates}")

    churn_relation = train.groupby(TARGET)[LEAK].agg(["count", "mean", "median"])
    print(f"\nLeakage evidence: {LEAK} by churned label:\n{churn_relation.to_string()}")


def main() -> None:
    train = pd.read_csv(DATA_DIR / "churn_train.csv")
    test = pd.read_csv(DATA_DIR / "churn_test.csv")
    print_data_review(train, test)

    x = train[FEATURES].copy()
    y = train[TARGET].astype(int)
    print("\nBaseline model comparison:")
    scores = evaluate(x, y)
    best_name = max(scores, key=lambda name: scores[name][0])
    best_use_engineered = False

    if scores[best_name][0] < 0.45:
        print("\nBest baseline is below 0.45; evaluating domain-based ratios.")
        engineered_x = add_domain_features(x)
        engineered_scores = evaluate(engineered_x, y, use_engineered=True)
        engineered_best = max(engineered_scores, key=lambda name: engineered_scores[name][0])
        if engineered_scores[engineered_best][0] > scores[best_name][0]:
            scores = engineered_scores
            best_name = engineered_best
            best_use_engineered = True
    else:
        print("\nBest baseline reaches 0.45; no additional features were tried.")

    print(f"\nSelected model: {best_name}; engineered features: {best_use_engineered}")
    print(f"Selected CV estimate: mean={scores[best_name][0]:.4f}, std={scores[best_name][1]:.4f}")
    final_model = models()[best_name]
    final_pipeline = make_pipeline(final_model, best_use_engineered)
    final_pipeline.fit(x, y)
    test_scores = final_pipeline.predict_proba(test[FEATURES])[:, 1]
    output = pd.DataFrame({ID: test[ID], "score": test_scores})
    if len(output) != len(test) or output[ID].nunique() != len(test):
        raise ValueError("Test customer IDs must appear exactly once in churn_scores.csv")
    output.to_csv("churn_scores.csv", index=False)
    print(f"Wrote churn_scores.csv with {len(output)} unique test customer IDs.")
    used = FEATURES + (ENGINEERED if best_use_engineered else [])
    print(f"Selected feature columns: {used}")
    print(f"Excluded columns: {ID} (identifier), {LEAK} (future leakage), {TARGET} (outcome label).")


if __name__ == "__main__":
    main()
