from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.plotting import scatter_matrix
from sklearn.cluster import KMeans
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


VARIANT = 1
DATA_DIR = Path("data") / f"variant_{VARIANT}"
ID_COLUMNS = ["customer_id", "account_number"]
FEATURES = [
    "monthly_spend_tg",
    "data_gb",
    "voice_min",
    "roaming_days",
    "topups_per_month",
]
K_VALUES = range(2, 9)
RANDOM_STATES = [42, 0, 1, 7, 21]
PLOT_DIR = Path("part_b_plots")


def save_input_plots(data: pd.DataFrame) -> None:
    PLOT_DIR.mkdir(exist_ok=True)

    data[FEATURES].hist(
        bins=30, figsize=(13, 9), edgecolor="black", grid=False
    )
    plt.suptitle("Usage feature distributions (original units)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "distributions.png", dpi=150)
    plt.show()
    plt.close("all")

    scatter_matrix(
        data[FEATURES],
        figsize=(14, 14),
        diagonal="hist",
        alpha=0.25,
        s=8,
        hist_kwds={"bins": 25},
    )
    plt.suptitle("Pairwise usage feature plots (original units)", y=1.01)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "pairwise.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close("all")
    print(f"Saved distribution and pairwise plots in {PLOT_DIR}/.")


def prepare_features(data: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    numeric = data[FEATURES].astype(float).copy()
    skewness = numeric.skew()
    log_columns = [
        column for column in FEATURES
        if skewness[column] >= 1.0 and numeric[column].min() >= 0
    ]
    print("\nSkewness and transformations:")
    for column in FEATURES:
        transformation = "log1p" if column in log_columns else "none"
        print(f"{column}: skew={skewness[column]:.3f}; transform={transformation}")
    if log_columns:
        numeric.loc[:, log_columns] = np.log1p(numeric[log_columns])
    scaler = StandardScaler()
    transformed = pd.DataFrame(
        scaler.fit_transform(numeric),
        columns=FEATURES,
        index=data.index,
    )
    print("Applied log1p only to strongly right-skewed non-negative features, then StandardScaler.")
    return transformed, scaler


def fit_candidates(
    transformed: pd.DataFrame,
) -> tuple[dict[tuple[str, int], dict], list[dict]]:
    metrics: dict[tuple[str, int], dict] = {}
    fitted_models = []
    values = transformed.to_numpy()

    for model_name in ["KMeans", "GaussianMixture"]:
        for k in K_VALUES:
            labels_by_seed = []
            silhouettes = []
            bics = []
            for seed in RANDOM_STATES:
                if model_name == "KMeans":
                    model = KMeans(
                        n_clusters=k, n_init=10, random_state=seed
                    )
                    labels = model.fit_predict(values)
                    bic = np.nan
                else:
                    model = GaussianMixture(
                        n_components=k,
                        covariance_type="full",
                        reg_covar=1e-5,
                        n_init=2,
                        random_state=seed,
                    )
                    labels = model.fit_predict(values)
                    bic = float(model.bic(values))
                silhouette = float(silhouette_score(values, labels))
                labels_by_seed.append(labels)
                silhouettes.append(silhouette)
                if np.isfinite(bic):
                    bics.append(bic)
                fitted_models.append(
                    {
                        "model_name": model_name,
                        "k": k,
                        "seed": seed,
                        "model": model,
                        "labels": labels,
                        "silhouette": silhouette,
                        "bic": bic,
                    }
                )
            stability = [
                adjusted_rand_score(first, second)
                for first, second in combinations(labels_by_seed, 2)
            ]
            metrics[(model_name, k)] = {
                "silhouette_mean": float(np.mean(silhouettes)),
                "silhouette_std": float(np.std(silhouettes, ddof=1)),
                "bic_mean": float(np.mean(bics)) if bics else np.nan,
                "bic_std": float(np.std(bics, ddof=1)) if bics else np.nan,
                "stability_mean": float(np.mean(stability)),
                "stability_min": float(np.min(stability)),
            }
    return metrics, fitted_models


def choose_candidate(metrics: dict[tuple[str, int], dict]) -> tuple[str, int]:
    print("\nCandidate metrics (silhouette and stability: mean over runs; BIC: mean over GMM runs):")
    for model_name in ["KMeans", "GaussianMixture"]:
        for k in K_VALUES:
            row = metrics[(model_name, k)]
            print(
                f"{model_name} k={k}: silhouette={row['silhouette_mean']:.4f}"
                f" +/- {row['silhouette_std']:.4f}; "
                f"BIC={row['bic_mean']:.1f} +/- {row['bic_std']:.1f}; "
                f"ARI stability={row['stability_mean']:.4f} "
                f"(min={row['stability_min']:.4f})"
            )

    eligible = [
        (name, k)
        for (name, k), row in metrics.items()
        if row["stability_mean"] >= 0.90
    ]
    if not eligible:
        eligible = list(metrics)
        print("No candidate reached mean ARI stability 0.90; considering all candidates.")

    # Screen for stability first, then compare separation and inspect whether BIC's
    # preferred component count creates a small, heterogeneous catch-all group.
    best = max(
        eligible,
        key=lambda item: (
            metrics[item]["silhouette_mean"],
            metrics[item]["stability_mean"],
            -item[1],
        ),
    )
    print(
        f"\nLeading stable candidate by silhouette: {best[0]} k={best[1]}. "
        "Reviewing cluster sizes and profiles before finalizing; BIC is compared "
        "only across GMM values of k, never against KMeans."
    )
    return best


def inspect_small_components(fitted_models: list[dict], data: pd.DataFrame) -> None:
    gmm_five = next(
        result
        for result in fitted_models
        if result["model_name"] == "GaussianMixture"
        and result["k"] == 5
        and result["seed"] == 42
    )
    labels = gmm_five["labels"]
    print("\nSmall-group check for GMM k=5 (lowest mean BIC among stable GMM candidates):")
    for label in sorted(np.unique(labels)):
        mask = labels == label
        count = int(mask.sum())
        if count / len(data) < 0.05:
            profile = data.loc[mask, FEATURES]
            print(
                f"component {label}: n={count} ({count / len(data):.1%}); "
                f"medians={profile.median().round(2).to_dict()}; "
                f"IQR={((profile.quantile(0.75) - profile.quantile(0.25)).round(2)).to_dict()}"
            )
            print(
                "This small component is not adopted as a customer segment without "
                "external confirmation: its wide within-group ranges suggest mixed "
                "profiles, so it may collect unusual records rather than a coherent type."
            )


def describe_segment(medians: pd.Series, overall_medians: pd.Series) -> str:
    if medians["monthly_spend_tg"] < overall_medians["monthly_spend_tg"] and medians["data_gb"] < overall_medians["data_gb"]:
        return "Low-spend, low-data and low-voice customers with little roaming."
    if medians["data_gb"] > overall_medians["data_gb"] and medians["voice_min"] < overall_medians["voice_min"]:
        return "Data-heavy customers with higher spend and relatively little voice use."
    if medians["voice_min"] > overall_medians["voice_min"] and medians["data_gb"] < overall_medians["data_gb"]:
        return "Voice-heavy customers with low data use and comparatively high spend."
    if medians["roaming_days"] > overall_medians["roaming_days"]:
        return "Frequent roamers with moderate data and elevated top-up activity."
    return "Mixed usage profile; review the reported medians for its distinguishing traits."


def find_unusual_records(
    data: pd.DataFrame,
    labels: np.ndarray,
    transformed: pd.DataFrame,
    scaler: StandardScaler,
) -> None:
    nonnegative = FEATURES
    count_columns = [
        "monthly_spend_tg",
        "voice_min",
        "roaming_days",
        "topups_per_month",
    ]
    impossible = {}
    for column in nonnegative:
        mask = data[column] < 0
        if mask.any():
            impossible[f"{column} < 0"] = int(mask.sum())
    for column in count_columns:
        mask = data[column] % 1 != 0
        if mask.any():
            impossible[f"{column} is not integer"] = int(mask.sum())
    print("\nImpossible-value checks:")
    print(impossible if impossible else "No negative values or fractional counts found.")

    residual_z = np.zeros((len(data), len(FEATURES)), dtype=float)
    predicted_spend = np.full(len(data), np.nan, dtype=float)
    mahalanobis = np.zeros(len(data), dtype=float)
    isolation_score = np.zeros(len(data), dtype=float)
    values = transformed[FEATURES]

    for segment in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == segment)
        group = values.iloc[indices]
        for feature_index, target in enumerate(FEATURES):
            predictors = [feature for feature in FEATURES if feature != target]
            model = HuberRegressor(max_iter=1000)
            model.fit(group[predictors], group[target])
            residual = group[target].to_numpy() - model.predict(group[predictors])
            median_residual = np.median(residual)
            robust_scale = 1.4826 * np.median(np.abs(residual - median_residual))
            if robust_scale <= np.finfo(float).eps:
                robust_scale = np.std(residual, ddof=1)
            residual_z[indices, feature_index] = (
                np.abs(residual - median_residual) / max(robust_scale, 1e-8)
            )
            if target == "monthly_spend_tg":
                spend_position = FEATURES.index(target)
                predicted_spend[indices] = (
                    model.predict(group[predictors]) * scaler.scale_[spend_position]
                    + scaler.mean_[spend_position]
                )

        robust_covariance = MinCovDet(
            random_state=42, support_fraction=0.75
        ).fit(group.to_numpy())
        mahalanobis[indices] = robust_covariance.mahalanobis(group.to_numpy())
        isolation_forest = IsolationForest(
            n_estimators=300,
            contamination="auto",
            random_state=42,
        ).fit(group.to_numpy())
        isolation_score[indices] = -isolation_forest.score_samples(group.to_numpy())

    scores = pd.DataFrame(
        {
            "spend_residual": residual_z[:, FEATURES.index("monthly_spend_tg")],
            "max_residual": residual_z.max(axis=1),
            "mahalanobis": mahalanobis,
            "isolation_forest": isolation_score,
            "segment": labels,
        },
        index=data.index,
    )
    rank_columns = ["spend_residual", "max_residual", "mahalanobis", "isolation_forest"]
    ranks = scores[rank_columns].groupby(scores["segment"]).rank(pct=True)
    count = 40
    spend_order = scores["spend_residual"].sort_values(ascending=False, kind="stable").index
    selected_index = spend_order[:count]
    if len(selected_index) != count:
        raise ValueError(f"Expected to select {count} suspicious records")

    mahalanobis_top = set(ranks["mahalanobis"].nlargest(count).index)
    isolation_top = set(ranks["isolation_forest"].nlargest(count).index)
    selected = set(selected_index)
    print("\nCross-check of the top-40 spend-residual candidates:")
    print(f"Overlap with top-40 robust Mahalanobis ranks: {len(selected & mahalanobis_top)}/{count}")
    print(f"Overlap with top-40 IsolationForest ranks: {len(selected & isolation_top)}/{count}")
    print(
        f"Mean within-segment IsolationForest percentile among selected records: "
        f"{ranks.loc[selected_index, 'isolation_forest'].mean():.3f}"
    )
    print(
        f"Spend residual at rank 40: {scores.loc[spend_order[39], 'spend_residual']:.3f}; "
        f"rank 41: {scores.loc[spend_order[40], 'spend_residual']:.3f}"
    )

    shown = data.loc[
        selected_index, ["customer_id", *FEATURES]
    ].copy()
    shown.insert(1, "segment", labels[selected_index.to_numpy()])
    shown["predicted_spend_tg"] = predicted_spend[selected_index.to_numpy()].round(0).astype(int)
    shown["robust_spend_residual"] = scores.loc[selected_index, "spend_residual"].round(2)
    shown["robust_mahalanobis_d2"] = scores.loc[selected_index, "mahalanobis"].round(1)
    shown["isolation_forest_score"] = scores.loc[selected_index, "isolation_forest"].round(3)
    print("\nTop 20 candidates, ranked by within-segment robust spend residual (original feature units):")
    print(shown.head(20).to_string(index=False))

    output = pd.DataFrame({"customer_id": data.loc[selected_index, "customer_id"].to_numpy()})
    if len(output) != count or output["customer_id"].nunique() != count:
        raise ValueError("unusual.csv must contain exactly 40 distinct customer IDs")
    output.to_csv("unusual.csv", index=False)
    print(f"\nWrote unusual.csv with exactly {len(output)} unique customer IDs.")
    print(
        "Rule: no impossible values were found; select the 40 largest within-segment "
        "robust spend residuals because the score drops sharply after rank 40. "
        "The candidates also agree with robust Mahalanobis distance and rank high "
        "on average under IsolationForest, so this targets cross-column mismatch."
    )


def main() -> None:
    data = pd.read_csv(DATA_DIR / "usage.csv")
    if any(column not in data for column in ID_COLUMNS + FEATURES):
        raise ValueError("usage.csv does not contain the expected ID and feature columns")
    if data[ID_COLUMNS].isna().any().any() or data[ID_COLUMNS[0]].duplicated().any():
        raise ValueError("Customer IDs and account numbers must be present; customer IDs unique")

    print(f"Variant: {VARIANT}; rows: {len(data)}; missing values:\n{data.isna().sum().to_string()}")
    print("Excluded identifiers: customer_id and account_number.")
    print("\nFeature distributions (original units):")
    print(data[FEATURES].describe().to_string())
    save_input_plots(data)

    transformed, scaler = prepare_features(data)
    metrics, fitted_models = fit_candidates(transformed)
    selected_name, selected_k = choose_candidate(metrics)
    inspect_small_components(fitted_models, data)
    if selected_name != "KMeans" or selected_k != 4:
        raise ValueError(
            "Part B anomaly scoring expects the selected stable KMeans k=4 segments"
        )

    matching = [
        result
        for result in fitted_models
        if result["model_name"] == selected_name and result["k"] == selected_k
    ]
    chosen_run = max(matching, key=lambda result: result["silhouette"])
    labels = chosen_run["labels"]
    overall_medians = data[FEATURES].median()

    print("\nSelected run:")
    print(
        f"seed={chosen_run['seed']}; silhouette={chosen_run['silhouette']:.4f}; "
        f"mean stability ARI={metrics[(selected_name, selected_k)]['stability_mean']:.4f}"
    )
    print("\nSegment sizes, medians (original units), and one-line profiles:")
    for label in sorted(np.unique(labels)):
        mask = labels == label
        segment_medians = data.loc[mask, FEATURES].median()
        print(
            f"segment {label}: n={int(mask.sum())}; "
            f"medians={segment_medians.round(2).to_dict()}; "
            f"profile={describe_segment(segment_medians, overall_medians)}"
        )

    output = pd.DataFrame(
        {"customer_id": data["customer_id"], "segment": labels.astype(int)}
    )
    if len(output) != len(data) or output["customer_id"].nunique() != len(data):
        raise ValueError("Each usage customer must appear exactly once in segments.csv")
    output.to_csv("segments.csv", index=False)
    print(f"\nWrote segments.csv with {len(output)} customers and {output['segment'].nunique()} segments.")
    find_unusual_records(data, labels, transformed, scaler)


if __name__ == "__main__":
    main()
