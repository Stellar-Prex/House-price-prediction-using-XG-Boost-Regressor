"""End-to-end House Price Prediction pipeline using XGBoost Regressor."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

RANDOM_STATE = 42


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load the King County housing dataset from CSV or Excel.

    Automatically handles Excel workbooks where row 1 is a merged title banner
    (e.g., 'kc_house_data') and row 2 contains the column headers.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        preview = pd.read_excel(path, header=None, nrows=2)
        first_row = [str(v).strip().lower() for v in preview.iloc[0].tolist()]
        header_row = 0 if "price" in first_row else 1
        df = pd.read_excel(path, header=header_row)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    df.columns = [str(col).strip() for col in df.columns]
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal, age, renovation, and spatial/neighborhood features."""
    out = df.copy()

    if "date" in out.columns:
        parsed_date = pd.to_datetime(out["date"].astype(str), format="%Y%m%dT%H%M%S", errors="coerce")
        missing_mask = parsed_date.isna()
        if missing_mask.any():
            parsed_date.loc[missing_mask] = pd.to_datetime(out.loc[missing_mask, "date"], errors="coerce")
        out["sale_year"] = parsed_date.dt.year.fillna(2015).astype(int)
        out["sale_month"] = parsed_date.dt.month.fillna(1).astype(int)
        out["sale_quarter"] = parsed_date.dt.quarter.fillna(1).astype(int)
    else:
        out["sale_year"] = out.get("sale_year", 2015)
        out["sale_month"] = out.get("sale_month", 1)
        out["sale_quarter"] = ((out["sale_month"] - 1) // 3) + 1

    out["house_age"] = np.clip(out["sale_year"] - out["yr_built"], 0, None)
    out["is_renovated"] = (out["yr_renovated"] > 0).astype(int)
    effective_year = np.where(out["yr_renovated"] > 0, out["yr_renovated"], out["yr_built"])
    out["years_since_renovation"] = np.clip(out["sale_year"] - effective_year, 0, None)
    out["renovation_decay"] = np.where(
        out["is_renovated"] == 1,
        np.exp(-out["years_since_renovation"] / 15.0),
        0.0,
    )

    out["basement_ratio"] = np.where(
        out["sqft_living"] > 0, out["sqft_basement"] / out["sqft_living"], 0.0
    )
    out["living_to_lot_ratio"] = np.where(
        out["sqft_lot"] > 0, out["sqft_living"] / out["sqft_lot"], 0.0
    )
    out["living_vs_neighbors15"] = np.where(
        out["sqft_living15"] > 0, out["sqft_living"] / out["sqft_living15"], 1.0
    )
    out["lot_vs_neighbors15"] = np.where(
        out["sqft_lot15"] > 0, out["sqft_lot"] / out["sqft_lot15"], 1.0
    )
    out["total_rooms"] = out["bedrooms"] + out["bathrooms"]

    return out


class HousePricePreprocessor(BaseEstimator, TransformerMixin):
    """Leakage-free preprocessor with smoothed zipcode target encoding and RobustScaler."""

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self.scaler = RobustScaler()
        self.zipcode_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0
        self.feature_columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HousePricePreprocessor":
        engineered = engineer_features(X)
        target = pd.Series(y).astype(float)
        self.global_mean_ = float(target.mean())

        if "zipcode" in engineered.columns:
            zips = engineered["zipcode"].astype(str)
            stats = pd.DataFrame({"zipcode": zips, "y": target}).groupby("zipcode")["y"].agg(["count", "mean"])
            smoothed = (
                stats["count"] * stats["mean"] + self.smoothing * self.global_mean_
            ) / (stats["count"] + self.smoothing)
            self.zipcode_means_ = smoothed.to_dict()

        transformed = self._prepare_numeric_frame(engineered)
        self.feature_columns_ = list(transformed.columns)
        self.scaler.fit(transformed)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        engineered = engineer_features(X)
        transformed = self._prepare_numeric_frame(engineered)
        transformed = transformed.reindex(columns=self.feature_columns_, fill_value=0.0)
        scaled = self.scaler.transform(transformed)
        return pd.DataFrame(scaled, columns=self.feature_columns_, index=transformed.index)

    def _prepare_numeric_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        if "zipcode" in work.columns:
            work["zipcode_target_enc"] = (
                work["zipcode"].astype(str).map(self.zipcode_means_).fillna(self.global_mean_)
            )
        drop_cols = [c for c in ("id", "date", "price", "zipcode") if c in work.columns]
        work = work.drop(columns=drop_cols)
        return work.astype(float)


def run_eda(df: pd.DataFrame, output_dir: str | Path = "outputs") -> None:
    """Generate and save core exploratory data analysis plots."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df["price"], bins=50, kde=True, ax=axes[0], color="#1f77b4")
    axes[0].set_title("Sale Price Distribution")
    sns.histplot(np.log1p(df["price"]), bins=50, kde=True, ax=axes[1], color="#2ca02c")
    axes[1].set_title("Log1p(Sale Price) Distribution")
    sns.scatterplot(
        data=df.sample(min(len(df), 3000), random_state=RANDOM_STATE),
        x="sqft_living",
        y="price",
        hue="grade",
        palette="viridis",
        alpha=0.6,
        ax=axes[2],
    )
    axes[2].set_title("Price vs. Living Area (colored by Grade)")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_distributions.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.boxplot(data=df, x="grade", y="price", ax=axes[0])
    axes[0].set_title("Price by Construction Grade")
    sns.boxplot(data=df, x="waterfront", y="price", ax=axes[1])
    axes[1].set_title("Price by Waterfront View")
    sns.scatterplot(
        data=df.sample(min(len(df), 3000), random_state=RANDOM_STATE),
        x="long",
        y="lat",
        hue=np.log1p(df.sample(min(len(df), 3000), random_state=RANDOM_STATE)["price"]),
        palette="magma",
        s=15,
        alpha=0.7,
        ax=axes[2],
    )
    axes[2].set_title("Geospatial Price Map (lat vs. long)")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_quality_geospatial.png", dpi=150)
    plt.close(fig)


def evaluate_regression(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, MAPE, and R2 regression metrics."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def save_diagnostics_and_importance(
    model: XGBRegressor,
    feature_names: list[str],
    y_test: pd.Series,
    y_pred: np.ndarray,
    output_dir: str | Path = "outputs",
) -> pd.DataFrame:
    """Save residual diagnostic plots and feature importance chart."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    residuals = np.asarray(y_test) - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(y_test, y_pred, alpha=0.4, s=15)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5)
    axes[0].set_xlabel("Actual Price")
    axes[0].set_ylabel("Predicted Price")
    axes[0].set_title("Actual vs. Predicted House Prices")

    sns.histplot(residuals, bins=50, kde=True, ax=axes[1], color="#d62728")
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].set_title("Residual Error Distribution")
    fig.tight_layout()
    fig.savefig(out_dir / "residual_diagnostics.png", dpi=150)
    plt.close(fig)

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=importance_df.head(15), x="importance", y="feature", ax=ax, color="#1f77b4")
    ax.set_title("Top 15 Feature Importances (XGBRegressor)")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    return importance_df


@dataclass
class TrainedArtifacts:
    """Container for trained model, preprocessor, metrics, and feature importances."""

    preprocessor: HousePricePreprocessor
    baseline_model: XGBRegressor
    tuned_model: XGBRegressor
    baseline_metrics: dict[str, float]
    tuned_metrics: dict[str, float]
    best_params: dict[str, Any]
    feature_importance: pd.DataFrame = field(default_factory=pd.DataFrame)


def train_pipeline(
    df: pd.DataFrame,
    search_method: str = "random",
    n_iter: int = 20,
    cv: int = 3,
    output_dir: str | Path = "outputs",
    save_plots: bool = True,
) -> TrainedArtifacts:
    """Train baseline and hyperparameter-tuned XGBRegressor models."""
    X = df.drop(columns=["price"])
    y = df["price"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = HousePricePreprocessor()
    X_train_proc = preprocessor.fit_transform(X_train, y_train)
    X_test_proc = preprocessor.transform(X_test)

    baseline_model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        objective="reg:squarederror",
    )
    baseline_model.fit(X_train_proc, y_train)
    baseline_preds = baseline_model.predict(X_test_proc)
    baseline_metrics = evaluate_regression(y_test, baseline_preds)

    base_estimator = XGBRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        objective="reg:squarederror",
    )

    if search_method == "grid":
        param_grid = {
            "n_estimators": [300, 500],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "gamma": [0, 0.1],
            "reg_alpha": [0, 0.1],
            "reg_lambda": [1.0, 2.0],
        }
        search = GridSearchCV(
            base_estimator,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
    else:
        param_dist = {
            "n_estimators": [200, 350, 500, 700],
            "max_depth": [4, 5, 6, 7, 8],
            "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "gamma": [0, 0.05, 0.1, 0.2],
            "reg_alpha": [0, 0.05, 0.1, 0.5, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0, 5.0],
        }
        search = RandomizedSearchCV(
            base_estimator,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
        )

    search.fit(X_train_proc, y_train)
    tuned_model: XGBRegressor = search.best_estimator_
    tuned_preds = tuned_model.predict(X_test_proc)
    tuned_metrics = evaluate_regression(y_test, tuned_preds)

    if save_plots:
        importance_df = save_diagnostics_and_importance(
            tuned_model,
            preprocessor.feature_columns_,
            y_test,
            tuned_preds,
            output_dir=output_dir,
        )
    else:
        importance_df = (
            pd.DataFrame(
                {"feature": preprocessor.feature_columns_, "importance": tuned_model.feature_importances_}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    return TrainedArtifacts(
        preprocessor=preprocessor,
        baseline_model=baseline_model,
        tuned_model=tuned_model,
        baseline_metrics=baseline_metrics,
        tuned_metrics=tuned_metrics,
        best_params=search.best_params_,
        feature_importance=importance_df,
    )


def predict_sample_house(
    sample_property: dict[str, Any] | pd.DataFrame,
    artifacts: TrainedArtifacts,
) -> float:
    """Predict the continuous market price for a single unpriced sample property."""
    raw_df = (
        sample_property.copy()
        if isinstance(sample_property, pd.DataFrame)
        else pd.DataFrame([sample_property])
    )
    processed = artifacts.preprocessor.transform(raw_df)
    prediction = artifacts.tuned_model.predict(processed)
    return float(prediction[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="House Price Prediction using XGBoost Regressor")
    parser.add_argument("--data", type=str, default="kc_house_data.xlsx", help="Path to dataset (.xlsx or .csv)")
    parser.add_argument("--search", type=str, choices=["random", "grid"], default="random")
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    df = load_dataset(args.data)
    print(f"Loaded dataset with shape: {df.shape}")

    run_eda(df, output_dir=args.output_dir)
    artifacts = train_pipeline(
        df,
        search_method=args.search,
        n_iter=args.n_iter,
        output_dir=args.output_dir,
    )

    print("Baseline XGBRegressor Metrics:", artifacts.baseline_metrics)
    print("Tuned XGBRegressor Metrics:   ", artifacts.tuned_metrics)
    print("Best Hyperparameters:         ", artifacts.best_params)
    print("\nTop 10 Features:\n", artifacts.feature_importance.head(10).to_string(index=False))

    sample_home = {
        "date": "20150218T000000",
        "bedrooms": 3,
        "bathrooms": 2.25,
        "sqft_living": 2200,
        "sqft_lot": 7500,
        "floors": 2,
        "waterfront": 0,
        "view": 0,
        "condition": 4,
        "grade": 8,
        "sqft_above": 1800,
        "sqft_basement": 400,
        "yr_built": 1995,
        "yr_renovated": 0,
        "zipcode": 98052,
        "lat": 47.683,
        "long": -122.114,
        "sqft_living15": 2100,
        "sqft_lot15": 7500,
    }
    predicted_price = predict_sample_house(sample_home, artifacts)
    print(f"\nPredicted Sample Home Price: ${predicted_price:,.2f}")


if __name__ == "__main__":
    main()
