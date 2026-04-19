"""
model_trainer.py
----------------
LightGBM training pipeline for the NBA Prop Projection System.

Trains four models from the `feature_store` table:
  - Model A: Minutes Model      (Quantile Regression, alpha=0.5)
  - Model B: Assists Rate Model  (Poisson Regression for assists_per_minute)
  - Model C: Points Rate Model   (Poisson Regression for points_per_minute)
  - Model D: Rebounds Rate Model  (Poisson Regression for rebounds_per_minute)

All data splits are strictly chronological to prevent time-leakage.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sqlalchemy import text

from db import engine


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Feature Sets
# ---------------------------------------------------------------------------

MINUTES_FEATURES = [
    "min_ewma_short",        # 10-game EWMA minutes
    "min_ewma_long",         # 20-game EWMA minutes
    "rest_days",
    "usage_rate_ewma_short", # 10-game EWMA usage rate
    "usage_rate_ewma_long",  # 20-game EWMA usage rate
    "team_pace_10g",
    "missing_team_usage",    # WOWY — sum of absent teammates' usage
]

RATE_FEATURES = [
    "ast_ewma_short",                 # 10-game EWMA assists
    "ast_ewma_long",                  # 20-game EWMA assists
    "usage_rate_ewma_short",
    "usage_rate_ewma_long",
    "rest_days",
    "dvp_ast_allowed_15g",            # Opponent DvP — assists allowed
    "missing_team_usage",             # WOWY — sum of absent teammates' usage
]

PTS_RATE_FEATURES = [
    "pts_ewma_short",                 # 10-game EWMA points
    "pts_ewma_long",                  # 20-game EWMA points
    "usage_rate_ewma_short",
    "usage_rate_ewma_long",
    "rest_days",
    "dvp_pts_allowed_15g",            # Opponent DvP — points allowed
    "missing_team_usage",             # WOWY — sum of absent teammates' usage
]

REB_RATE_FEATURES = [
    "reb_ewma_short",                 # 10-game EWMA rebounds
    "reb_ewma_long",                  # 20-game EWMA rebounds
    "usage_rate_ewma_short",
    "usage_rate_ewma_long",
    "rest_days",
    "dvp_reb_allowed_15g",            # Opponent DvP — rebounds allowed
    "missing_team_usage",             # WOWY — sum of absent teammates' usage
]

MINUTES_TARGET   = "min"
RATE_TARGET      = "assists_per_minute"
PTS_RATE_TARGET  = "points_per_minute"
REB_RATE_TARGET  = "rebounds_per_minute"


# ---------------------------------------------------------------------------
# Chronological split config
# ---------------------------------------------------------------------------

# Adjust these cut-off dates to match your actual data range.
# Default assumes 3 seasons loaded: 2021-22, 2022-23, 2023-24.
TRAIN_END_DATE    = "2024-04-01"   # Train on 2023-24 season
VALIDATE_END_DATE = "2024-12-31"   # Validate on first half of 2024-25
# Test set → Jan 2025 onwards (second half 2024-25 + current 2025-26)


# ---------------------------------------------------------------------------
# LightGBM hyperparameters
# ---------------------------------------------------------------------------

MINUTES_LGBM_PARAMS: dict = {
    "objective":     "quantile",
    "alpha":         0.5,           # Median — robust to blowout outliers
    "metric":        "quantile",
    "n_estimators":  600,
    "learning_rate": 0.03,
    "num_leaves":    63,
    "min_child_samples": 20,
    "subsample":     0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":     0.1,
    "reg_lambda":    0.1,
    "n_jobs":        -1,
    "random_state":  42,
    "verbose":       -1,
}

RATE_LGBM_PARAMS: dict = {
    "objective":     "poisson",
    "metric":        "poisson",     # Poisson NLL on hold-out
    "n_estimators":  600,
    "learning_rate": 0.03,
    "num_leaves":    63,
    "min_child_samples": 20,
    "subsample":     0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":     0.1,
    "reg_lambda":    0.1,
    "n_jobs":        -1,
    "random_state":  42,
    "verbose":       -1,
}


# ---------------------------------------------------------------------------
# Data Container
# ---------------------------------------------------------------------------

@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val:   pd.DataFrame
    y_val:   pd.Series
    X_test:  pd.DataFrame
    y_test:  pd.Series
    train_dates: pd.Series = field(repr=False)
    val_dates:   pd.Series = field(repr=False)
    test_dates:  pd.Series = field(repr=False)


# ---------------------------------------------------------------------------
# ModelTrainer
# ---------------------------------------------------------------------------

class ModelTrainer:
    """
    Loads the feature store, performs chronological train/val/test splits,
    trains Model A (minutes), Model B (assists/min), Model C (points/min),
    and Model D (rebounds/min), evaluates each, and persists to disk.
    """

    def __init__(
        self,
        train_end: str = TRAIN_END_DATE,
        validate_end: str = VALIDATE_END_DATE,
    ):
        self.train_end    = pd.Timestamp(train_end)
        self.validate_end = pd.Timestamp(validate_end)
        self.engine       = engine

        self.minutes_model:   lgb.LGBMRegressor | None = None
        self.rate_model:      lgb.LGBMRegressor | None = None
        self.pts_rate_model:  lgb.LGBMRegressor | None = None
        self.reb_rate_model:  lgb.LGBMRegressor | None = None

    # ------------------------------------------------------------------
    # 1. Data Loading
    # ------------------------------------------------------------------

    def load_feature_store(self) -> pd.DataFrame:
        """Loads the full feature_store table from PostgreSQL."""
        query = text("SELECT * FROM feature_store ORDER BY game_date ASC")
        with self.engine.connect() as conn:
            df = pd.read_sql(query, conn, parse_dates=["game_date"])

        if df.empty:
            raise ValueError(
                "feature_store is empty. Run feature_engineer.py first."
            )

        print(f"Loaded {len(df):,} rows from feature_store.")
        print(f"  Date range: {df['game_date'].min().date()} → {df['game_date'].max().date()}")
        return df

    def _engineer_rate_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes assists_per_minute = ast / min.
        Clips min to a floor of 1 to avoid division-by-zero.
        Rows where ast is NaN are dropped gracefully downstream.
        """
        df = df.copy()
        df[RATE_TARGET] = df["ast"] / df["min"].clip(lower=1)
        return df

    def _engineer_pts_rate_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes points_per_minute = pts / min."""
        df = df.copy()
        df[PTS_RATE_TARGET] = df["pts"] / df["min"].clip(lower=1)
        return df

    def _engineer_reb_rate_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes rebounds_per_minute = reb / min."""
        df = df.copy()
        df[REB_RATE_TARGET] = df["reb"] / df["min"].clip(lower=1)
        return df

    # ------------------------------------------------------------------
    # 2. Chronological Split
    # ------------------------------------------------------------------

    def _chronological_split(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
    ) -> SplitData:
        """
        Splits strictly by date — no shuffling, no random state.

            train  : game_date <= train_end
            val    : train_end < game_date <= validate_end
            test   : game_date > validate_end
        """
        train_mask = df["game_date"] <= self.train_end
        val_mask   = (df["game_date"] > self.train_end) & (df["game_date"] <= self.validate_end)
        test_mask  = df["game_date"] > self.validate_end

        def split(mask: pd.Series) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
            sub = df.loc[mask]
            return sub[feature_cols], sub[target_col], sub["game_date"]

        X_tr, y_tr, d_tr  = split(train_mask)
        X_va, y_va, d_va  = split(val_mask)
        X_te, y_te, d_te  = split(test_mask)

        print(
            f"  Split sizes → train: {len(X_tr):,} | val: {len(X_va):,} | test: {len(X_te):,}"
        )
        if len(X_va) == 0 or len(X_te) == 0:
            print(
                "  [WARN] Validation or test set is empty. "
                "Check TRAIN_END_DATE / VALIDATE_END_DATE against your data range."
            )

        return SplitData(
            X_train=X_tr, y_train=y_tr,
            X_val=X_va,   y_val=y_va,
            X_test=X_te,  y_test=y_te,
            train_dates=d_tr, val_dates=d_va, test_dates=d_te,
        )

    # ------------------------------------------------------------------
    # 3. Training
    # ------------------------------------------------------------------

    def _train_lgbm(
        self,
        params: dict,
        splits: SplitData,
        model_label: str,
    ) -> lgb.LGBMRegressor:
        """
        Trains an LGBMRegressor with early stopping evaluated on the
        validation set. Returns the fitted model.
        """
        model = lgb.LGBMRegressor(**params)

        eval_set = []
        if not splits.X_val.empty:
            eval_set = [(splits.X_val, splits.y_val)]

        model.fit(
            splits.X_train,
            splits.y_train,
            eval_set=eval_set if eval_set else None,
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=100),
            ] if eval_set else [lgb.log_evaluation(period=100)],
        )

        best_iter = getattr(model, "best_iteration_", params["n_estimators"])
        print(f"  [{model_label}] Best iteration: {best_iter}")
        return model

    # ------------------------------------------------------------------
    # 4. Evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _evaluate(
        model: lgb.LGBMRegressor,
        splits: SplitData,
        target_label: str,
        model_label: str,
    ):
        """
        Reports MAE and RMSE on validation and test sets.
        For Poisson targets (assists_per_minute) we also clip predictions
        to [0, ∞) since count rates must be non-negative.
        """
        for split_name, X, y in [
            ("Val",  splits.X_val,  splits.y_val),
            ("Test", splits.X_test, splits.y_test),
        ]:
            if X.empty:
                print(f"  [{model_label}] {split_name}: (no data)")
                continue

            preds = model.predict(X)

            # Clip Poisson outputs to non-negative (LightGBM sometimes emits
            # tiny negatives on edge-case rows with very low log-link values)
            preds = np.clip(preds, 0, None)

            mae  = mean_absolute_error(y, preds)
            rmse = mean_squared_error(y, preds, squared=False)

            print(
                f"  [{model_label}] {split_name} — "
                f"Target: {target_label} | MAE: {mae:.4f} | RMSE: {rmse:.4f}"
            )

    # ------------------------------------------------------------------
    # 5. Public API
    # ------------------------------------------------------------------

    def train_minutes_model(self, df: pd.DataFrame) -> lgb.LGBMRegressor:
        """
        Model A — Quantile Regression for minutes played.
        Predicts the median (alpha=0.5) to suppress blowout-game skew.
        """
        print("\n" + "=" * 60)
        print("Model A: Minutes Model (Quantile Regression, α=0.5)")
        print("=" * 60)

        # Drop rows where any required feature or the target is absent
        required = MINUTES_FEATURES + [MINUTES_TARGET, "game_date"]
        model_df = df[required].dropna()
        print(f"  Rows after dropping NaN: {len(model_df):,}")

        splits = self._chronological_split(model_df, MINUTES_FEATURES, MINUTES_TARGET)
        model  = self._train_lgbm(MINUTES_LGBM_PARAMS, splits, "MinutesModel")

        self._evaluate(model, splits, MINUTES_TARGET, "MinutesModel")
        self.minutes_model = model
        return model

    def train_rate_model(self, df: pd.DataFrame) -> lgb.LGBMRegressor:
        """
        Model B — Poisson Regression for assists_per_minute.
        Poisson objective respects the discrete, non-negative nature of counting stats.
        """
        print("\n" + "=" * 60)
        print("Model B: Rate Model (Poisson Regression — assists/min)")
        print("=" * 60)

        df = self._engineer_rate_target(df)

        required = RATE_FEATURES + [RATE_TARGET, "game_date"]
        model_df = df[required].dropna()

        # Poisson requires strictly positive targets. Clip edge-case zeros
        # (e.g. players with 0 assists in ≥1 min) to a small epsilon so the
        # log-link doesn't produce -inf gradients.
        model_df = model_df[model_df[RATE_TARGET] >= 0].copy()
        model_df[RATE_TARGET] = model_df[RATE_TARGET].clip(lower=1e-6)

        print(f"  Rows after dropping NaN and clipping: {len(model_df):,}")

        splits = self._chronological_split(model_df, RATE_FEATURES, RATE_TARGET)
        model  = self._train_lgbm(RATE_LGBM_PARAMS, splits, "RateModel")

        self._evaluate(model, splits, RATE_TARGET, "RateModel")
        self.rate_model = model
        return model

    def train_pts_rate_model(self, df: pd.DataFrame) -> lgb.LGBMRegressor:
        """
        Model C — Poisson Regression for points_per_minute.
        """
        print("\n" + "=" * 60)
        print("Model C: Points Rate Model (Poisson Regression — pts/min)")
        print("=" * 60)

        df = self._engineer_pts_rate_target(df)

        required = PTS_RATE_FEATURES + [PTS_RATE_TARGET, "game_date"]
        model_df = df[required].dropna()
        model_df = model_df[model_df[PTS_RATE_TARGET] >= 0].copy()
        model_df[PTS_RATE_TARGET] = model_df[PTS_RATE_TARGET].clip(lower=1e-6)

        print(f"  Rows after dropping NaN and clipping: {len(model_df):,}")

        splits = self._chronological_split(model_df, PTS_RATE_FEATURES, PTS_RATE_TARGET)
        model  = self._train_lgbm(RATE_LGBM_PARAMS, splits, "PtsRateModel")

        self._evaluate(model, splits, PTS_RATE_TARGET, "PtsRateModel")
        self.pts_rate_model = model
        return model

    def train_reb_rate_model(self, df: pd.DataFrame) -> lgb.LGBMRegressor:
        """
        Model D — Poisson Regression for rebounds_per_minute.
        """
        print("\n" + "=" * 60)
        print("Model D: Rebounds Rate Model (Poisson Regression — reb/min)")
        print("=" * 60)

        df = self._engineer_reb_rate_target(df)

        required = REB_RATE_FEATURES + [REB_RATE_TARGET, "game_date"]
        model_df = df[required].dropna()
        model_df = model_df[model_df[REB_RATE_TARGET] >= 0].copy()
        model_df[REB_RATE_TARGET] = model_df[REB_RATE_TARGET].clip(lower=1e-6)

        print(f"  Rows after dropping NaN and clipping: {len(model_df):,}")

        splits = self._chronological_split(model_df, REB_RATE_FEATURES, REB_RATE_TARGET)
        model  = self._train_lgbm(RATE_LGBM_PARAMS, splits, "RebRateModel")

        self._evaluate(model, splits, REB_RATE_TARGET, "RebRateModel")
        self.reb_rate_model = model
        return model

    def save_models(self):
        """
        Persists trained models using two complementary strategies:
          1. joblib  (.pkl) — for loading inside Python via joblib.load()
          2. LightGBM native (.txt) — for loading via lgb.Booster(model_file=...) or Oracle service
        """
        models = {
            "MinutesModel":  (self.minutes_model,   "minutes_model"),
            "RateModel":     (self.rate_model,       "rate_model"),
            "PtsRateModel":  (self.pts_rate_model,   "pts_rate_model"),
            "RebRateModel":  (self.reb_rate_model,   "reb_rate_model"),
        }

        for label, (model, filename) in models.items():
            if model is None:
                raise RuntimeError(
                    f"{label} has not been trained. "
                    "Train all models before saving."
                )
            pkl_path = MODELS_DIR / f"{filename}.pkl"
            txt_path = MODELS_DIR / f"{filename}.txt"
            joblib.dump(model, pkl_path)
            model.booster_.save_model(str(txt_path))
            print(f"  Saved {label:16s} → {pkl_path} | {txt_path}")

    @classmethod
    def load_minutes_model(cls) -> lgb.LGBMRegressor:
        """Loads the Minutes Model from disk (joblib format)."""
        return joblib.load(MODELS_DIR / "minutes_model.pkl")

    @classmethod
    def load_rate_model(cls) -> lgb.LGBMRegressor:
        """Loads the Assists Rate Model from disk (joblib format)."""
        return joblib.load(MODELS_DIR / "rate_model.pkl")

    @classmethod
    def load_pts_rate_model(cls) -> lgb.LGBMRegressor:
        """Loads the Points Rate Model from disk (joblib format)."""
        return joblib.load(MODELS_DIR / "pts_rate_model.pkl")

    @classmethod
    def load_reb_rate_model(cls) -> lgb.LGBMRegressor:
        """Loads the Rebounds Rate Model from disk (joblib format)."""
        return joblib.load(MODELS_DIR / "reb_rate_model.pkl")

    def run(self):
        """
        Full training run:
          1. Load feature store
          2. Train Model A (minutes, quantile)
          3. Train Model B (assists rate, Poisson)
          4. Train Model C (points rate, Poisson)
          5. Train Model D (rebounds rate, Poisson)
          6. Save all models to disk
        """
        df = self.load_feature_store()
        self.train_minutes_model(df)
        self.train_rate_model(df)
        self.train_pts_rate_model(df)
        self.train_reb_rate_model(df)
        self.save_models()
        print("\n✓ Training complete. Models saved to:", MODELS_DIR.resolve())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    trainer = ModelTrainer(
        train_end=TRAIN_END_DATE,
        validate_end=VALIDATE_END_DATE,
    )
    trainer.run()
