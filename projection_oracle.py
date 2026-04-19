"""
projection_oracle.py
--------------------
Projection Oracle microservice for the NBA Prop Projection System.

Loads pre-trained LightGBM models, queries the feature_store for the
most recent player features, and runs a 10,000-iteration Monte Carlo
simulation to produce a full distribution over projected stats
(assists, points, or rebounds).

Usage:
    oracle = ProjectionOracle()
    result = oracle.get_projection(player_id=203999, date="2024-11-01", opponent_id=1610612738)
    print(result)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from db import DATABASE_URL

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Constants — must mirror model_trainer.py exactly
# ---------------------------------------------------------------------------

MODELS_DIR = Path(__file__).parent / "models"

N_SIMULATIONS = 10_000
RNG_SEED      = 42

# Feature columns each model expects (order matters for LightGBM)
MINUTES_FEATURES = [
    "min_ewma_short",
    "min_ewma_long",
    "rest_days",
    "usage_rate_ewma_short",
    "usage_rate_ewma_long",
    "team_pace_10g",
    "missing_team_usage",
]

RATE_FEATURES = [
    "ast_ewma_short",
    "ast_ewma_long",
    "usage_rate_ewma_short",
    "usage_rate_ewma_long",
    "rest_days",
    "dvp_ast_allowed_15g",
    "missing_team_usage",
]

PTS_RATE_FEATURES = [
    "pts_ewma_short",
    "pts_ewma_long",
    "usage_rate_ewma_short",
    "usage_rate_ewma_long",
    "rest_days",
    "dvp_pts_allowed_15g",
    "missing_team_usage",
]

REB_RATE_FEATURES = [
    "reb_ewma_short",
    "reb_ewma_long",
    "usage_rate_ewma_short",
    "usage_rate_ewma_long",
    "rest_days",
    "dvp_reb_allowed_15g",
    "missing_team_usage",
]

# Column in feature_store that carries the rolling assists variance
AST_VAR_COL = "ast_var_15g"


# ---------------------------------------------------------------------------
# Projection result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProjectionResult:
    player_id:        int
    date:             str
    opponent_id:      int
    projected_minutes:        float
    projected_ast_per_minute: float
    base_projection:          float   # projected_minutes × projected_ast_per_minute
    mean_projection:          float   # Monte Carlo mean
    median_projection:        float   # Monte Carlo median
    prob_over_5_5:            float   # P(assists ≥ 6)
    prob_over_6_5:            float   # P(assists ≥ 7)
    simulation_std:           float   # Std-dev of simulated distribution
    n_simulations:            int

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dict (all values are Python scalars)."""
        return {
            "player_id":               self.player_id,
            "date":                    self.date,
            "opponent_id":             self.opponent_id,
            "projected_minutes":       round(self.projected_minutes, 3),
            "projected_ast_per_minute": round(self.projected_ast_per_minute, 4),
            "base_projection":         round(self.base_projection, 3),
            "mean_projection":         round(self.mean_projection, 3),
            "median_projection":       round(self.median_projection, 3),
            "prob_over_5_5":           round(self.prob_over_5_5, 4),
            "prob_over_6_5":           round(self.prob_over_6_5, 4),
            "simulation_std":          round(self.simulation_std, 4),
            "n_simulations":           self.n_simulations,
        }


# ---------------------------------------------------------------------------
# ProjectionOracle
# ---------------------------------------------------------------------------

class ProjectionOracle:
    """
    Stateless inference engine:
      1. Loads models once at construction time.
      2. Fetches the latest feature row per player from feature_store.
      3. Runs a Monte Carlo simulation to produce a full assist distribution.
    """

    def __init__(self, models_dir: Path = MODELS_DIR):
        # ---- Load models ----
        self.minutes_model: lgb.LGBMRegressor = self._load_model(
            models_dir / "minutes_model.pkl", "MinutesModel"
        )
        self.rate_model: lgb.LGBMRegressor = self._load_model(
            models_dir / "rate_model.pkl", "RateModel (assists)"
        )
        self.pts_rate_model: lgb.LGBMRegressor = self._load_model(
            models_dir / "pts_rate_model.pkl", "PtsRateModel"
        )
        self.reb_rate_model: lgb.LGBMRegressor = self._load_model(
            models_dir / "reb_rate_model.pkl", "RebRateModel"
        )

        # ---- Read-only database connection ----
        # execution_options(readonly=True) marks every connection from this engine
        # as read-only at the SQLAlchemy driver level.
        self.engine: Engine = create_engine(
            DATABASE_URL,
            execution_options={"readonly": True},
            pool_pre_ping=True,          # Discard stale connections gracefully
        )

        # Seeded RNG — deterministic simulations for reproducibility
        self._rng = np.random.default_rng(RNG_SEED)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_model(path: Path, label: str) -> lgb.LGBMRegressor:
        if not path.exists():
            raise FileNotFoundError(
                f"{label} not found at {path}. "
                "Run model_trainer.py first to train and save the models."
            )
        model = joblib.load(path)
        print(f"  Loaded {label} from {path}")
        return model

    def _fetch_latest_features(
        self, player_id: int, date: str, opponent_id: int
    ) -> pd.Series:
        """
        Fetches the single most-recent feature_store row for the given player
        strictly BEFORE the target date (no lookahead).

        The opponent_id is used to override dvp_ast_allowed_15g if a fresher
        opponent-specific DvP row exists for the date in question, giving
        intra-day accuracy for same-day scheduling use-cases.
        """
        # ---- Primary: latest player row before the target date ----
        player_query = text("""
            SELECT *
            FROM   feature_store
            WHERE  player_id  = :pid
              AND  game_date  < :gdate
            ORDER  BY game_date DESC
            LIMIT  1
        """)

        # ---- Secondary: latest DvP reading for the specific opponent ----
        # This allows the oracle to reflect the opponent's most recent
        # defensive form even if it post-dates the player's last game.
        dvp_query = text("""
            SELECT dvp_ast_allowed_15g, dvp_pts_allowed_15g, dvp_reb_allowed_15g
            FROM   feature_store
            WHERE  opp_team_id = :oid
              AND  game_date   < :gdate
            ORDER  BY game_date DESC
            LIMIT  1
        """)

        with self.engine.connect() as conn:
            row_df = pd.read_sql(
                player_query,
                conn,
                params={"pid": player_id, "gdate": date},
            )

            dvp_df = pd.read_sql(
                dvp_query,
                conn,
                params={"oid": opponent_id, "gdate": date},
            )

        if row_df.empty:
            raise ValueError(
                f"No feature_store rows found for player_id={player_id} "
                f"before {date}. Has this player appeared in the dataset?"
            )

        row = row_df.iloc[0].copy()

        # Patch in the fresher opponent DvP if available
        if not dvp_df.empty:
            for col in ["dvp_ast_allowed_15g", "dvp_pts_allowed_15g", "dvp_reb_allowed_15g"]:
                if col in dvp_df.columns and not pd.isna(dvp_df.iloc[0].get(col)):
                    row[col] = dvp_df.iloc[0][col]

        return row

    # ------------------------------------------------------------------
    # Monte Carlo simulation
    # ------------------------------------------------------------------

    def _run_monte_carlo(
        self,
        base_projection: float,
        ast_variance: float,
    ) -> np.ndarray:
        """
        Simulates N_SIMULATIONS games using a two-stage sampling approach:

        Stage 1 — Gaussian draw:
            Sample a continuous assist rate from N(base_projection, σ),
            where σ = sqrt(ast_variance). This captures the EWMA model
            uncertainty encoded by the 15-game rolling variance.

        Stage 2 — Poisson draw:
            Pass each Gaussian sample as the lambda to np.random.poisson.
            This is the Poisson-Normal (compound) model, which properly
            represents the discrete, count-based nature of assists while
            also respecting the continuous uncertainty in the rate estimate.
            Lambdas are floor-clipped at 1e-6 to prevent invalid Poisson inputs.
        """
        sigma = float(np.sqrt(max(ast_variance, 0.0)))

        # Stage 1: sample per-game rate estimates
        rate_samples = self._rng.normal(
            loc=base_projection, scale=sigma, size=N_SIMULATIONS
        )

        # Clamp to non-negative — a rate can't be negative
        rate_samples = np.clip(rate_samples, a_min=1e-6, a_max=None)

        # Stage 2: sample discrete assist counts from each rate
        simulated_assists = self._rng.poisson(lam=rate_samples)

        return simulated_assists.astype(np.float64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_projection(
        self,
        player_id: int,
        date: str,
        opponent_id: int,
    ) -> dict[str, Any]:
        """
        Generates a full Monte Carlo assist projection for a player.

        Parameters
        ----------
        player_id   : NBA player_id (integer, matches fact_player_logs).
        date        : Target game date as 'YYYY-MM-DD'. Features are pulled
                      from the row immediately preceding this date.
        opponent_id : team_id of the opposing team (used to refresh DvP).

        Returns
        -------
        JSON-serializable dict — see ProjectionResult.to_dict() for schema.
        """
        # ---- Step 0: Fetch feature row ----
        row = self._fetch_latest_features(player_id, date, opponent_id)

        # ---- Step 1: Minutes projection ----
        minutes_input = pd.DataFrame([row[MINUTES_FEATURES]], dtype=float)
        projected_minutes = float(
            np.clip(self.minutes_model.predict(minutes_input)[0], a_min=0, a_max=None)
        )

        # ---- Step 2: Assists-per-minute projection ----
        # Patch rest_days from current date context rather than stale last-game value
        rate_row = row[RATE_FEATURES].copy()
        rate_input = pd.DataFrame([rate_row], dtype=float)
        projected_ast_per_min = float(
            np.clip(self.rate_model.predict(rate_input)[0], a_min=0, a_max=None)
        )

        # ---- Base calculation ----
        base_projection = projected_minutes * projected_ast_per_min

        # ---- Step 3: Monte Carlo simulation ----
        ast_variance = float(row.get(AST_VAR_COL, 0.0) or 0.0)
        simulations  = self._run_monte_carlo(base_projection, ast_variance)

        # ---- Aggregate simulation outputs ----
        mean_proj   = float(np.mean(simulations))
        median_proj = float(np.median(simulations))
        prob_over_5_5 = float(np.mean(simulations >= 6))   # P(assists ≥ 6)
        prob_over_6_5 = float(np.mean(simulations >= 7))   # P(assists ≥ 7)
        sim_std       = float(np.std(simulations))

        result = ProjectionResult(
            player_id=player_id,
            date=date,
            opponent_id=opponent_id,
            projected_minutes=projected_minutes,
            projected_ast_per_minute=projected_ast_per_min,
            base_projection=base_projection,
            mean_projection=mean_proj,
            median_projection=median_proj,
            prob_over_5_5=prob_over_5_5,
            prob_over_6_5=prob_over_6_5,
            simulation_std=sim_std,
            n_simulations=N_SIMULATIONS,
        )

        return result.to_dict()

    # Supported stats → their variance column in feature_store
    _STAT_VARIANCE_COL: dict[str, str] = {
        "assists": "ast_var_15g",
        "points":  "pts_var_15g",
        "rebounds": "reb_var_15g",
    }

    def compute_missing_usage(
        self, ruled_out_ids: list[int], date: str
    ) -> float:
        """
        Sums the usage_rate_ewma_long of each ruled-out player by querying
        their latest feature_store row before `date`.

        Returns 0.0 if the list is empty or none of the players are found.
        """
        if not ruled_out_ids:
            return 0.0

        total = 0.0
        with self.engine.connect() as conn:
            for pid in ruled_out_ids:
                query = text("""
                    SELECT usage_rate_ewma_long
                    FROM   feature_store
                    WHERE  player_id = :pid
                      AND  game_date < :gdate
                    ORDER  BY game_date DESC
                    LIMIT  1
                """)
                result = conn.execute(
                    query, {"pid": pid, "gdate": date}
                ).fetchone()
                if result and result[0] is not None:
                    total += float(result[0])

        return total

    def get_prob_over_line(
        self,
        player_id: int,
        date: str,
        opponent_id: int,
        stat: str,
        line: float,
        ruled_out_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """
        Returns the Monte Carlo probability that `stat` exceeds `line` for the
        given player in the given game context.

        Parameters
        ----------
        stat : One of 'assists', 'points', 'rebounds'.
        line : The sportsbook prop line (may be fractional, e.g. 6.5).
        ruled_out_ids : Optional list of player_ids who are ruled out.
                        Their usage_rate_ewma_long will be summed and
                        override the missing_team_usage feature.

        Returns
        -------
        dict with keys:
            base_projection   : float  — model's point estimate
            prob_over         : float  — P(stat > line) from 10k simulations
            mean_projection   : float  — simulation mean
            median_projection : float  — simulation median
            simulation_std    : float  — simulation standard deviation
        """
        stat = stat.lower().strip()
        if stat not in self._STAT_VARIANCE_COL:
            raise ValueError(
                f"Unsupported stat '{stat}'. "
                f"Choose from: {list(self._STAT_VARIANCE_COL.keys())}"
            )

        row = self._fetch_latest_features(player_id, date, opponent_id)

        # Live override: recompute missing_team_usage from ruled-out list
        if ruled_out_ids:
            row["missing_team_usage"] = self.compute_missing_usage(
                ruled_out_ids, date
            )

        # All three stats share the minutes projection
        minutes_input = pd.DataFrame([row[MINUTES_FEATURES]], dtype=float)
        proj_min = float(
            np.clip(self.minutes_model.predict(minutes_input)[0], 0, None)
        )

        # Resolve rate projection via the stat-specific model
        if stat == "assists":
            rate_input = pd.DataFrame([row[RATE_FEATURES]], dtype=float)
            proj_rate = float(
                np.clip(self.rate_model.predict(rate_input)[0], 0, None)
            )
        elif stat == "points":
            rate_input = pd.DataFrame([row[PTS_RATE_FEATURES]], dtype=float)
            proj_rate = float(
                np.clip(self.pts_rate_model.predict(rate_input)[0], 0, None)
            )
        elif stat == "rebounds":
            rate_input = pd.DataFrame([row[REB_RATE_FEATURES]], dtype=float)
            proj_rate = float(
                np.clip(self.reb_rate_model.predict(rate_input)[0], 0, None)
            )

        base = proj_min * proj_rate

        var_col = self._STAT_VARIANCE_COL[stat]
        variance = float(row.get(var_col, 0.0) or 0.0)
        simulations = self._run_monte_carlo(base, variance)

        # P(X > line): correct for both fractional (6.5) and integer (6) lines
        prob_over = float(np.mean(simulations > line))

        return {
            "stat":             stat,
            "line":             line,
            "base_projection":  round(base, 3),
            "prob_over":        round(prob_over, 4),
            "mean_projection":  round(float(np.mean(simulations)), 3),
            "median_projection": round(float(np.median(simulations)), 3),
            "simulation_std":   round(float(np.std(simulations)), 4),
        }

    def batch_projections(
        self,
        requests: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Convenience wrapper for multi-player projection runs.

        Parameters
        ----------
        requests : List of dicts, each with keys: player_id, date, opponent_id.

        Returns
        -------
        List of projection dicts in the same order as `requests`.
        Errors for individual players are caught and returned inline so one
        failure does not abort the entire batch.
        """
        results = []
        for req in requests:
            try:
                proj = self.get_projection(
                    player_id=req["player_id"],
                    date=req["date"],
                    opponent_id=req["opponent_id"],
                )
                results.append(proj)
            except Exception as exc:
                results.append({
                    "player_id":   req.get("player_id"),
                    "date":        req.get("date"),
                    "opponent_id": req.get("opponent_id"),
                    "error":       str(exc),
                })
        return results


# ---------------------------------------------------------------------------
# Entry point — quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    oracle = ProjectionOracle()

    # Replace with a real player_id and opponent_id from your database
    projection = oracle.get_projection(
        player_id=203999,       # Nikola Jokić (example)
        date="2024-11-15",
        opponent_id=1610612738, # Boston Celtics (example)
    )

    print(json.dumps(projection, indent=2))
