"""
feature_engineer.py
-------------------
Feature Store Builder for the NBA Prop Projection System.

Reads raw FactPlayerLogs from PostgreSQL, engineers rolling metrics,
and writes the result to the `feature_store` table.

All rolling calculations use `.shift(1)` to prevent lookahead bias:
A feature for Game N is computed from Games 1..N-1 only.
"""

import pandas as pd
import numpy as np
from sqlalchemy import text
from db import engine


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EWMA_SPANS = {"short": 10, "long": 20}
VAR_WINDOW = 15
PACE_WINDOW = 10
DVP_WINDOW = 15
MAX_REST_DAYS = 7

# Columns required for EWMA and variance calculations
EWMA_COLS = ["min", "pts", "ast", "reb", "usage_rate"]
VAR_COLS = ["pts", "ast", "reb"]

# Cols needed for DvP opponent parsing
MATCHUP_OPPONENT_PATTERN = r"(?:vs\.|@)\s+([A-Z]{2,3})"


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _player_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Return df sorted by player_id, then chronological game_date."""
    return df.sort_values(["player_id", "game_date"]).reset_index(drop=True)


def _team_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Return df sorted by team_id, then chronological game_date."""
    return df.sort_values(["team_id", "game_date"]).reset_index(drop=True)


def _ewma_shifted(series: pd.Series, span: int) -> pd.Series:
    """
    Computes EWMA with `span`, then shifts by 1 to avoid lookahead.
    The first row per group is always NaN (no prior games).
    """
    return series.ewm(span=span, min_periods=1).mean().shift(1)


def _rolling_var_shifted(series: pd.Series, window: int) -> pd.Series:
    """
    Computes rolling variance with `window`, then shifts by 1.
    Requires at least `window` prior games; shorter histories yield NaN.
    """
    return series.rolling(window=window, min_periods=window).var().shift(1)


def _rolling_mean_shifted(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean, shifted by 1 to enforce no-lookahead."""
    return series.rolling(window=window, min_periods=window).mean().shift(1)


# ---------------------------------------------------------------------------
# FeatureEngineer
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """
    Loads raw FactPlayerLogs from PostgreSQL, engineers all features,
    and writes the result to the `feature_store` table.
    """

    def __init__(self):
        self.engine = engine
        self.df: pd.DataFrame = pd.DataFrame()

    # ------------------------------------------------------------------
    # 1. Data Loading
    # ------------------------------------------------------------------

    def load_raw_data(self) -> pd.DataFrame:
        """
        Loads all rows from fact_player_logs.
        Derives `usage_rate` (a proxy: tov-adjusted shot share per minute)
        and extracts the opponent team abbreviation from the `matchup` column.
        """
        query = text("""
            SELECT
                game_id,
                player_id,
                player_name,
                team_id,
                game_date,
                matchup,
                wl,
                min,
                pts,
                ast,
                reb,
                tov,
                stl,
                blk,
                fgm,
                fga,
                fg_pct,
                fg3m,
                fg3a,
                fg3_pct,
                ftm,
                fta,
                ft_pct
            FROM fact_player_logs
            ORDER BY player_id, game_date ASC
        """)

        with self.engine.connect() as conn:
            df = pd.read_sql(query, conn, parse_dates=["game_date"])

        if df.empty:
            raise ValueError("fact_player_logs is empty. Run the ingestion pipeline first.")

        # ---- Derive usage_rate proxy ----
        # Formula: (FGA + 0.44*FTA + TOV) / MAX(MIN, 1)
        # Normalizes offensive load to per-minute so it is meaningful for DNP-edge cases.
        df["usage_rate"] = (
            df["fga"].fillna(0) + 0.44 * df["fta"].fillna(0) + df["tov"].fillna(0)
        ) / df["min"].clip(lower=1)

        # ---- Parse opponent abbreviation from matchup string ----
        # matchup is formatted as "NYK vs. BOS" or "NYK @ BOS"
        df["opp_abbr"] = (
            df["matchup"]
            .str.extract(MATCHUP_OPPONENT_PATTERN, expand=False)
        )

        # ---- Append dummy "Next Game" rows for live inference ----
        df = self._append_next_game_rows(df)

        # ---- Derive position from player_name as a placeholder ----
        # NOTE: The `fact_player_logs` schema does not include a position column.
        # For DvP to be meaningful you should join an external player-position lookup.
        # Here we load it from the `player_positions` table if it exists, otherwise
        # create a dummy 'UNKNOWN' column so the pipeline still runs end-to-end.
        df["position"] = self._load_positions(df["player_id"])

        self.df = df
        print(f"Loaded {len(df):,} rows from fact_player_logs.")
        return df

    def _load_positions(self, player_id_series: pd.Series) -> pd.Series:
        """
        Attempts to load player positions from a `player_positions` table.
        Falls back to 'UNKNOWN' if the table does not exist.
        Schema expected: player_id (int), position (str, e.g. 'G', 'F', 'C').
        """
        try:
            query = text("SELECT player_id, position FROM player_positions")
            with self.engine.connect() as conn:
                pos_df = pd.read_sql(query, conn)
            pos_map = pos_df.set_index("player_id")["position"].to_dict()
            return player_id_series.map(pos_map).fillna("UNKNOWN")
        except Exception:
            print(
                "  [WARN] `player_positions` table not found. "
                "DvP grouping will use 'UNKNOWN' as position. "
                "Create a player_positions table (player_id, position) for accurate DvP metrics."
            )
            return pd.Series("UNKNOWN", index=player_id_series.index)

    def _append_next_game_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Finds the most recent game for every player and appends a 'dummy' row
        dated one day later. This row will have NaN for all box score stats.
        When the .shift(1) rolling features are computed locally, they will roll
        the player's actual latest stats onto this dummy row. 
        This is what the ProjectionOracle queries for live daily inference!
        """
        # Get the latest row per player
        idx = df.groupby("player_id")["game_date"].idxmax()
        latest_games = df.loc[idx].copy()

        # Advance the date by 1 day to represent "Next Game"
        latest_games["game_date"] = latest_games["game_date"] + pd.Timedelta(days=1)

        # Nullify all stats (we don't know the future)
        stat_cols = ["min", "pts", "ast", "reb", "tov", "stl", "blk", 
                     "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", 
                     "ftm", "fta", "ft_pct", "usage_rate", "matchup", "wl"]
        for col in stat_cols:
            if col in latest_games.columns:
                latest_games[col] = np.nan

        # Append to the main dataframe
        df_extended = pd.concat([df, latest_games], ignore_index=True)
        # Re-sort to maintain strict chronological order per player
        return df_extended.sort_values(["player_id", "game_date"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 2. Rolling Production Metrics
    # ------------------------------------------------------------------

    def add_ewma_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds per-player EWMA features (span 10 and 20) for EWMA_COLS.
        Shift(1) is baked into _ewma_shifted to prevent lookahead.
        """
        df = _player_sort(df)
        g = df.groupby("player_id", sort=False)

        for col in EWMA_COLS:
            if col not in df.columns:
                print(f"  [WARN] Column '{col}' not found, skipping EWMA.")
                continue
            for label, span in EWMA_SPANS.items():
                feature_name = f"{col}_ewma_{label}"
                df[feature_name] = g[col].transform(
                    lambda s, sp=span: _ewma_shifted(s, sp)
                )

        print(f"  Added EWMA features: spans {list(EWMA_SPANS.values())}")
        return df

    def add_rolling_variance(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds per-player {VAR_WINDOW}-game rolling variance for VAR_COLS.
        Used downstream for Monte Carlo spread estimation.
        """
        df = _player_sort(df)
        g = df.groupby("player_id", sort=False)

        for col in VAR_COLS:
            if col not in df.columns:
                print(f"  [WARN] Column '{col}' not found, skipping variance.")
                continue
            feature_name = f"{col}_var_{VAR_WINDOW}g"
            df[feature_name] = g[col].transform(
                lambda s, w=VAR_WINDOW: _rolling_var_shifted(s, w)
            )

        print(f"  Added {VAR_WINDOW}-game rolling variance for: {VAR_COLS}")
        return df

    # ------------------------------------------------------------------
    # 3. Contextual & Matchup Metrics
    # ------------------------------------------------------------------

    def add_rest_days(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes calendar days between consecutive games per player.
        Capped at MAX_REST_DAYS (7) to bound the distribution.
        First game per player is NaN (no prior game to compare against).
        """
        df = _player_sort(df)
        df["rest_days"] = df.groupby("player_id")["game_date"].transform(
            lambda s: s.diff().dt.days.clip(upper=MAX_REST_DAYS)
        )
        # diff() inherently excludes the current game's date — equivalent to shift(1) on dates
        print(f"  Added rest_days (capped at {MAX_REST_DAYS}).")
        return df

    def add_team_pace(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates a {PACE_WINDOW}-game rolling average of (FGA + TOV) per team,
        used as a proxy for team pace. Shifted by 1 per game to avoid lookahead.

        Since multiple players share the same game, we:
        1. Aggregate FGA + TOV per team per game date (one row per team-game).
        2. Compute the shifting rolling mean on that aggregated series.
        3. Map the result back onto the player-level DataFrame via a merge.
        """
        df = _team_sort(df)

        # Step 1: Aggregate pace proxy to team-game level
        team_game = (
            df.groupby(["team_id", "game_date"], sort=True)
            .agg(team_fga=("fga", "sum"), team_tov=("tov", "sum"))
            .reset_index()
        )
        team_game["pace_proxy"] = team_game["team_fga"] + team_game["team_tov"]

        # Step 2: Rolling mean with shift(1) at team level
        team_game = team_game.sort_values(["team_id", "game_date"])
        team_game[f"team_pace_{PACE_WINDOW}g"] = team_game.groupby("team_id")[
            "pace_proxy"
        ].transform(
            lambda s: _rolling_mean_shifted(s, PACE_WINDOW)
        )

        # Step 3: Merge back onto player rows (many-to-one on team_id + game_date)
        df = df.merge(
            team_game[["team_id", "game_date", f"team_pace_{PACE_WINDOW}g"]],
            on=["team_id", "game_date"],
            how="left",
        )
        print(f"  Added team_pace_{PACE_WINDOW}g.")
        return df

    def add_dvp(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Defense vs. Position (DvP):
        Trailing {DVP_WINDOW}-game average of pts, ast, and reb *allowed*
        by the opponent to the player's position group.

        Algorithm:
        1. For each game, map the opponent abbreviation to a team_id.
        2. Treat each player's stats as *allowed* from the opponent team's perspective.
        3. Aggregate allowed stats at the (opp_team_id, position, game_date) level.
        4. Compute a no-lookahead rolling mean.
        5. Merge back onto the original player frame.
        """
        # ---- Step 1: Build opp_abbr → team_id mapping ----
        # We derive this from the data itself: each team has a consistent abbreviation
        # embedded in their own matchup strings.
        abbr_to_team_id = self._build_abbr_to_team_id_map(df)

        df = df.copy()
        df["opp_team_id"] = df["opp_abbr"].map(abbr_to_team_id)

        # ---- Step 2: Build the "allowed stats" view ----
        # Each row is: the opponent (opp_team_id) allowed pts/ast/reb to a given position
        allowed = df[["game_date", "opp_team_id", "position", "pts", "ast", "reb"]].copy()
        allowed = allowed.dropna(subset=["opp_team_id"])
        allowed["opp_team_id"] = allowed["opp_team_id"].astype(int)

        # ---- Step 3: Aggregate per (opp_team_id, position, game_date) ----
        # Use mean (per player matchup) — sum would over-count since multiple players appear
        dvp_agg = (
            allowed.groupby(["opp_team_id", "position", "game_date"], sort=True)
            .agg(
                dvp_pts_allowed=("pts", "mean"),
                dvp_ast_allowed=("ast", "mean"),
                dvp_reb_allowed=("reb", "mean"),
            )
            .reset_index()
        )

        # ---- Step 4: Rolling mean with shift(1) per (opp_team_id, position) ----
        dvp_agg = dvp_agg.sort_values(["opp_team_id", "position", "game_date"])
        for col in ["dvp_pts_allowed", "dvp_ast_allowed", "dvp_reb_allowed"]:
            out_col = f"{col}_{DVP_WINDOW}g"
            dvp_agg[out_col] = dvp_agg.groupby(["opp_team_id", "position"])[col].transform(
                lambda s, w=DVP_WINDOW: _rolling_mean_shifted(s, w)
            )

        # Drop the non-shifted raw columns; keep only the trailing-window versions
        dvp_agg = dvp_agg.drop(
            columns=["dvp_pts_allowed", "dvp_ast_allowed", "dvp_reb_allowed"]
        )

        # ---- Step 5: Merge back onto player-level rows ----
        # Join on: the opponent the player *faced* == opp_team_id, position, game_date
        df = df.merge(
            dvp_agg,
            left_on=["opp_team_id", "position", "game_date"],
            right_on=["opp_team_id", "position", "game_date"],
            how="left",
        )

        print(
            f"  Added DvP features (trailing {DVP_WINDOW}g): "
            "dvp_pts_allowed, dvp_ast_allowed, dvp_reb_allowed."
        )
        return df

    def _build_abbr_to_team_id_map(self, df: pd.DataFrame) -> dict:
        """
        Derives a {abbr → team_id} mapping from the data.
        Heuristic: parse each player's own team abbreviation from matchup
        (the substring before 'vs.' or '@') and pair it with their team_id.
        """
        # Extract the home-team abbreviation (always left of 'vs.' or '@')
        own_abbr = df["matchup"].str.extract(r"^([A-Z]{2,3})\s+(?:vs\.|@)", expand=False)
        mapping_df = (
            pd.DataFrame({"abbr": own_abbr, "team_id": df["team_id"]})
            .dropna()
            .drop_duplicates("abbr")
        )
        return mapping_df.set_index("abbr")["team_id"].to_dict()

    # ------------------------------------------------------------------
    # 4. Build & Persist
    # ------------------------------------------------------------------

    def build_features(self) -> pd.DataFrame:
        """
        Orchestrates all feature engineering steps, drops NaN rows introduced
        by rolling windows, and writes the feature store to PostgreSQL.
        """
        print("=" * 60)
        print("NBA Feature Store Builder")
        print("=" * 60)

        # Load raw data
        df = self.load_raw_data()

        # --- Rolling production metrics ---
        print("\n[1/3] Computing rolling production metrics...")
        df = self.add_ewma_features(df)
        df = self.add_rolling_variance(df)

        # --- Contextual & matchup metrics ---
        print("\n[2/3] Computing contextual and matchup metrics...")
        df = self.add_rest_days(df)
        df = self.add_team_pace(df)
        df = self.add_dvp(df)

        # --- Drop rows with NaN from rolling windows ---
        # The mandatory shift(1) creates NaN for a player's first game(s).
        # Rolling windows with min_periods=window introduce additional NaNs.
        # CRITICAL: We only drop rows missing the *engineered features*, not raw stats.
        # The dummy "Next Game" projection rows have NaN for raw stats (pts, ast)
        # but valid rolling features. 
        initial_rows = len(df)
        
        # Subset of columns that must not be NaN (the features the model uses)
        feature_cols = [
            "min_ewma_short", "ast_ewma_short", "ast_var_15g", 
            "usage_rate_ewma_short", "rest_days"
        ]
        
        # Only drop rows if they are missing the core rolling features
        df = df.dropna(subset=feature_cols).reset_index(drop=True)
        
        dropped = initial_rows - len(df)
        print(
            f"\n  Dropped {dropped:,} rows lacking sufficient history for features "
            f"({dropped / initial_rows:.1%} of total). "
            f"{len(df):,} rows remain (including live inference rows)."
        )

        # --- Persist to feature_store table ---
        print("\n[3/3] Writing to feature_store table...")
        self._persist(df)

        print("\n✓ Feature Store built successfully.")
        print("=" * 60)
        return df

    def _persist(self, df: pd.DataFrame):
        """
        Writes the feature DataFrame to the `feature_store` PostgreSQL table.
        Uses `replace` on the first run; subsequent daily runs should use
        the upsert strategy from main.py if incremental loading is preferred.
        """
        df.to_sql(
            name="feature_store",
            con=self.engine,
            if_exists="replace",      # Drop & recreate on each full rebuild
            index=False,
            chunksize=5000,           # Stream in 5k-row chunks to bound memory
            method="multi",           # Use executemany for batched inserts
        )
        print(f"  Wrote {len(df):,} rows to 'feature_store' table.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    engineer = FeatureEngineer()
    feature_df = engineer.build_features()
    print(f"\nFeature store shape: {feature_df.shape}")
    print(feature_df.dtypes)
