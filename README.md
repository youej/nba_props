# NBA Prop Projection System

A quantitative end-to-end pipeline for projecting NBA player props, computing betting edge, and estimating Expected Value (EV) via Monte Carlo simulation.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Architecture & File Reference](#2-architecture--file-reference)
3. [Setup & Execution](#3-setup--execution)
4. [Data Ingestion](#4-data-ingestion)
5. [Feature Engineering](#5-feature-engineering)
6. [Model Training](#6-model-training)
7. [Projection Oracle & Monte Carlo Simulation](#7-projection-oracle--monte-carlo-simulation)
8. [Edge & EV Calculator](#8-edge--ev-calculator)
9. [Known Limitations & Future Work](#9-known-limitations--future-work)

---

## 1. System Overview

This system answers a single operational question each day:

> *Given a sportsbook's prop line and American odds, does the model believe there is exploitable edge?*

The pipeline is divided into five sequential stages:

```
NBA API  →  fact_player_logs  →  feature_store  →  LightGBM Models  →  Monte Carlo  →  Edge/EV
(raw)       dim_player_positions  (PostgreSQL)      (4 models)          (10k sims)     (CLI)
```

Each stage is independently runnable as a standalone Python script, making it easy to refresh only the components that need updating (e.g., run `main.py` daily to append new games without retraining).

---

## 2. Architecture & File Reference

```
nba_props/
├── db.py                  # SQLAlchemy ORM models + engine factory
├── nba_client.py          # NBA API client with retry/rate-limit logic
├── main.py                # Ingestion pipeline entrypoint
├── feature_engineer.py    # Feature Store builder
├── model_trainer.py       # LightGBM training pipeline (4 models)
├── projection_oracle.py   # Inference + Monte Carlo engine
├── manual_edge.py         # CLI edge & EV calculator
└── models/
    ├── minutes_model.pkl      # Model A: Quantile regression (minutes)
    ├── rate_model.pkl         # Model B: Poisson regression (assists/min)
    ├── pts_rate_model.pkl     # Model C: Poisson regression (points/min)
    └── reb_rate_model.pkl     # Model D: Poisson regression (rebounds/min)
```

### Database Tables

| Table | Rows (approx.) | Description |
|---|---|---|
| `fact_player_logs` | ~142,000 | Raw per-game player stats from nba_api |
| `dim_player_positions` | ~800 | Player → position mapping (G/F/C) from PlayerIndex |
| `feature_store` | ~130,000 | Engineered features — one row per player-game |

---

## 3. Setup & Execution

### Prerequisites

```bash
pip install pandas sqlalchemy psycopg2-binary lightgbm scikit-learn \
            nba_api joblib tenacity numpy
```

PostgreSQL 14+ must be running. Set the database connection string via environment variable or accept the default in `db.py`:

```bash
export DATABASE_URL="postgresql://postgres:yourpassword@127.0.0.1:5432/nba_db"
```

### Running the Full Pipeline

Execute steps in strict order:

```bash
# 1. Ingest raw game logs + player positions (run daily to stay current)
python main.py

# 2. Rebuild the feature store (run after ingestion)
python feature_engineer.py

# 3. Retrain models (optional — run weekly or when features change)
python model_trainer.py

# 4. Query the oracle on a specific prop
python manual_edge.py \
    --player "Derrick White" \
    --opponent MIL \
    --date 2026-03-07 \
    --stat assists \
    --line 6.5 \
    --odds -115
```

### Daily Refresh (Recommended)

`main.py` uses `ON CONFLICT DO NOTHING` on `(game_id, player_id)` — safe to run idempotently every day:

```bash
python main.py && python feature_engineer.py
```

Only retrain models (`model_trainer.py`) weekly or when you extend the feature set.

> **Tip:** Use `/refresh` in the agent CLI to run the full pipeline automatically.

---

## 4. Data Ingestion

**Files:** `nba_client.py`, `main.py`, `db.py`

### Game Logs

Data is fetched from the official NBA Stats API using the `nba_api` Python package via the `PlayerGameLogs` endpoint. This returns one row per player per game containing all standard box-score statistics.

The system currently ingests the last 3 seasons:
```python
seasons = ['2023-24', '2024-25', '2025-26']
```

Modify `NBAClient.__init__` in `nba_client.py` to change the window.

### Player Positions

Player positions are fetched in bulk via the `PlayerIndex` endpoint — one API call per season. Raw position codes (`G`, `F`, `C`, `C-F`, `F-G`, etc.) are mapped to broad categories using a closest-to-basket priority heuristic:

| Raw Position | Mapped |
|---|---|
| `G`, `G-F` | G |
| `F`, `F-G` | F |
| `C`, `C-F`, `F-C` | C |

Positions are stored in `dim_player_positions` and used for position-accurate Defense vs. Position (DvP) features.

### Rate Limiting & Retry Logic

The NBA Stats API enforces aggressive rate limiting. The client implements:
- **2-second sleep** between each season request
- **Exponential backoff retry** via `tenacity` (up to 3 attempts, wait 2–10s)

### Upsert Strategy

- Game logs: `ON CONFLICT DO NOTHING` — idempotent, never produces duplicates.
- Player positions: `ON CONFLICT DO UPDATE` — positions stay current across seasons.

---

## 5. Feature Engineering

**File:** `feature_engineer.py`

### Anti-Lookahead Guarantee

**Every single feature is computed with `.shift(1)` applied after the rolling calculation.** A feature for Game N is derived exclusively from Games 1 through N-1. This prevents data leakage during training and matches real-world inference conditions.

### Live Inference Rows

For every player, a dummy "next-game" row is appended dated one day after their last real game. The `.shift(1)` rolling logic naturally causes the player's latest available stats to land on this dummy row — enabling the Oracle to query for projections on today's games.

---

### 5.1 Rolling Production Metrics — EWMA

**Exponentially Weighted Moving Averages** at two timescales for five statistics:

| Feature | Stat | Span |
|---|---|---|
| `min_ewma_short/long` | Minutes | 10 / 20 games |
| `pts_ewma_short/long` | Points | 10 / 20 games |
| `ast_ewma_short/long` | Assists | 10 / 20 games |
| `reb_ewma_short/long` | Rebounds | 10 / 20 games |
| `usage_rate_ewma_short/long` | Usage Rate | 10 / 20 games |

The dual-horizon design captures two momentum signals:
- **Short EWMA** = recent form (last ~2 weeks)
- **Long EWMA** = season-level tendency (role, scheme, health)

---

### 5.2 Rolling Variance

**15-game rolling variance** for points, assists, and rebounds (`pts_var_15g`, `ast_var_15g`, `reb_var_15g`). Serves dual roles:
1. **Model input** — distinguishes high-variance vs. consistent players
2. **Monte Carlo spread** — used as the Gaussian noise parameter in simulation

---

### 5.3 Rest Days

Calendar days between consecutive games per player, capped at 7. Computed via `diff()` on sorted dates (inherently no-lookahead).

---

### 5.4 Symmetric Game Pace

Team pace is a strong contextual feature — a fast-paced game produces more possessions and therefore higher counting stats.

**Pace proxy:** Trailing 10-game rolling average of `(FGA + TOV)` aggregated to team-game level.

The system computes **symmetric** pace by pulling both sides:

| Feature | Description |
|---|---|
| `team_pace_10g` | Player's own team trailing pace |
| `opp_pace_10g` | Opponent's trailing pace |
| `expected_game_pace` | `(team_pace_10g + opp_pace_10g) / 2` |

This gives the expected pace environment for the specific matchup — a fast team playing a slow team gets a blended estimate rather than a one-sided view.

---

### 5.5 Defense vs. Position (DvP)

DvP measures how many points/assists/rebounds a specific opponent has historically allowed to players at the same **position** (G/F/C).

**Algorithm:**
1. Parse opponent abbreviation from the matchup string
2. Map each player's stats as "allowed" from the opponent's perspective
3. Aggregate at the `(opp_team_id, position, game_date)` level
4. Compute trailing 15-game rolling mean with `.shift(1)` per `(opp_team_id, position)` group

**Output features:**

| Feature | Meaning |
|---|---|
| `dvp_pts_allowed_15g` | Trailing 15-game avg points allowed by opponent to this position |
| `dvp_ast_allowed_15g` | Trailing 15-game avg assists allowed by opponent to this position |
| `dvp_reb_allowed_15g` | Trailing 15-game avg rebounds allowed by opponent to this position |

The Oracle also performs a **live DvP override** at inference time — it queries the opponent's most recent DvP value, even if the player's last game was weeks ago.

---

## 6. Model Training

**File:** `model_trainer.py`

### 6.1 Chronological Train/Val/Test Split

**No shuffling. No random state. Date-based partitioning only.**

| Partition | Date Range |
|---|---|
| Train | Nov 2021 – Apr 2024 |
| Validation | Apr 2024 – Dec 2024 |
| Test (holdout) | Jan 2025 – present |

Early stopping is evaluated on the validation set. The test set is fully held out.

---

### 6.2 Model A — Minutes (Quantile Regression)

**Objective:** Predict median minutes played (`alpha=0.5`).

Quantile regression at the median is robust to blowout-game outliers that skew standard MSE regression.

| Feature | Purpose |
|---|---|
| `min_ewma_short` | Recent minutes trend |
| `min_ewma_long` | Seasonal minutes baseline |
| `rest_days` | Fatigue/freshness proxy |
| `usage_rate_ewma_short` | High usage → more minutes |
| `usage_rate_ewma_long` | Long-term role indicator |
| `team_pace_10g` | Pace affects rotation depth |

**Test performance:** MAE 5.0 min | RMSE 6.6 min

---

### 6.3 Models B/C/D — Rate Models (Poisson Regression)

Three dedicated Poisson rate models, one per stat category:

| Model | Target | DvP Feature | Test MAE |
|---|---|---|---|
| **B** — Assists Rate | `ast / min` | `dvp_ast_allowed_15g` | 0.062 |
| **C** — Points Rate | `pts / min` | `dvp_pts_allowed_15g` | 0.192 |
| **D** — Rebounds Rate | `reb / min` | `dvp_reb_allowed_15g` | 0.092 |

All three share the same structure — stat-specific EWMA features (short/long), `usage_rate` EWMA, `rest_days`, and the stat-specific DvP column. All use `objective='poisson'` with a log-link, guaranteeing non-negative predictions.

**Shared features across all three rate models:**
- `{stat}_ewma_short` / `{stat}_ewma_long`
- `usage_rate_ewma_short` / `usage_rate_ewma_long`
- `rest_days`
- `dvp_{stat}_allowed_15g`

**Shared hyperparameters:** 600 estimators, learning rate 0.03, 63 leaves, early stopping on validation set (patience 50).

---

### 6.4 Model Artifacts

Each model is saved in two formats:

| File | Use Case |
|---|---|
| `*.pkl` | Load in Python via `joblib.load()` — used by the Oracle |
| `*.txt` | LightGBM native format — portable across bindings (Go, C++, etc.) |

---

## 7. Projection Oracle & Monte Carlo Simulation

**File:** `projection_oracle.py`

### 7.1 Inference Pipeline

For a given `(player_id, date, opponent_id, stat)`:

```
Step 1:  Fetch most recent feature_store row WHERE game_date < target_date
Step 2:  Override DvP columns with opponent's freshest values
Step 3:  MinutesModel.predict() → projected_minutes
Step 4:  StatRateModel.predict() → projected_stat_per_minute
Step 5:  base_projection = projected_minutes × projected_stat_per_minute
Step 6:  Run 10,000-iteration Monte Carlo simulation
Step 7:  Return aggregated distribution statistics
```

All three stat categories (assists, points, rebounds) follow this exact pipeline with their respective rate model and DvP feature.

### 7.2 Monte Carlo Simulation — Poisson-Normal Compound Model

The simulation uses a two-stage compound distribution:

**Stage 1 — Gaussian draw (model uncertainty):**
Sample 10,000 continuous rate estimates from a Normal distribution centered on the base projection, with standard deviation from the player's 15-game rolling variance.

**Stage 2 — Poisson draw (count discretization):**
Each Gaussian sample becomes the lambda of a Poisson draw, producing non-negative integer counts.

This compound model correctly represents: (a) the continuous uncertainty in the rate estimate, and (b) the discrete, non-negative nature of basketball counting stats.

### 7.3 Probability Calculation

The probability over a line is the fraction of simulations exceeding the line:
- For `line = 6.5`: P(X ≥ 7) — standard "over" interpretation
- For `line = 6`: P(X > 6) = P(X ≥ 7) — strictly over

---

## 8. Edge & EV Calculator

**File:** `manual_edge.py`

### 8.1 Implied Probability

Converts American odds to the book's break-even probability (including vig):
- **Negative odds** (e.g., -115): `|odds| / (|odds| + 100)` → 53.49%
- **Positive odds** (e.g., +135): `100 / (odds + 100)` → 42.55%

The vig is deliberately **not** removed — the edge formula `model_prob - implied_prob` already accounts for it.

### 8.2 Expected Value

`EV = model_prob × profit_if_win - (1 - model_prob) × wager`

A positive EV means the bet is theoretically profitable over a large sample.

### 8.3 CLI Reference

```
usage: manual_edge.py [-h] --player NAME --opponent TEAM [--date YYYY-MM-DD]
                      --stat {assists,points,rebounds} --line FLOAT --odds INT
                      [--wager FLOAT]

arguments:
  --player       Player name (partial match, e.g. 'Jokic' or 'Derrick White')
  --opponent     Opposing team abbreviation (e.g. 'BOS' or 'NYK')
  --date         Game date as YYYY-MM-DD (default: today)
  --stat         Prop stat category: assists | points | rebounds
  --line         Sportsbook prop line (e.g. 6.5 or 8)
  --odds         American odds as signed integer (e.g. -110 or +135)
  --wager        Hypothetical wager in dollars (default: 100.0)
```

---

## 9. Known Limitations & Future Work

### Current Limitations

| Area | Limitation |
|---|---|
| **Lineup context** | The model doesn't know if a player's teammates are injured (e.g., Jayson Tatum out → more assists for Derrick White). |
| **Home/Away** | Rest days are a proxy, but true home/away splits are not explicitly modeled. |
| **Model staleness** | Models should be retrained at least weekly during the season to capture role changes, trades, and injury returns. |

### Roadmap

- [ ] Add injury/lineup context features (days since last DNP, teammate availability)
- [ ] Add home/away indicator feature
- [ ] Add a REST API wrapper around `ProjectionOracle` (FastAPI) for web/mobile integration
- [ ] Add a daily cron job for `main.py` + `feature_engineer.py` refresh
- [ ] Backtest historical edge predictions against closing line value (CLV)
