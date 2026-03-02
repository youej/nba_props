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
(raw)         (PostgreSQL)       (PostgreSQL)        (.pkl/.txt)         (10k sims)     (CLI)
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
├── model_trainer.py       # LightGBM training pipeline
├── projection_oracle.py   # Inference + Monte Carlo engine
├── manual_edge.py         # CLI edge & EV calculator
└── models/
    ├── minutes_model.pkl  # Quantile regression model (joblib)
    ├── minutes_model.txt  # Quantile regression model (LightGBM native)
    ├── rate_model.pkl     # Poisson regression model (joblib)
    └── rate_model.txt     # Poisson regression model (LightGBM native)
```

### Database Tables

| Table | Rows (approx.) | Description |
|---|---|---|
| `fact_player_logs` | ~142,000 | Raw per-game player stats from nba_api |
| `feature_store` | ~127,000 | Engineered features — one row per player-game |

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
# 1. Ingest raw game logs (run daily to stay current)
python main.py

# 2. Rebuild the feature store (run after ingestion)
python feature_engineer.py

# 3. Retrain models (optional — run weekly or when features change)
python model_trainer.py

# 4. Query the oracle on a specific prop
python manual_edge.py \
    --player_id 1628401 \
    --opponent_id 1610612749 \
    --date 2026-03-02 \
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

---

## 4. Data Ingestion

**File:** `nba_client.py`, `main.py`

### Source

Data is fetched from the official NBA Stats API using the `nba_api` Python package, specifically the `PlayerGameLogs` endpoint:

```python
from nba_api.stats.endpoints import playergamelogs
logs = playergamelogs.PlayerGameLogs(season_nullable='2025-26')
```

This returns one row per player per game containing all standard box-score statistics.

### Seasons

The system currently ingests the last 3 seasons:

```python
seasons = ['2023-24', '2024-25', '2025-26']
```

Modify `NBAClient.__init__` to change the window.

### Rate Limiting & Retry Logic

The NBA Stats API enforces aggressive rate limiting. The client implements:

1. **2-second sleep** between each season request (`time.sleep(2)`)
2. **Exponential backoff retry** via `tenacity`:
   - Up to 3 attempts
   - Wait multiplier = 2, min = 2s, max = 10s
   - Catches all exceptions including `ReadTimeout`

```python
@retry(wait=wait_exponential(multiplier=2, min=2, max=10), stop=stop_after_attempt(3))
def fetch_season_logs(self, season: str) -> pd.DataFrame:
    ...
```

### Minutes Parsing

The API returns `MIN` as a string in `"MM:SS"` format (e.g., `"35:12"`). This is parsed to a decimal float:

```
35:12  →  35 + 12/60  =  35.2 minutes
```

### Upsert Strategy

All records are inserted using PostgreSQL's `ON CONFLICT DO NOTHING` on the composite unique constraint `(game_id, player_id)`. This makes the ingestion script fully idempotent — running it multiple times on the same day will never produce duplicate rows.

---

## 5. Feature Engineering

**File:** `feature_engineer.py`

### Anti-Lookahead Guarantee

**Every single feature is computed with `.shift(1)` applied after the rolling calculation.** This is non-negotiable for time-series integrity:

- A feature value for Game $N$ is always derived exclusively from Games $1$ through $N-1$
- This prevents any form of data leakage during model training and reflects real-world inference conditions (you never know the result of the current game when placing a bet)

Three internal helper functions enforce this:

```python
def _ewma_shifted(series, span):
    return series.ewm(span=span, min_periods=1).mean().shift(1)

def _rolling_var_shifted(series, window):
    return series.rolling(window=window, min_periods=window).var().shift(1)

def _rolling_mean_shifted(series, window):
    return series.rolling(window=window, min_periods=window).mean().shift(1)
```

All rolling operations are applied via `groupby("player_id").transform(...)` so windows never bleed across player boundaries.

---

### 5.1 Usage Rate (Derived Column)

Before any rolling features are computed, a `usage_rate` proxy is derived inline:

$$\text{usage\_rate} = \frac{\text{FGA} + 0.44 \cdot \text{FTA} + \text{TOV}}{\max(\text{MIN}, 1)}$$

This is an approximation of the standard NBA usage rate formula, normalized to per-minute so it remains meaningful even for players with limited minutes. The $0.44$ coefficient on free throw attempts is the standard Dean Oliver possession-estimate factor.

---

### 5.2 Rolling Production Metrics — EWMA

**Exponentially Weighted Moving Averages (EWMA)** are computed at two timescales for five statistics:

| Feature | Stat | Span |
|---|---|---|
| `min_ewma_short` | Minutes | 10 games |
| `min_ewma_long` | Minutes | 20 games |
| `pts_ewma_short` | Points | 10 games |
| `pts_ewma_long` | Points | 20 games |
| `ast_ewma_short` | Assists | 10 games |
| `ast_ewma_long` | Assists | 20 games |
| `reb_ewma_short` | Rebounds | 10 games |
| `reb_ewma_long` | Rebounds | 20 games |
| `usage_rate_ewma_short` | Usage Rate | 10 games |
| `usage_rate_ewma_long` | Usage Rate | 20 games |

**Why EWMA instead of simple moving averages?**

EWMA assigns exponentially decreasing weights to older observations:

$$\hat{x}_t = \alpha x_{t-1} + (1-\alpha)\hat{x}_{t-2}, \quad \alpha = \frac{2}{\text{span}+1}$$

This means a player's performance 3 games ago matters more than their performance 15 games ago — which is the correct economic assumption for prop betting. A player coming off a hot streak carries more predictive signal than their seasonal baseline.

The dual-horizon (10-game/20-game) design intentionally captures two different momentum signals:
- **Short EWMA** = recent form (last ~2 weeks of play)
- **Long EWMA** = season-level tendency (role, scheme fit, health)

The *divergence* between short and long EWMA is itself an implicit signal: if `ast_ewma_short >> ast_ewma_long`, the player is on a playmaking hot streak relative to their baseline.

---

### 5.3 Rolling Variance

**15-game rolling variance** is computed for points, assists, and rebounds:

| Feature | Formula |
|---|---|
| `pts_var_15g` | $\text{Var}(pts_{t-15:t-1})$ |
| `ast_var_15g` | $\text{Var}(ast_{t-15:t-1})$ |
| `reb_var_15g` | $\text{Var}(reb_{t-15:t-1})$ |

**Purpose:** These variance features serve a dual role:

1. **As model inputs** — high variance players (inconsistent) should get different projections than low-variance players (reliable floor-ceiling range)
2. **As Monte Carlo spread inputs** — `ast_var_15g` is passed directly as the Gaussian noise parameter $\sigma^2$ in the simulation (see Section 7)

`min_periods=15` is enforced: the feature is `NaN` until the player has at least 15 games of history. These NaN rows are dropped before the feature store is written.

---

### 5.4 Rest Days

```python
df["rest_days"] = df.groupby("player_id")["game_date"].transform(
    lambda s: s.diff().dt.days.clip(upper=7)
)
```

`diff()` on a sorted date series inherently compares each game to the previous one — no explicit `.shift(1)` needed because `diff()` already references the prior row.

**Capping at 7 days:** The marginal effect of 8 vs. 12 days of rest on performance is negligible and including extreme outliers (injuries returning from a month off) would skew the distribution. Values above 7 are treated identically as "well rested."

---

### 5.5 Team Pace

Team pace is a strong contextual feature — a fast-paced game produces more possessions and therefore higher counting stats for all players.

**Proxy formula:**

$$\text{pace\_proxy}_{t} = \sum_{\text{players on team}} (\text{FGA}_t + \text{TOV}_t)$$

This approximates the classic Pace formula (possessions per 48 minutes) at the team-game level using available box-score data.

**Implementation:** Computing pace at the player row level would be incorrect, since summing FGA+TOV across players on the same team would double-count possessions per player. Instead:

1. **Aggregate** FGA and TOV to `(team_id, game_date)` level (one row per team-game)
2. **Compute the 10-game rolling mean with shift(1)** at the team level
3. **Merge back** to player rows via `(team_id, game_date)` — a many-to-one join

This gives every player on the same team the same `team_pace_10g` value for a given game, which is the correct interpretation.

---

### 5.6 Defense vs. Position (DvP)

**The most complex feature in the feature store.**

DvP measures how many points/assists/rebounds a specific *opponent* has historically allowed to a player's *position* group, capturing whether tonight's matchup is favorable or unfavorable.

**Algorithm:**

**Step 1 — Parse opponent abbreviation**

The `matchup` column comes in one of two formats:
- `"BOS vs. MIL"` (home game) 
- `"BOS @ MIL"` (away game)

A regex extracts the opponent abbreviation: `(?:vs\.|@)\s+([A-Z]{2,3})`.

**Step 2 — Build abbreviation → team_id mapping**

Derived from the data itself by pairing each player's own team abbreviation (left of `vs.` or `@`) with their `team_id`. No external lookup table required.

**Step 3 — Build the "allowed stats" view**

Each player's `(game_date, opp_team_id, position, pts, ast, reb)` tuple represents stats *allowed* by the opponent to that position. This is aggregated (mean) to the `(opp_team_id, position, game_date)` level to get a single allowed-per-game value.

**Step 4 — Rolling mean with shift(1)**

The 15-game trailing mean is computed per `(opp_team_id, position)` group with shift(1) applied — the opponent's defensive form through yesterday, not including tonight.

**Output features:**

| Feature | Meaning |
|---|---|
| `dvp_pts_allowed_15g` | Trailing 15-game avg points allowed by opponent to this position |
| `dvp_ast_allowed_15g` | Trailing 15-game avg assists allowed by opponent to this position |
| `dvp_reb_allowed_15g` | Trailing 15-game avg rebounds allowed by opponent to this position |

> **Note:** A `player_positions(player_id INT, position VARCHAR)` table is required for position-accurate DvP. Without it, all players share the `'UNKNOWN'` group and DvP becomes a generic opponent-level defensive rating, which is still meaningful but loses positional precision.

**Live DvP override in the Oracle:** When `get_prob_over_line()` is called, the Oracle runs a second SQL query to find the most recent `dvp_ast_allowed_15g` value for the specific opponent *as of today*. This ensures the DvP signal reflects the opponent's current defensive form even if the player's last game was two weeks ago.

---

## 6. Model Training

**File:** `model_trainer.py`

### 6.1 Chronological Train/Val/Test Split

**No shuffling. No random state. Date-based partitioning only.**

Using `sklearn.train_test_split` with shuffling on time-series data is a fundamental methodological error — it allows future information to contaminate the training set. The split is enforced strictly:

```python
train_mask = df["game_date"] <= TRAIN_END_DATE
val_mask   = (df["game_date"] > TRAIN_END_DATE) & (df["game_date"] <= VALIDATE_END_DATE)
test_mask  = df["game_date"] > VALIDATE_END_DATE
```

**Current splits (2025-26 data):**

| Partition | Date Range | Rows |
|---|---|---|
| Train | Nov 2021 – Apr 2024 | 74,162 |
| Validation | Apr 2024 – Dec 2024 | 15,398 |
| Test (holdout) | Jan 2025 – Mar 2026 | 37,750 |

Early stopping is evaluated on the validation set. The test set is a fully held-out final evaluation — it is never used during any training iteration.

---

### 6.2 Model A — Minutes Model (Quantile Regression)

**Objective:** Predict the median minutes played by a player in a given game.

**Algorithm:** `LGBMRegressor` with `objective='quantile'`, `alpha=0.5`

**Why quantile regression at the median (α=0.5)?**

Minutes distributions are heavily right-skewed due to overtime games. A standard MSE-minimizing regression would overfit toward these outlier games, projecting players as playing more minutes than they typically do.

Quantile regression at $\alpha = 0.5$ minimizes the mean absolute deviation, which is equivalent to predicting the **median** — the value that half the simulated games fall above and half below. For a betting application, the median is more representative of the "expected" game than the mean.

The quantile loss function is:

$$\mathcal{L}_\alpha(y, \hat{y}) = \begin{cases} \alpha \cdot (y - \hat{y}) & \text{if } y \geq \hat{y} \\ (1-\alpha) \cdot (\hat{y} - y) & \text{if } y < \hat{y} \end{cases}$$

At $\alpha = 0.5$ this simplifies to $\frac{1}{2}|y - \hat{y}|$, i.e., the MAE loss.

**Features:**

| Feature | Rationale |
|---|---|
| `min_ewma_short` | Player's recent minutes trend |
| `min_ewma_long` | Player's seasonal minutes baseline |
| `rest_days` | Fatigue/freshness proxy |
| `usage_rate_ewma_short` | High usage → coach trusts player → more minutes |
| `usage_rate_ewma_long` | Long-term role indicator |
| `team_pace_10g` | Pace affects game length and rotation depth |

**Hyperparameters:**

```python
objective     = 'quantile'
alpha         = 0.5
n_estimators  = 600
learning_rate = 0.03
num_leaves    = 63
subsample     = 0.8
colsample_bytree = 0.8
reg_alpha     = 0.1
reg_lambda    = 0.1
early_stopping_rounds = 50
```

**Performance (test set, Jan 2025 – Mar 2026):**
- MAE: **4.997 minutes**
- RMSE: **6.580 minutes**

---

### 6.3 Model B — Rate Model (Poisson Regression)

**Objective:** Predict the player's `assists_per_minute` rate for a given game.

**Target derivation:**

$$\text{assists\_per\_minute} = \frac{\text{ast}}{\max(\text{min}, 1)}$$

Clipped to a floor of $1\text{e-6}$ to prevent log-link collapse on zero-assist games.

**Algorithm:** `LGBMRegressor` with `objective='poisson'`

**Why Poisson regression for a rate target?**

Assists are a **count statistic** — they are non-negative integers. Standard Gaussian regression can predict negative counts, which is nonsensical. The Poisson objective uses a log-link function:

$$\hat{y} = e^{f(x)}, \quad f(x) = \text{LightGBM tree output}$$

This guarantees non-negative predictions. The Poisson deviance loss is:

$$\mathcal{L}(y, \hat{y}) = 2 \sum_i \left(\hat{y}_i - y_i + y_i \log\frac{y_i}{\hat{y}_i}\right)$$

This penalizes both over and underprediction, with heavier penalty on large underestimates (since log($y/\hat{y}$) grows steeply as $\hat{y} \to 0$).

**Features:**

| Feature | Rationale |
|---|---|
| `ast_ewma_short` | Recent playmaking trend |
| `ast_ewma_long` | Long-term playmaking baseline |
| `usage_rate_ewma_short` | High usage players handle the ball more → more assist opportunities |
| `usage_rate_ewma_long` | Stable role indicator for passing volume |
| `rest_days` | Rested players show higher decision-making quality |
| `dvp_ast_allowed_15g` | Opponent's defensive resistance to assists for this position |

**Hyperparameters:** Same as Model A except `objective='poisson'` and `metric='poisson'`.

**Performance (test set, Jan 2025 – Mar 2026):**
- MAE: **0.063 ast/min**
- RMSE: **0.088 ast/min**

---

### 6.4 Model Artifacts

Each model is saved in two formats:

| File | Use Case |
|---|---|
| `*.pkl` | Load in Python via `joblib.load()` — used by the Oracle |
| `*.txt` | LightGBM native format — portable, loadable by any LightGBM binding (Go, C++, etc.) for a production Oracle service |

---

## 7. Projection Oracle & Monte Carlo Simulation

**File:** `projection_oracle.py`

### 7.1 Inference Pipeline

For a given `(player_id, date, opponent_id)`:

```
Step 1:  Fetch most recent feature_store row WHERE game_date < target_date
Step 2:  Override dvp_ast_allowed_15g with opponent's freshest DvP value
Step 3:  Run MinutesModel.predict(MINUTES_FEATURES) → projected_minutes
Step 4:  Run RateModel.predict(RATE_FEATURES)       → projected_ast_per_minute
Step 5:  base_projection = projected_minutes × projected_ast_per_minute
Step 6:  Run Monte Carlo simulation
Step 7:  Return aggregated distribution statistics
```

### 7.2 The Monte Carlo Simulation — Poisson-Normal Compound Model

The simulation runs 10,000 iterations using a two-stage compound distribution:

**Stage 1 — Gaussian draw (model uncertainty)**

For each of the 10,000 iterations, a continuous assist rate is sampled:

$$\lambda_i \sim \mathcal{N}(\mu, \sigma), \quad i = 1, \ldots, 10000$$

where:
- $\mu = \text{base\_projection}$ (the model's point estimate)
- $\sigma = \sqrt{\text{ast\_var\_15g}}$ (the player's 15-game rolling standard deviation)

This stage models **epistemic uncertainty** — the model doesn't know the exact game outcome, only a distribution of plausible rates based on recent history.

**Stage 2 — Poisson draw (count discretization)**

Each rate sample $\lambda_i$ is used as the parameter of a Poisson distribution:

$$X_i \sim \text{Poisson}(\lambda_i), \quad \lambda_i = \max(\lambda_i, 1\text{e-6})$$

This stage models **aleatoric uncertainty** — even if you knew the exact expected rate, there is inherent randomness in how many assists actually occur in a basketball game.

**Why not just use a single Normal distribution?**

A single $\mathcal{N}(\mu, \sigma^2)$ draw has two problems for assists:
1. It can produce **negative values** (a player cannot have −2 assists)
2. It produces **continuous values** (assists are always integers)

The Poisson-Normal compound model solves both: the Poisson distribution is non-negative and discrete by definition, and the Gaussian wrapper propagates the historical variance faithfully.

This compound model is sometimes called a **Normal-Poisson mixture** and is well-studied in sports analytics for count statistics.

### 7.3 Probability Calculation

After generating 10,000 simulated games $\{X_1, \ldots, X_{10000}\}$:

$$P(\text{over line}) = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}[X_i > \text{line}]$$

For fractional lines (e.g., 6.5):
- $\mathbf{1}[X_i > 6.5]$ for integers means $\mathbf{1}[X_i \geq 7]$ ✓

For integer lines (e.g., 6):
- $\mathbf{1}[X_i > 6]$ means $\mathbf{1}[X_i \geq 7]$ — the standard betting interpretation of "strictly over" ✓

### 7.4 Batch Projections

```python
oracle.batch_projections([
    {"player_id": 1628401, "date": "2026-03-02", "opponent_id": 1610612749},
    {"player_id": 203999,  "date": "2026-03-02", "opponent_id": 1610612738},
])
```

Per-player errors are caught and returned inline as `{"error": "..."}` so a single bad player ID doesn't abort a full slate projection run.

---

## 8. Edge & EV Calculator

**File:** `manual_edge.py`

### 8.1 Implied Probability

Converts American odds to the book's break-even probability (including vig):

**Negative odds (favourite):**

$$P_{\text{implied}} = \frac{|\text{odds}|}{|\text{odds}| + 100}$$

*Example:* -115 → $\frac{115}{215} = 53.49\%$

**Positive odds (underdog):**

$$P_{\text{implied}} = \frac{100}{\text{odds} + 100}$$

*Example:* +135 → $\frac{100}{235} = 42.55\%$

> **Note:** The vig is deliberately *not* removed. The edge formula `model_prob - implied_prob` correctly accounts for the juice: if the fair line is -110 both ways (vig = 4.5%), you need at least a 4.5-point model advantage just to break even.

### 8.2 Expected Value

$$\text{EV} = P_{\text{model}} \cdot \text{profit\_if\_win} - (1 - P_{\text{model}}) \cdot \text{wager}$$

where **profit if win** is derived from the American odds:

| Odds type | Profit formula |
|---|---|
| Positive (+135) | $\text{wager} \times \frac{\text{odds}}{100}$ |
| Negative (-115) | $\text{wager} \times \frac{100}{|\text{odds}|}$ |

A positive EV means the bet is theoretically profitable over a large sample. A −$7.68 EV on a $100 wager means you lose $7.68 on average each time you place this bet.

### 8.3 CLI Reference

```
usage: manual_edge.py [-h] --player_id INT --opponent_id INT [--date YYYY-MM-DD]
                      --stat {assists,points,rebounds} --line FLOAT --odds INT
                      [--wager FLOAT]

arguments:
  --player_id      NBA player_id integer (from fact_player_logs)
  --opponent_id    team_id of opposing team
  --date           Game date as YYYY-MM-DD (default: today)
  --stat           Prop stat category: assists | points | rebounds
  --line           Sportsbook prop line (e.g. 6.5 or 8)
  --odds           American odds as signed integer (e.g. -110 or +135)
  --wager          Hypothetical wager in dollars (default: 100.0)
```

---

## 9. Known Limitations & Future Work

### Current Limitations

| Area | Limitation |
|---|---|
| **Player positions** | DvP groups all players under `'UNKNOWN'` without a `player_positions` table. Add a lookup table for position-accurate DvP. |
| **Stats coverage** | Only `assists` uses the full two-model pipeline. `points` and `rebounds` fall back to the short EWMA as the base projection (no dedicated Poisson rate model). |
| **Lineup context** | The model doesn't know if a player's teammates are injured (e.g., Jayson Tatum out → more assists for Derrick White). |
| **Home/Away** | Rest days are a proxy, but true home/away splits are not explicitly modeled. |
| **Model staleness** | Models should be retrained at least weekly during the season to capture role changes, trades, and injury returns. |

### Roadmap

- [ ] Add dedicated points and rebounds rate models (Poisson regression)
- [ ] Add `player_positions` table from NBA API `commonallplayers` endpoint
- [ ] Add injury/lineup context features (days since last DNP, teammate availability)
- [ ] Add home/away indicator feature
- [ ] Add a REST API wrapper around `ProjectionOracle` (FastAPI) for web/mobile integration
- [ ] Add a daily cron job for `main.py` + `feature_engineer.py` refresh
- [ ] Backtest historical edge predictions against closing line value (CLV)
