---
description: how to refresh NBA data and retrain all models
---
// turbo-all

## Full Pipeline Refresh

Run these steps in order from the project root (`nba_props/`):

### 1. Ingest game logs + player positions
```bash
python main.py
```
This fetches the latest game logs from the NBA API for all configured seasons and upserts them into `fact_player_logs`. It also fetches player positions via `PlayerIndex` and upserts them into `dim_player_positions`.

### 2. Rebuild the feature store
```bash
python feature_engineer.py
```
Recomputes all rolling features (EWMA, variance, rest days, symmetric pace, DvP) and writes to the `feature_store` table.

### 3. Retrain all models
```bash
python model_trainer.py
```
Trains all 4 models (Minutes, Assists Rate, Points Rate, Rebounds Rate) and saves to `models/`.

### 4. (Optional) Smoke test with a prop
```bash
python manual_edge.py --player "Jokic" --opponent BOS --stat assists --line 8.5 --odds -110
```

## Quick One-Liner
```bash
python main.py && python feature_engineer.py && python model_trainer.py
```

## Changing Seasons
Edit `NBAClient.__init__` in `nba_client.py` to change which seasons are fetched:
```python
self.seasons = ['2023-24', '2024-25', '2025-26']
```
