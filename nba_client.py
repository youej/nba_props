import time
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential
from nba_api.stats.endpoints import playergamelogs, playerindex

def parse_minutes(min_val):
    """
    Parses 'MM:SS' strings into a decimal float representing total minutes.
    If already numeric or missing, handles gracefully.
    """
    if pd.isna(min_val):
        return None
    if isinstance(min_val, str) and ':' in min_val:
        try:
            m, s = min_val.split(':')
            return round(int(m) + int(s) / 60.0, 2)
        except ValueError:
            return None
    try:
        return float(min_val)
    except (ValueError, TypeError):
        return None

class NBAClient:
    def __init__(self, seasons=None):
        # Default to the last 3 seasons if not provided
        self.seasons = seasons if seasons else ['2023-24', '2024-25', '2025-26']

    @retry(
        wait=wait_exponential(multiplier=2, min=2, max=10),
        stop=stop_after_attempt(3),
        reraise=True
    )
    def fetch_season_logs(self, season: str) -> pd.DataFrame:
        """
        Fetches player game logs for a given season.
        Retries up to 3 times with exponential backoff on failure.
        """
        print(f"Fetching data for season: {season}")
        # Use season_nullable as required by the nba_api endpoint
        logs = playergamelogs.PlayerGameLogs(season_nullable=season)
        df = logs.get_data_frames()[0]
        return df

    def get_last_n_seasons_data(self) -> pd.DataFrame:
        """
        Iterates over the requested seasons, fetches the data, and returns a combined DataFrame.
        Includes a realistic delay between requests to avoid IP bans.
        """
        all_dfs = []
        for season in self.seasons:
            try:
                df = self.fetch_season_logs(season)
                all_dfs.append(df)
                print(f"Successfully fetched {len(df)} records for {season}.")
            except Exception as e:
                print(f"Failed to fetch data for {season} after retries. Error: {e}")
            
            # Realistic delay between requests to avoid rate limits
            if season != self.seasons[-1]:
                time.sleep(2)
            
        if not all_dfs:
            return pd.DataFrame()

        combined_df = pd.concat(all_dfs, ignore_index=True)
        return self._clean_data(combined_df)

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
            
        # Convert all columns to lowercase to match the DB model
        df.columns = [col.lower() for col in df.columns]
        
        # Parse 'min' column to decimal float
        if 'min' in df.columns:
            df['min'] = df['min'].apply(parse_minutes)
            
        # Ensure game_date is an actual date object
        if 'game_date' in df.columns:
            df['game_date'] = pd.to_datetime(df['game_date']).dt.date
            
        # Select and reorder only the needed columns exactly as defined in the target schema
        target_columns = [
            'game_id', 'player_id', 'player_name', 'team_id', 'game_date', 
            'matchup', 'wl', 'min', 'pts', 'ast', 'reb', 'tov', 'stl', 'blk', 
            'fgm', 'fga', 'fg_pct', 'fg3m', 'fg3a', 'fg3_pct', 'ftm', 'fta', 'ft_pct'
        ]
        
        # Only keep the columns that actually exist in the fetched DataFrame
        existing_cols = [c for c in target_columns if c in df.columns]
        return df[existing_cols]

    # ------------------------------------------------------------------
    # Player Positions (bulk via PlayerIndex)
    # ------------------------------------------------------------------

    @staticmethod
    def map_broad_position(raw: str) -> str:
        """
        Maps PlayerIndex position codes to broad G/F/C categories.
        Priority: Center > Forward > Guard (closest-to-basket heuristic).

        Examples:
            'G'   → 'G'
            'F'   → 'F'
            'C'   → 'C'
            'C-F' → 'C'
            'F-C' → 'C'
            'G-F' → 'F'
            'F-G' → 'F'
        """
        raw = (raw or "").strip().upper()
        if "C" in raw:
            return "C"
        if "F" in raw:
            return "F"
        if "G" in raw:
            return "G"
        return "UNKNOWN"

    @retry(
        wait=wait_exponential(multiplier=2, min=2, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _fetch_player_index(self, season: str) -> pd.DataFrame:
        """Fetches PlayerIndex for one season with retry."""
        pi = playerindex.PlayerIndex(season=season)
        return pi.get_data_frames()[0]

    def fetch_player_positions(self) -> pd.DataFrame:
        """
        Fetches player positions for all configured seasons using
        PlayerIndex. Returns deduplicated DataFrame with
        columns: player_id, player_name, position_raw, position.
        """
        all_dfs = []
        for season in self.seasons:
            try:
                df = self._fetch_player_index(season)
                # PlayerIndex uses PERSON_ID, PLAYER_FIRST_NAME + PLAYER_LAST_NAME, POSITION
                df["PLAYER_NAME"] = df["PLAYER_FIRST_NAME"] + " " + df["PLAYER_LAST_NAME"]
                all_dfs.append(
                    df[["PERSON_ID", "PLAYER_NAME", "POSITION"]].copy()
                )
                print(f"  Fetched {len(df)} player positions for {season}.")
            except Exception as e:
                print(f"  Failed to fetch positions for {season}: {e}")

            if season != self.seasons[-1]:
                time.sleep(2)

        if not all_dfs:
            return pd.DataFrame(columns=["player_id", "player_name", "position_raw", "position"])

        combined = pd.concat(all_dfs, ignore_index=True)
        combined = combined.drop_duplicates(subset="PERSON_ID", keep="last")
        combined.columns = ["player_id", "player_name", "position_raw"]
        combined["position"] = combined["position_raw"].apply(self.map_broad_position)

        print(f"  Total unique players with positions: {len(combined):,}")
        return combined
