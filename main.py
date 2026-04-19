import math
import pandas as pd
from db import init_db, engine, FactPlayerLogs, DimPlayerPositions
from nba_client import NBAClient
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import sessionmaker

def clean_nan(value):
    """Convert float NaN to None for database insertion."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value

def upsert_dataframe(df: pd.DataFrame):
    """
    Inserts data into PostgreSQL using an upsert strategy (ON CONFLICT DO NOTHING)
    based on the composite unique constraint (game_id, player_id).
    """
    if df.empty:
        print("No data to insert.")
        return

    Session = sessionmaker(bind=engine)
    session = Session()

    # Convert DataFrame to records, cleaning NaNs to None
    raw_records = df.to_dict(orient='records')
    records = [{k: clean_nan(v) for k, v in row.items()} for row in raw_records]

    # Construct the base insert statement
    stmt = insert(FactPlayerLogs).values(records)

    # Configure the 'ON CONFLICT DO NOTHING' behavior
    on_conflict_stmt = stmt.on_conflict_do_nothing(
        index_elements=['game_id', 'player_id']
    )

    try:
        session.execute(on_conflict_stmt)
        session.commit()
        print(f"Successfully processed {len(records)} records (inserted or ignored duplicates).")
    except Exception as e:
        session.rollback()
        print(f"Database insertion failed: {e}")
        raise
    finally:
        session.close()


def upsert_positions(df: pd.DataFrame):
    """
    Upserts player positions into dim_player_positions.
    ON CONFLICT (player_id) DO UPDATE so positions stay current across seasons.
    """
    if df.empty:
        print("No position data to insert.")
        return

    Session = sessionmaker(bind=engine)
    session = Session()

    records = df[["player_id", "player_name", "position", "position_raw"]].to_dict(orient="records")

    stmt = insert(DimPlayerPositions).values(records)
    on_conflict_stmt = stmt.on_conflict_do_update(
        index_elements=["player_id"],
        set_={
            "player_name": stmt.excluded.player_name,
            "position": stmt.excluded.position,
            "position_raw": stmt.excluded.position_raw,
        },
    )

    try:
        session.execute(on_conflict_stmt)
        session.commit()
        print(f"Successfully upserted {len(records)} player positions.")
    except Exception as e:
        session.rollback()
        print(f"Position insertion failed: {e}")
        raise
    finally:
        session.close()


def main():
    print("Initializing Database...")
    init_db()

    print("Initializing NBA API Client...")
    # Fetching '2021-22', '2022-23', '2023-24' by default
    client = NBAClient()
    
    print("Fetching last 3 seasons of data...")
    df = client.get_last_n_seasons_data()

    print("Upserting data into the database...")
    upsert_dataframe(df)

    print("\nFetching player positions...")
    positions_df = client.fetch_player_positions()

    print("Upserting positions into the database...")
    upsert_positions(positions_df)
    
    print("\nIngestion pipeline finished successfully!")

if __name__ == "__main__":
    main()
