import math
import pandas as pd
from db import init_db, engine, FactPlayerLogs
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
    
    print("Ingestion pipeline finished successfully!")

if __name__ == "__main__":
    main()
