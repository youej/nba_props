import os
from sqlalchemy import create_engine, Column, Integer, String, Date, Float, UniqueConstraint
from sqlalchemy.orm import declarative_base

# Use environment variable for DB URI or default to localhost
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:Panther18!@127.0.0.1:5432/nba_db")

engine = create_engine(DATABASE_URL)
Base = declarative_base()

class FactPlayerLogs(Base):
    __tablename__ = 'fact_player_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    game_id = Column(String, nullable=False)
    player_id = Column(Integer, nullable=False)
    player_name = Column(String)
    team_id = Column(Integer)
    game_date = Column(Date)
    matchup = Column(String)
    wl = Column(String)
    min = Column(Float)
    pts = Column(Integer)
    ast = Column(Integer)
    reb = Column(Integer)
    tov = Column(Integer)
    stl = Column(Integer)
    blk = Column(Integer)
    fgm = Column(Integer)
    fga = Column(Integer)
    fg_pct = Column(Float)
    fg3m = Column(Integer)
    fg3a = Column(Integer)
    fg3_pct = Column(Float)
    ftm = Column(Integer)
    fta = Column(Integer)
    ft_pct = Column(Float)

    __table_args__ = (
        UniqueConstraint('game_id', 'player_id', name='uix_game_id_player_id'),
    )


class DimPlayerPositions(Base):
    """Dimension table mapping each player to a broad position category."""
    __tablename__ = 'dim_player_positions'

    player_id = Column(Integer, primary_key=True)
    player_name = Column(String)
    position = Column(String)          # Broad: 'G', 'F', 'C'
    position_raw = Column(String)      # Raw from API: 'Guard', 'Forward-Guard', etc.


def init_db():
    Base.metadata.create_all(engine)
