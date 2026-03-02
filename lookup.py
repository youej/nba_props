"""
lookup.py
---------
Quick reference helper for finding player_id and team_id values
needed for manual_edge.py.

Usage:
    # Find a player
    python lookup.py --player "Clint Capela"

    # Find a team
    python lookup.py --team "Wizards"
    python lookup.py --team "WAS"

    # Search both
    python lookup.py --player "LeBron" --team "Lakers"
"""

import argparse
import psycopg2
from db import DATABASE_URL
from urllib.parse import urlparse

def get_connection():
    p = urlparse(DATABASE_URL)
    return psycopg2.connect(
        host=p.hostname, port=p.port or 5432,
        user=p.username, password=p.password,
        dbname=p.path.lstrip("/"),
    )

def search_player(name: str):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT DISTINCT player_id, player_name, COUNT(*) AS games
            FROM fact_player_logs
            WHERE player_name ILIKE %s
            GROUP BY player_id, player_name
            ORDER BY games DESC
            LIMIT 10
        """, (f"%{name}%",))
        rows = cur.fetchall()

    if not rows:
        print(f'  No players found matching "{name}"')
        return

    print(f'\n  Players matching "{name}":')
    print(f'  {"player_id":<12} {"games":>6}  player_name')
    print("  " + "-" * 45)
    for pid, pname, games in rows:
        print(f"  {pid:<12} {games:>6}  {pname}")

def search_team(query: str):
    """
    Search by team abbreviation (e.g. 'WAS') or partial city/name
    by scanning distinct matchup strings.
    """
    with get_connection() as conn:
        cur = conn.cursor()
        # Try abbreviation match first (e.g. 'WAS', 'HOU')
        cur.execute("""
            SELECT DISTINCT team_id, matchup
            FROM fact_player_logs
            WHERE matchup ILIKE %s
            LIMIT 30
        """, (f"%{query}%",))
        rows = cur.fetchall()

    if not rows:
        print(f'  No teams found matching "{query}"')
        return

    # Build team_id → abbreviations seen
    team_abbrs: dict[int, set] = {}
    for team_id, matchup in rows:
        team_abbrs.setdefault(team_id, set())
        # Extract own abbreviation (left side of matchup)
        own = matchup.split()[0]
        if own.isupper():
            team_abbrs[team_id].add(own)

    print(f'\n  Teams matching "{query}":')
    print(f'  {"team_id":<14} abbreviations')
    print("  " + "-" * 35)
    for team_id, abbrs in sorted(team_abbrs.items()):
        print(f"  {team_id:<14} {', '.join(sorted(abbrs))}")

def main():
    parser = argparse.ArgumentParser(
        description="Look up player_id and team_id for manual_edge.py"
    )
    parser.add_argument("--player", "-p", type=str, help="Player name to search (partial OK)")
    parser.add_argument("--team",   "-t", type=str, help="Team abbreviation or name (partial OK)")
    args = parser.parse_args()

    if not args.player and not args.team:
        parser.error("Provide at least one of --player or --team")

    if args.player:
        search_player(args.player)
    if args.team:
        search_team(args.team)
    print()

if __name__ == "__main__":
    main()
