"""
manual_edge.py
--------------
CLI tool for manual edge and Expected Value (EV) analysis against sportsbook
lines using the NBA Prop Projection Oracle.

Usage:
    python manual_edge.py \\
        --player_id 203999 \\
        --opponent_id 1610612738 \\
        --date 2024-11-15 \\
        --stat assists \\
        --line 6.5 \\
        --odds -110

Interpret the output:
    Edge > 0  →  model believes you have an advantage (printed in green)
    Edge < 0  →  model believes the book has the edge  (printed in red)
"""

from __future__ import annotations

import argparse
import sys
from datetime import date as dt_date

from sqlalchemy import create_engine, text

from db import DATABASE_URL
from projection_oracle import ProjectionOracle


# ---------------------------------------------------------------------------
# ANSI colour helpers
# ---------------------------------------------------------------------------

_GREEN  = "\033[92m"
_RED    = "\033[91m"
_YELLOW = "\033[93m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_RESET  = "\033[0m"

def _colour(text: str, code: str) -> str:
    return f"{code}{text}{_RESET}"

def _green(t: str)  -> str: return _colour(t, _GREEN)
def _red(t: str)    -> str: return _colour(t, _RED)
def _yellow(t: str) -> str: return _colour(t, _YELLOW)
def _bold(t: str)   -> str: return _colour(t, _BOLD)
def _dim(t: str)    -> str: return _colour(t, _DIM)


# ---------------------------------------------------------------------------
# Pure math functions
# ---------------------------------------------------------------------------

def calculate_implied_probability(american_odds: int) -> float:
    """
    Converts American odds to the bookmaker's raw implied probability
    (vig/juice NOT removed — this is the break-even % the book requires).

    Positive odds  (e.g. +150): underdog
        implied_prob = 100 / (odds + 100)

    Negative odds  (e.g. -110): favourite
        implied_prob = |odds| / (|odds| + 100)

    Both formulas yield a value in (0, 1).
    """
    if american_odds == 0:
        raise ValueError("Odds cannot be zero.")

    if american_odds > 0:
        return 100.0 / (american_odds + 100.0)
    else:
        abs_odds = abs(american_odds)
        return abs_odds / (abs_odds + 100.0)


def calculate_ev(model_prob: float, american_odds: int, wager: float = 100.0) -> float:
    """
    Calculates the Expected Value in dollars for a given wager.

    Formula:
        EV = (model_prob × profit_if_win) − ((1 − model_prob) × wager)

    Where profit_if_win is derived from the American odds:
        Positive: profit = wager × (odds / 100)
        Negative: profit = wager × (100 / |odds|)

    A positive EV means the bet is theoretically profitable in the long run.
    """
    if american_odds > 0:
        profit_if_win = wager * (american_odds / 100.0)
    else:
        profit_if_win = wager * (100.0 / abs(american_odds))

    ev = (model_prob * profit_if_win) - ((1.0 - model_prob) * wager)
    return ev


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manual_edge",
        description="NBA Prop Edge & EV Calculator — powered by the Projection Oracle.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python manual_edge.py --player_id 203999 --opponent_id 1610612738 \\\n"
            "      --date 2024-11-15 --stat assists --line 6.5 --odds -110\n\n"
            "  python manual_edge.py --player_id 203999 --opponent_id 1610612738 \\\n"
            "      --date 2024-11-15 --stat assists --line 8 --odds +135"
        ),
    )

    parser.add_argument(
        "--player",
        type=str,
        required=True,
        help="Player name (e.g. 'Derrick White' or 'Jokic'). Case-insensitive partial match.",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        required=True,
        help="Opposing team abbreviation (e.g. 'BOS' or 'NYK').",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=str(dt_date.today()),
        help="Target game date as YYYY-MM-DD (defaults to today).",
    )
    parser.add_argument(
        "--stat",
        type=str,
        default="assists",
        choices=["assists", "points", "rebounds"],
        help="The prop stat category to evaluate (default: assists).",
    )
    parser.add_argument(
        "--line",
        type=float,
        required=True,
        help="The sportsbook's prop line (e.g. 6.5 or 8).",
    )
    parser.add_argument(
        "--odds",
        type=int,
        required=True,
        help="American odds as a signed integer (e.g. -110 or +135).",
    )
    parser.add_argument(
        "--wager",
        type=float,
        default=100.0,
        help="Hypothetical wager size in dollars (default: $100).",
    )
    parser.add_argument(
        "--ruled_out",
        type=str,
        nargs="*",
        default=[],
        help=(
            "Player names who are ruled out for this game. "
            "E.g. --ruled_out 'Jayson Tatum' 'Kristaps Porzingis'"
        ),
    )

    return parser


# ---------------------------------------------------------------------------
# Output rendering
# ---------------------------------------------------------------------------

def _separator(width: int = 58) -> str:
    return _dim("─" * width)


def render_output(
    player_name: str,
    opponent_name: str,
    date: str,
    stat: str,
    line: float,
    american_odds: int,
    wager: float,
    oracle_result: dict,
    implied_prob: float,
    model_prob: float,
    edge_pct: float,
    ev: float,
) -> None:
    """Renders a clean, colour-coded terminal report."""

    col_value = _green if edge_pct > 0 else _red
    edge_label = "✅  POSITIVE EDGE" if edge_pct > 0 else "❌  NEGATIVE EDGE"

    odds_sign = "+" if american_odds > 0 else ""
    line_str  = f"{'Over' if line % 1 != 0 else 'Over'} {line}"

    print()
    print(_separator())
    print(_bold(f"  NBA PROP EDGE CALCULATOR"))
    print(_separator())
    print(f"  Player      : {_bold(player_name)}")
    print(f"  Opponent    : {opponent_name}")
    print(f"  Date        : {date}")
    print(f"  Prop        : {_bold(stat.capitalize())} — {_bold(line_str)}")
    print(f"  Book Odds   : {_bold(f'{odds_sign}{american_odds}')}")
    print(_separator())

    # Oracle model details
    print(f"\n  {_bold('MODEL OUTPUT')}")
    print(f"  Base Projection   : {oracle_result['base_projection']:.2f} {stat}")
    print(f"  Mean  (10k sims)  : {oracle_result['mean_projection']:.2f}")
    print(f"  Median (10k sims) : {oracle_result['median_projection']:.2f}")
    print(f"  Sim Std Dev       : ± {oracle_result['simulation_std']:.3f}")

    print(f"\n  {_bold('PROBABILITY BREAKDOWN')}")
    print(f"  Book Implied Prob : {implied_prob * 100:.2f}%")
    print(f"  Model True Prob   : {col_value(f'{model_prob * 100:.2f}%')}")

    print(f"\n  {_bold('EDGE & VALUE')}")
    edge_str = f"{edge_pct * 100:+.2f}%"
    ev_str   = f"${ev:+.2f} per ${wager:.0f} wagered"
    print(f"  Edge              : {col_value(_bold(edge_str))}")
    print(f"  Expected Value    : {col_value(_bold(ev_str))}")

    print()
    print(_separator())
    print(f"  {col_value(_bold(edge_label))}")
    print(_separator())
    print()


# ---------------------------------------------------------------------------
# Name Resolution
# ---------------------------------------------------------------------------

def resolve_names(player_query: str, opp_query: str) -> tuple[int, str, int, str]:
    """
    Look up player_id and team_id based on string inputs.
    Returns (player_id, full_player_name, team_id, full_team_abbr).
    Exits if no match or highly ambiguous match found.
    """
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        # Resolve Player
        p_q = text("""
            SELECT player_id, player_name, COUNT(*) as games
            FROM fact_player_logs
            WHERE player_name ILIKE :name
            GROUP BY player_id, player_name
            ORDER BY games DESC
            LIMIT 5
        """)
        p_res = conn.execute(p_q, {"name": f"%{player_query}%"}).fetchall()
        
        if not p_res:
            print(_red(f"\n  [ERROR] No player found matching '{player_query}'."))
            sys.exit(1)
            
        # If multiple matches, warn but take the most common one (most games played)
        if len(p_res) > 1 and p_res[0][1].lower() != player_query.lower():
            print(_yellow(f"\n  [WARN] Multiple players found for '{player_query}'. Using {p_res[0][1]}."))
            
        player_id, full_player_name, _ = p_res[0]
        
        # Resolve Team
        t_q = text("""
            SELECT DISTINCT team_id, split_part(matchup, ' ', 1) as abbr
            FROM fact_player_logs
            WHERE matchup ILIKE :opp
            LIMIT 10
        """)
        # We search for the pattern exactly matching the abbreviation if possible
        t_res = conn.execute(t_q, {"opp": f"%{opp_query}"}).fetchall()
        
        team_id = None
        full_team_abbr = opp_query.upper()
        for t_id, abbr in t_res:
            if abbr == full_team_abbr:
                team_id = t_id
                break
                
        if not team_id:
            # Fallback fuzzy match
            t_res_fuzzy = conn.execute(text(
                "SELECT team_id FROM fact_player_logs WHERE matchup ILIKE :opp LIMIT 1"
            ), {"opp": f"%{opp_query}%"}).fetchone()
            if not t_res_fuzzy:
                print(_red(f"\n  [ERROR] No team found matching '{opp_query}'."))
                sys.exit(1)
            team_id = t_res_fuzzy[0]

    return player_id, full_player_name, team_id, full_team_abbr


def resolve_ruled_out_ids(names: list[str]) -> list[tuple[int, str, float]]:
    """
    Resolves a list of player names to (player_id, player_name, usage_rate_ewma_long).
    Prints warnings for unresolved names.
    """
    if not names:
        return []

    engine = create_engine(DATABASE_URL)
    results = []

    with engine.connect() as conn:
        for name in names:
            q = text("""
                SELECT player_id, player_name, COUNT(*) as games
                FROM fact_player_logs
                WHERE player_name ILIKE :name
                GROUP BY player_id, player_name
                ORDER BY games DESC
                LIMIT 1
            """)
            row = conn.execute(q, {"name": f"%{name.strip()}%"}).fetchone()
            if not row:
                print(_yellow(f"  [WARN] Ruled-out player '{name}' not found. Skipping."))
                continue

            pid, pname = row[0], row[1]

            # Fetch their latest usage_rate_ewma_long for display
            usage_q = text("""
                SELECT usage_rate_ewma_long
                FROM feature_store
                WHERE player_id = :pid
                ORDER BY game_date DESC
                LIMIT 1
            """)
            u_row = conn.execute(usage_q, {"pid": pid}).fetchone()
            usage_val = float(u_row[0]) if u_row and u_row[0] else 0.0

            results.append((pid, pname, usage_val))

    return results

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    # ---- Validate date format ----
    try:
        dt_date.fromisoformat(args.date)
    except ValueError:
        parser.error(f"Invalid date format '{args.date}'. Use YYYY-MM-DD.")

    # ---- Validate odds ----
    if args.odds == 0:
        parser.error("--odds cannot be zero.")

    print(_dim("\n  Resolving names..."))
    player_id, player_name, opponent_id, opponent_name = resolve_names(args.player, args.opponent)

    print(_dim("  Initializing Projection Oracle…"))

    try:
        oracle = ProjectionOracle()
    except FileNotFoundError as e:
        print(_red(f"\n  [ERROR] {e}\n"))
        sys.exit(1)

    print(_dim("  Querying feature store and running Monte Carlo simulation…\n"))

    # ---- Resolve ruled-out players ----
    ruled_out_info = resolve_ruled_out_ids(args.ruled_out)
    ruled_out_ids = [pid for pid, _, _ in ruled_out_info]

    if ruled_out_info:
        print(_yellow("  ⚠  Ruled Out:"))
        for pid, pname, usage in ruled_out_info:
            print(_yellow(f"     • {pname} (usage: {usage:.3f})"))
        total_missing = sum(u for _, _, u in ruled_out_info)
        print(_yellow(f"     Total Missing Usage: {total_missing:.3f}"))
        print()

    try:
        oracle_result = oracle.get_prob_over_line(
            player_id=player_id,
            date=args.date,
            opponent_id=opponent_id,
            stat=args.stat,
            line=args.line,
            ruled_out_ids=ruled_out_ids if ruled_out_ids else None,
        )
    except ValueError as e:
        print(_red(f"\n  [ERROR] {e}\n"))
        sys.exit(1)

    # ---- Core math ----
    model_prob    = oracle_result["prob_over"]
    implied_prob  = calculate_implied_probability(args.odds)
    edge_pct      = model_prob - implied_prob
    ev            = calculate_ev(model_prob, args.odds, wager=args.wager)

    # ---- Render ----
    render_output(
        player_name=player_name,
        opponent_name=opponent_name,
        date=args.date,
        stat=args.stat,
        line=args.line,
        american_odds=args.odds,
        wager=args.wager,
        oracle_result=oracle_result,
        implied_prob=implied_prob,
        model_prob=model_prob,
        edge_pct=edge_pct,
        ev=ev,
    )


if __name__ == "__main__":
    main()
