"""Week 1: turn Lichess PGN files into a features CSV.

Keeps rated blitz games from one time control that have both clocks and
engine scores, then writes one row per player per game.

Example:
    python src/build_dataset.py data/raw/lichess_db_standard_rated_2018-01.pgn.zst
    python src/build_dataset.py data/raw/*.pgn.zst --out data/features.csv --max-games 200000
"""

import argparse
import csv
import os
from collections import Counter

from features import ALL_FEATURES, parse_moves, parse_time_control, player_features
from pgn_reader import read_games

COLUMNS = ["game_id", "player", "color", "rating", "utc_datetime", "n_moves"] + ALL_FEATURES

SKIP_ENDINGS = {"Abandoned", "Rules infraction"}


def check_game(headers, move_text, time_control, min_moves):
    """Return (moves, None) if we keep the game, or (None, reason) if we skip it."""
    # Only "Rated Blitz game": in tournaments players can "berserk",
    # which cuts their clock in half and would throw off the time features.
    if headers.get("Event") != "Rated Blitz game":
        return None, "not a rated blitz game"
    if headers.get("TimeControl") != time_control:
        return None, "other time control"
    if headers.get("Termination") in SKIP_ENDINGS:
        return None, "abandoned / rules infraction"
    if "BOT" in (headers.get("WhiteTitle"), headers.get("BlackTitle")):
        return None, "bot account"
    if not headers.get("WhiteElo", "?").isdigit() or not headers.get("BlackElo", "?").isdigit():
        return None, "missing rating"
    # quick text check first, since most games don't have engine scores
    if "%eval" not in move_text or "%clk" not in move_text:
        return None, "no engine scores or no clocks"

    moves = parse_moves(move_text)
    if len(moves) < 2 * min_moves:
        return None, "too short"
    scored = sum(1 for score, _ in moves if score is not None)
    if scored < 0.9 * len(moves):
        return None, "engine scores incomplete"
    return moves, None


def game_rows(headers, moves, start_seconds, added_seconds):
    """Build the two CSV rows (White's and Black's) for one game."""
    game_id = headers.get("Site", "").rstrip("/").split("/")[-1]
    when = f"{headers.get('UTCDate', '')} {headers.get('UTCTime', '')}".strip()
    lost_on_time = None
    if headers.get("Termination") == "Time forfeit":
        lost_on_time = {"1-0": "black", "0-1": "white"}.get(headers.get("Result"))

    rows = []
    for color in ("white", "black"):
        name = "White" if color == "white" else "Black"
        row = {
            "game_id": game_id,
            "player": headers[name].lower(),
            "color": color,
            "rating": int(headers[name + "Elo"]),
            "utc_datetime": when,
        }
        row.update(player_features(moves, color, start_seconds, added_seconds))
        # a player who ran out of time used the whole clock, even though
        # their last recorded clock reading was still above 0
        if color == lost_on_time:
            row["clock_used"] = 1.0
        rows.append(row)
    return rows


def print_player_counts(games_per_player):
    """The week 1 check: are there enough players with enough games?"""
    print("\nPlayers by number of kept games:")
    for minimum in (5, 10, 15, 25, 50):
        count = sum(1 for n in games_per_player.values() if n >= minimum)
        print(f"  {minimum:>3}+ games: {count:,} players")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pgn_files", nargs="+", help=".pgn, .pgn.zst or .pgn.bz2 files")
    parser.add_argument("--out", default="data/features.csv")
    parser.add_argument("--time-control", default="300+0", help="only keep this time control (default 5+0)")
    parser.add_argument("--min-moves", type=int, default=15, help="skip games where a player made fewer moves than this")
    parser.add_argument("--max-games", type=int, default=None, help="stop after reading this many games (for quick tests)")
    args = parser.parse_args()

    missing = [p for p in args.pgn_files if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"Can't find: {', '.join(missing)}")

    start_seconds, added_seconds = parse_time_control(args.time_control)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    skipped = Counter()
    games_per_player = Counter()
    read = kept = 0

    with open(args.out, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        for path in args.pgn_files:
            print(f"Reading {path}")
            for headers, move_text in read_games(path):
                read += 1
                moves, reason = check_game(headers, move_text, args.time_control, args.min_moves)
                if reason:
                    skipped[reason] += 1
                else:
                    kept += 1
                    for row in game_rows(headers, moves, start_seconds, added_seconds):
                        writer.writerow(row)
                        games_per_player[row["player"]] += 1
                if read % 1_000_000 == 0:
                    print(f"  {read:,} games read, {kept:,} kept")
                if args.max_games and read >= args.max_games:
                    break
            if args.max_games and read >= args.max_games:
                break

    print(f"\nRead {read:,} games, kept {kept:,} -> {args.out}")
    for reason, count in skipped.most_common():
        print(f"  skipped {count:,}: {reason}")
    print_player_counts(games_per_player)


if __name__ == "__main__":
    main()
