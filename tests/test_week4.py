import pandas as pd

import numpy as np

from demo import player_rows
from error_analysis import calibration_bins, distance_to_cutoff
from random_split import random_split_rows
from split import add_brackets


def test_calibration_bins_add_up_to_all_players():
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.25, 1.0, size=100)
    confidence[:3] = [0.25, 0.95, 1.0]  # the edges should land in a bin too
    correct = rng.random(100) < confidence
    table = calibration_bins(confidence, correct)

    assert table["players"].sum() == 100
    # the 1.0 goes in the last bin
    assert table["players"].iloc[-1] == np.sum(confidence >= 0.95)


def test_distance_to_nearest_cutoff():
    assert list(distance_to_cutoff([1300, 1535, 2000, 1400], [1318, 1535, 1763])) == [18, 0, 237, 82]


def test_random_split_keeps_20_percent_and_each_players_bracket():
    # 10 players with 20 games each, ratings from 1100 to 2000
    df = pd.DataFrame({"game_id": range(200),
                       "player": [f"p{p}" for p in range(10) for _ in range(20)],
                       "rating": [1100 + 100 * p for p in range(10) for _ in range(20)]})
    df = add_brackets(df, [1318, 1535, 1763])
    train, test = random_split_rows(df, seed=42)

    assert len(test) == 40 and len(train) == 160
    # no game is lost or used twice
    assert len(pd.concat([train, test]).drop_duplicates()) == len(df)
    # a player's bracket is the same on both sides of the split
    both = pd.concat([train, test])
    assert (both.groupby("player")["bracket"].nunique() == 1).all()
    # with a random split, the same players end up on both sides
    assert set(test["player"]) & set(train["player"])


def fake_game(white, black, day, time_control="300+0", event="rated blitz game", n_moves=20):
    """One game as PGN text, written the way the Lichess API sends it.

    The moves don't have to be legal, our code only reads the clocks and scores in the comments.
    """
    headers = {
        "Event": event,
        "Site": f"https://lichess.org/game{day}",
        "White": white,
        "Black": black,
        "Result": "1-0",
        "UTCDate": f"2026.12.{day:02d}",
        "UTCTime": "12:00:00",
        "WhiteElo": "1500",
        "BlackElo": "1450",
        "TimeControl": time_control,
        "Termination": "Normal",
    }
    moves = []
    for i in range(n_moves):
        clock = 300 - 3 * i
        moves.append(f"{i + 1}. e4 {{ [%eval 0.2] [%clk 0:{clock // 60:02d}:{clock % 60:02d}] }} "
                     f"{i + 1}... e5 {{ [%eval 0.3] [%clk 0:{clock // 60:02d}:{clock % 60:02d}] }}")
    header_text = "\n".join(f'[{k} "{v}"]' for k, v in headers.items())
    return f"{header_text}\n\n{' '.join(moves)} 1-0\n\n"


def test_demo_keeps_only_the_players_own_5_0_games():
    pgn = (
        fake_game("Alice", "Bob", day=3)
        + fake_game("Carol", "alice", day=1)                          # Alice as Black, different capitals
        + fake_game("Alice", "Dave", day=2, time_control="180+0")     # wrong time control
        + fake_game("Alice", "Eve", day=4, event="Hourly Blitz Arena")  # tournament
        + fake_game("Alice", "Frank", day=5, n_moves=10)              # too short
        + fake_game("Bob", "Carol", day=6)                            # Alice didn't play
    )
    rows = player_rows(pgn, "ALICE")

    assert len(rows) == 2
    assert set(rows["player"]) == {"alice"}
    # oldest game first, even though the PGN had the newer one first
    assert list(rows["color"]) == ["black", "white"]
    assert rows["utc_datetime"].is_monotonic_increasing


def test_demo_with_no_usable_games_gives_empty_table():
    rows = player_rows(fake_game("Bob", "Carol", day=1), "alice")
    assert len(rows) == 0
