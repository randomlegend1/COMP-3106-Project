import math

import pytest

from build_dataset import check_game, game_rows
from features import parse_eval, parse_moves, player_features
from pgn_reader import iter_games

# A tiny 3-move game we can work out by hand (5+0, so no time added per move)
MOVE_TEXT = (
    "1. e4 { [%eval 0.2] [%clk 0:05:00] } 1... e5 { [%eval 0.3] [%clk 0:05:00] } "
    "2. Nf3 { [%eval 0.25] [%clk 0:04:50] } 2... Nc6 { [%eval 0.3] [%clk 0:04:55] } "
    "3. Bc4 { [%eval -2.5] [%clk 0:04:30] } 3... Nf6 { [%eval #-3] [%clk 0:04:52] } 0-1"
)

HEADERS = {
    "Event": "Rated Blitz game",
    "Site": "https://lichess.org/abcd1234",
    "White": "Alice",
    "Black": "Bob",
    "Result": "0-1",
    "UTCDate": "2018.01.05",
    "UTCTime": "12:00:00",
    "WhiteElo": "1500",
    "BlackElo": "1520",
    "TimeControl": "300+0",
    "Termination": "Normal",
}


def test_parse_eval_handles_mates_and_caps():
    assert parse_eval("0.35") == 0.35
    assert parse_eval("#4") == 10.0
    assert parse_eval("#-2") == -10.0
    assert parse_eval("-25.3") == -10.0


def test_parse_moves():
    moves = parse_moves(MOVE_TEXT)
    assert len(moves) == 6
    assert moves[0] == (0.2, 300)
    assert moves[4] == (-2.5, 270)
    assert moves[5] == (-10.0, 292)


def test_white_features():
    f = player_features(parse_moves(MOVE_TEXT), "white", 300, 0)
    assert f["n_moves"] == 3
    assert f["avg_sec_per_move"] == pytest.approx(10.0)  # 0 + 10 + 20 seconds
    assert f["clock_used"] == pytest.approx(0.1)  # 30 of 300 seconds
    # move 2: 0.30 -> 0.25 loses 5 cp; move 3: 0.30 -> -2.5 loses 280 cp (a blunder)
    assert f["avg_cp_loss"] == pytest.approx(142.5)
    assert f["num_blunders"] == 1
    assert f["time_at_first_blunder"] == 270
    assert math.isnan(f["close_vs_decided_time"])  # never in a decided position


def test_black_features_use_blacks_side():
    f = player_features(parse_moves(MOVE_TEXT), "black", 300, 0)
    # 0.2 -> 0.3 is worse for Black (10 cp), 0.25 -> 0.3 (5 cp), -2.5 -> mate for Black (0 cp)
    assert f["avg_cp_loss"] == pytest.approx(5.0)
    assert f["num_blunders"] == 0
    assert math.isnan(f["time_at_first_blunder"])
    assert f["avg_sec_per_move"] == pytest.approx(8 / 3)  # 0 + 5 + 3 seconds


def test_close_vs_decided_time():
    # White thinks 20s while it's close and 4s once it's decided -> +16
    move_text = (
        "1. e4 { [%eval 0.2] [%clk 0:05:00] } 1... e5 { [%eval 0.2] [%clk 0:05:00] } "
        "2. Nf3 { [%eval 0.2] [%clk 0:04:40] } 2... f6 { [%eval 5.0] [%clk 0:04:58] } "
        "3. d4 { [%eval 5.0] [%clk 0:04:36] } 3... g5 { [%eval 5.2] [%clk 0:04:57] }"
    )
    f = player_features(parse_moves(move_text), "white", 300, 0)
    assert f["close_vs_decided_time"] == pytest.approx(20 - 4)


def test_iter_games_splits_games():
    text = (
        '[Event "A"]\n[Site "x"]\n\n1. e4 e5 1-0\n\n'
        '[Event "B"]\n[Site "y"]\n\n1. d4 d5 0-1\n'
    )
    games = list(iter_games(text.splitlines()))
    assert [h["Event"] for h, _ in games] == ["A", "B"]
    assert games[1][1] == "1. d4 d5 0-1"


def test_check_game_filters():
    long_game = " ".join([MOVE_TEXT.replace(" 0-1", "")] * 6)
    moves, reason = check_game(HEADERS, long_game, "300+0", min_moves=15)
    assert reason is None and len(moves) == 36

    tournament = {**HEADERS, "Event": "Rated Blitz tournament https://lichess.org/tournament/x"}
    assert check_game(tournament, long_game, "300+0", 15)[1] == "not a rated blitz game"
    assert check_game({**HEADERS, "WhiteTitle": "BOT"}, long_game, "300+0", 15)[1] == "bot account"
    assert check_game({**HEADERS, "TimeControl": "180+0"}, long_game, "300+0", 15)[1] == "other time control"
    assert check_game(HEADERS, MOVE_TEXT, "300+0", 15)[1] == "too short"
    no_scores = "1. e4 { [%clk 0:05:00] } 1... e5 { [%clk 0:05:00] }"
    assert check_game(HEADERS, no_scores, "300+0", 15)[1] == "no engine scores or no clocks"


def test_game_rows():
    rows = game_rows(HEADERS, parse_moves(MOVE_TEXT), 300, 0)
    assert [r["player"] for r in rows] == ["alice", "bob"]
    assert rows[0]["game_id"] == "abcd1234"
    assert rows[1]["rating"] == 1520
    assert rows[0]["utc_datetime"] == "2018.01.05 12:00:00"


def test_losing_on_time_counts_as_using_the_whole_clock():
    headers = {**HEADERS, "Termination": "Time forfeit", "Result": "0-1"}  # White ran out of time
    white, black = game_rows(headers, parse_moves(MOVE_TEXT), 300, 0)
    assert white["clock_used"] == 1.0
    assert black["clock_used"] == pytest.approx(8 / 300)
