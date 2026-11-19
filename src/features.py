"""Turns one game into features for each of the two players.

Lichess writes a comment after every move, for example
    1. e4 { [%eval 0.17] [%clk 0:05:00] } 1... c5 { [%eval 0.19] [%clk 0:05:00] }

  %clk   time left on the clock of the player who just moved
  %eval  the engine's score after the move, in pawns, from White's side
         (+1.5 = White is up about a pawn and a half, "#-4" = Black mates in 4)

Only games someone asked Lichess to analyse have %eval.
"""

import math
import re

COMMENT_RE = re.compile(r"\{([^}]*)\}")
EVAL_RE = re.compile(r"\[%eval\s+(#?-?\d+(?:\.\d+)?)\]")
CLOCK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")

MAX_EVAL = 10.0       # scores are capped at +/-10 pawns, and a forced mate counts as 10
BLUNDER_PAWNS = 2.0   # a move that loses 2+ pawns of score is a blunder
CLOSE_PAWNS = 1.0     # score within 1 pawn: the game is still close
DECIDED_PAWNS = 3.0   # score 3+ pawns either way: the game is basically decided

TIME_FEATURES = ["avg_sec_per_move", "clock_used", "close_vs_decided_time", "time_at_first_blunder"]
QUALITY_FEATURES = ["avg_cp_loss", "num_blunders"]
ALL_FEATURES = TIME_FEATURES + QUALITY_FEATURES


def parse_eval(text):
    """Turn an %eval value into pawns from White's side, capped at +/-MAX_EVAL."""
    if text.startswith("#"):
        return -MAX_EVAL if text.startswith("#-") else MAX_EVAL
    return max(-MAX_EVAL, min(MAX_EVAL, float(text)))


def parse_moves(move_text):
    """Get (score, clock_seconds) for every move in the game, in order.

    White's moves are at positions 0, 2, 4, ... and Black's at 1, 3, 5, ...
    The score is None if that move has no %eval.
    """
    moves = []
    for comment in COMMENT_RE.findall(move_text):
        clock_match = CLOCK_RE.search(comment)
        if not clock_match:
            continue
        h, m, s = clock_match.groups()
        clock = int(h) * 3600 + int(m) * 60 + float(s)
        eval_match = EVAL_RE.search(comment)
        score = parse_eval(eval_match.group(1)) if eval_match else None
        moves.append((score, clock))
    return moves


def parse_time_control(time_control):
    """'300+0' -> (300, 0): starting seconds and seconds added per move."""
    start, added = time_control.split("+")
    return int(start), int(added)


def average(values):
    return sum(values) / len(values) if values else math.nan


def player_features(moves, color, start_seconds, added_seconds):
    """Work out one player's features. color is "white" or "black"."""
    first = 0 if color == "white" else 1
    side = 1 if color == "white" else -1  # flips scores so + is good for this player

    times, cp_losses = [], []
    close_times, decided_times = [], []
    num_blunders = 0
    time_at_first_blunder = math.nan
    clock_before = start_seconds

    for i in range(first, len(moves), 2):
        score_after, clock_after = moves[i]

        # time spent = clock before the move - clock after + time added for the move
        spent = max(0.0, clock_before - clock_after + added_seconds)
        times.append(spent)
        clock_before = clock_after

        score_before = moves[i - 1][0] if i > 0 else None
        if score_before is None or score_after is None:
            continue

        # how much worse the position got for this player, in pawns (never below 0)
        loss = max(0.0, side * (score_before - score_after))
        cp_losses.append(loss * 100)

        if loss >= BLUNDER_PAWNS:
            num_blunders += 1
            if math.isnan(time_at_first_blunder):
                time_at_first_blunder = clock_after

        if abs(score_before) <= CLOSE_PAWNS:
            close_times.append(spent)
        elif abs(score_before) >= DECIDED_PAWNS:
            decided_times.append(spent)

    close_vs_decided = math.nan
    if close_times and decided_times:
        close_vs_decided = average(close_times) - average(decided_times)

    return {
        "n_moves": len(times),
        "avg_sec_per_move": average(times),
        "clock_used": min(1.0, max(0.0, (start_seconds - clock_before) / start_seconds)),
        "close_vs_decided_time": close_vs_decided,
        "time_at_first_blunder": time_at_first_blunder,
        "avg_cp_loss": average(cp_losses),
        "num_blunders": num_blunders,
    }
