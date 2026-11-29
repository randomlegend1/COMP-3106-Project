"""Makes a fake Lichess-style PGN file so we can test the code without real data.

The moves are random legal moves. The clocks and engine scores are made up so
that stronger fake players lose less score per move, blunder less, and think
longer when the game is close, which gives the models something to find.
It also mixes in games our filters should throw out (bullet, tournaments,
bots, no engine scores, too short, abandoned).

The results you get from this fake data mean nothing. Only use it to check
that the code runs.

Example:
    python tools/make_fake_pgn.py --players 200 --games 6000 --out data/raw/fake.pgn.zst
"""

import argparse
import datetime as dt
import os
import random
import string

import chess
import zstandard

START_SECONDS = 300


def clock_text(seconds):
    """300 -> '0:05:00'"""
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def score_text(pawns, rng):
    """Write a score the way Lichess does, sometimes as a forced mate like '#-3'."""
    if abs(pawns) > 9 and rng.random() < 0.5:
        mate_in = rng.randint(1, 6)
        return f"#{mate_in}" if pawns > 0 else f"#-{mate_in}"
    return f"{max(-30.0, min(30.0, pawns)):.2f}"


def play_style(rating):
    """How a fake player of this rating plays. s goes from 0 (weakest) to 1 (strongest)."""
    s = min(1.0, max(0.0, (rating - 800) / 1700))
    return {
        "avg_loss": 0.9 - 0.6 * s,          # pawns lost on a normal move
        "blunder_chance": 0.08 - 0.065 * s,
        "avg_time": 3.0 + 1.5 * s,          # seconds per move
        "close_factor": 1.1 + 1.2 * s,      # how much longer they think when the game is close
    }


def play_fake_game(rng, white_rating, black_rating, with_scores=True, max_moves=None):
    """Return (move_text, result, termination)."""
    board = chess.Board()
    style = {chess.WHITE: play_style(white_rating), chess.BLACK: play_style(black_rating)}
    clocks = {chess.WHITE: START_SECONDS, chess.BLACK: START_SECONDS}
    score = 0.2
    total_moves = max_moves or rng.randint(40, 140)  # counting both players' moves
    parts = []
    result, termination = None, "Normal"

    for i in range(total_moves):
        if board.is_game_over():
            break
        player = board.turn
        st = style[player]
        side = 1 if player == chess.WHITE else -1

        # time for this move (on Lichess the clock doesn't run on each side's first move)
        if i >= 2:
            avg = st["avg_time"]
            if abs(score) <= 1.0:
                avg *= st["close_factor"]
            elif abs(score) >= 3.0:
                avg *= 0.6
            clocks[player] -= rng.gammavariate(2.0, avg / 2.0)
        if clocks[player] <= 0:
            result = "0-1" if player == chess.WHITE else "1-0"
            termination = "Time forfeit"
            break

        # how much score this move gives away
        if rng.random() < st["blunder_chance"]:
            loss = rng.uniform(2.0, 6.0)
        else:
            loss = rng.expovariate(1.0 / st["avg_loss"])
        score = score - side * loss + rng.gauss(0, 0.05)

        move = rng.choice(list(board.legal_moves))
        san = board.san(move)
        board.push(move)

        number = i // 2 + 1
        prefix = f"{number}. " if player == chess.WHITE else f"{number}... "
        comment = f"[%clk {clock_text(clocks[player])}]"
        if with_scores:
            comment = f"[%eval {score_text(score, rng)}] " + comment
        parts.append(f"{prefix}{san} {{ {comment} }}")

    if result is None:
        if score > 1.5:
            result = "1-0"
        elif score < -1.5:
            result = "0-1"
        else:
            result = rng.choice(["1-0", "0-1", "1/2-1/2"])
    parts.append(result)
    return " ".join(parts), result, termination


def random_id(rng):
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(8))


def make_players(rng, count):
    players = []
    for i in range(count):
        rating = int(min(2600, max(700, rng.gauss(1500, 380))))
        how_often = rng.lognormvariate(0, 0.8)  # some people play a lot more than others
        players.append({"name": f"player_{i:03d}", "rating": rating, "how_often": how_often})
    return players


def pick_opponent(rng, players, me):
    """Lichess pairs people of similar rating, so pick someone within 200 points."""
    near = [p for p in players if p is not me and abs(p["rating"] - me["rating"]) <= 200]
    return rng.choice(near or [p for p in players if p is not me])


def game_pgn(rng, white, black, when, event="Rated Blitz game", time_control="300+0",
             with_scores=True, max_moves=None, title=None, termination=None):
    white_elo = white["rating"] + int(rng.gauss(0, 40))
    black_elo = black["rating"] + int(rng.gauss(0, 40))
    move_text, result, how_it_ended = play_fake_game(rng, white_elo, black_elo, with_scores, max_moves)
    headers = [
        ("Event", event),
        ("Site", f"https://lichess.org/{random_id(rng)}"),
        ("Date", when.strftime("%Y.%m.%d")),
        ("Round", "-"),
        ("White", white["name"]),
        ("Black", black["name"]),
        ("Result", result),
        ("UTCDate", when.strftime("%Y.%m.%d")),
        ("UTCTime", when.strftime("%H:%M:%S")),
        ("WhiteElo", str(white_elo)),
        ("BlackElo", str(black_elo)),
    ]
    if title:
        headers.append(("WhiteTitle", title))
    headers += [
        ("ECO", "?"),
        ("Opening", "?"),
        ("TimeControl", time_control),
        ("Termination", termination or how_it_ended),
    ]
    header_text = "\n".join(f'[{k} "{v}"]' for k, v in headers)
    return f"{header_text}\n\n{move_text}\n\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--players", type=int, default=200)
    parser.add_argument("--games", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=3106)
    parser.add_argument("--out", default="data/raw/fake.pgn")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    players = make_players(rng, args.players)
    weights = [p["how_often"] for p in players]
    start = dt.datetime(2018, 1, 1)
    games = []

    for g in range(args.games):
        when = start + dt.timedelta(minutes=7 * g)
        white = rng.choices(players, weights)[0]
        black = pick_opponent(rng, players, white)
        if rng.random() < 0.5:
            white, black = black, white

        # about a third of the games are ones the filters should skip
        roll = rng.random()
        if roll < 0.10:
            games.append(game_pgn(rng, white, black, when, with_scores=False))
        elif roll < 0.17:
            games.append(game_pgn(rng, white, black, when, event="Rated Bullet game", time_control="60+0"))
        elif roll < 0.22:
            games.append(game_pgn(rng, white, black, when, event="Rated Blitz tournament https://lichess.org/tournament/abc"))
        elif roll < 0.25:
            games.append(game_pgn(rng, white, black, when, title="BOT"))
        elif roll < 0.30:
            games.append(game_pgn(rng, white, black, when, max_moves=rng.randint(6, 25)))
        elif roll < 0.32:
            games.append(game_pgn(rng, white, black, when, termination="Abandoned"))
        else:
            games.append(game_pgn(rng, white, black, when))

    data = "".join(games)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.out.endswith(".zst"):
        with open(args.out, "wb") as f:
            f.write(zstandard.ZstdCompressor().compress(data.encode("utf-8")))
    else:
        with open(args.out, "w") as f:
            f.write(data)
    print(f"Wrote {args.games:,} fake games for {args.players} players to {args.out}")


if __name__ == "__main__":
    main()
