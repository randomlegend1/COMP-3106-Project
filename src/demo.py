"""Week 4 demo: type in a Lichess username and watch the guess change game by game.

1. Download the player's analysed blitz games from the Lichess API
   (or read a saved PGN file if there's no internet).
2. Keep their 5+0 games with the same checks as build_dataset.py, and work
   out the same 6 features for the player's side of each game.
3. Train Gaussian Naive Bayes on every player in data/features.csv.
4. Combine the games one at a time (oldest first) with Bayes' rule and print
   the bracket probabilities after each game.
5. Save a chart of the probabilities to demo_cache/USERNAME.png.

Run:
    python src/demo.py

To use a saved file instead of downloading, set pgn_file at the top of main().
Every download is saved to demo_cache/USERNAME.pgn, so it can be reused later.
"""

import os
import urllib.error
import urllib.request

import matplotlib

matplotlib.use("Agg")  # save files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_dataset import check_game, game_rows
from features import ALL_FEATURES, parse_time_control
from naive_bayes import GaussianNaiveBayes
from pgn_reader import iter_games
from plots import TEXT, setup_axes
from split import add_brackets, bracket_cutoffs, bracket_names, load_features, split_players

API_URL = ("https://lichess.org/api/games/user/{username}"
           "?perfType=blitz&rated=true&analysed=true&clocks=true&evals=true&max={max_games}")

# light blue for the lowest bracket up to dark blue for the highest
BRACKET_COLOURS = ["#a9cbf0", "#64a0e2", "#2a78d6", "#123f75"]


def download_games(username, max_games):
    """Get the player's games from Lichess as PGN text."""
    url = API_URL.format(username=username, max_games=max_games)
    # Lichess gives a 404 if there's no User-Agent, so we say who we are
    request = urllib.request.Request(url, headers={
        "Accept": "application/x-chess-pgn",
        "User-Agent": "COMP3106 student project demo",
    })
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read().decode("utf-8", errors="replace")


def player_rows(pgn_text, username, time_control="300+0", min_moves=15):
    """Turn PGN text into one row of features per game, for this player only, oldest first."""
    start_seconds, added_seconds = parse_time_control(time_control)
    username = username.lower()
    rows = []
    for headers, move_text in iter_games(pgn_text.splitlines()):
        # The 2018 database says "Rated Blitz game" but the API now says "rated blitz game",
        # so fix the capitals before using the same check as build_dataset.py
        if headers.get("Event", "").lower() == "rated blitz game":
            headers["Event"] = "Rated Blitz game"
        moves, reason = check_game(headers, move_text, time_control, min_moves)
        if reason:
            continue
        for row in game_rows(headers, moves, start_seconds, added_seconds):
            if row["player"] == username:
                rows.append(row)

    df = pd.DataFrame(rows, columns=["game_id", "player", "color", "rating", "utc_datetime", "n_moves"] + ALL_FEATURES)
    df["utc_datetime"] = pd.to_datetime(df["utc_datetime"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    # the API gives the newest game first, but we want to add them up in the order they were played
    return df.sort_values("utc_datetime").reset_index(drop=True)


def train_model(features_csv, min_games, n_brackets, seed, leave_out):
    """Train Naive Bayes on every player we have (no test set needed for the demo).

    The cut-offs come from the training players of the usual split, so the
    brackets are the same as in the report. If the demo player is in our 2018
    data, we leave them out so the model has never seen them.
    """
    df = load_features(features_csv, min_games)
    train, _ = split_players(df, seed=seed)
    cutoffs = bracket_cutoffs(train, n_brackets)
    df = df[df["player"] != leave_out.lower()]
    df = add_brackets(df, cutoffs)
    nb = GaussianNaiveBayes().fit(df[ALL_FEATURES].to_numpy(dtype=float), df["bracket"].to_numpy())
    return nb, cutoffs, df["player"].nunique()


def print_table(games, probs, names):
    """One line per game: the probabilities after combining games 1 to that game."""
    width = max(len(n) for n in names) + 2
    print(f"{'Game':>4}  {'Date':<10}  {'Rating':>6}" + "".join(f"{n:>{width}}" for n in names) + "   Guess")
    for i, (row, p) in enumerate(zip(games.itertuples(), probs)):
        date = row.utc_datetime.strftime("%Y-%m-%d") if pd.notna(row.utc_datetime) else "?"
        cells = "".join(f"{x:>{width}.0%}" for x in p)
        print(f"{i + 1:>4}  {date:<10}  {row.rating:>6}{cells}   {names[int(np.argmax(p))]}")


def save_chart(username, probs, names, actual, median_rating, path):
    """Line chart: probability of each bracket after each game."""
    fig, ax = plt.subplots(figsize=(8, 4))
    setup_axes(ax)
    games = np.arange(1, len(probs) + 1)
    for k, name in enumerate(names):
        # make the player's actual bracket a thicker line so it stands out
        ax.plot(games, probs[:, k], color=BRACKET_COLOURS[k], linewidth=3 if k == actual else 1.8,
                marker="o", markersize=3, label=name + (" (actual)" if k == actual else ""))
    ax.axhline(0.25, color="#8a8984", linewidth=1, linestyle=":")  # where every bracket starts out
    ax.set_xlim(0.5, len(probs) + 0.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Games combined (oldest first)", color=TEXT)
    ax.set_ylabel("Probability", color=TEXT)
    ax.set_title(f"{username}: actual bracket {names[actual]} (median rating {median_rating:.0f})", fontsize=11)
    ax.legend(title="Bracket", frameon=False, fontsize=8, title_fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    username = None          # None = ask with input()
    pgn_file = None          # e.g. "demo_cache/someone.pgn" to skip the download (backup if no wifi)
    features_csv = "data/features.csv"
    cache_dir = "demo_cache"
    max_games = 300          # games to ask Lichess for. Only some are 5+0, so we ask for more than we need
    time_control = "300+0"
    min_moves = 15
    min_games = 25           # same as the rest of the project
    n_brackets = 4
    seed = 42                # same split as the experiments, so the cut-offs match the report
    games_to_use = 50        # use the player's most recent 50 usable games (50 is our biggest n)
    min_games_needed = 5     # don't bother guessing with fewer games than this

    os.makedirs(cache_dir, exist_ok=True)

    if pgn_file:
        if username is None:
            username = os.path.splitext(os.path.basename(pgn_file))[0]
        print(f"Reading saved games from {pgn_file}")
        with open(pgn_file, encoding="utf-8", errors="replace") as f:
            text = f.read()
    else:
        if username is None:
            username = input("Lichess username: ").strip()
        print(f"Downloading up to {max_games} analysed blitz games for {username} from Lichess...")
        try:
            text = download_games(username, max_games)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"Lichess says there's no user called '{username}'. Check the spelling.")
            elif e.code == 429:
                print("Lichess says we asked too many times. Wait a minute, or set pgn_file to use a saved file.")
            else:
                print(f"Lichess sent back an error ({e.code}). Try again, or set pgn_file to use a saved file.")
            return
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"Couldn't reach Lichess ({e}). Set pgn_file at the top of main() to use a saved file.")
            return
        saved = os.path.join(cache_dir, f"{username}.pgn")
        with open(saved, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Saved the games to {saved}")

    games = player_rows(text, username, time_control, min_moves)
    print(f"{len(games)} usable {time_control} games (analysed, not a tournament, {min_moves}+ moves each)")
    if len(games) < min_games_needed:
        print(f"That's not enough to make a guess (we want at least {min_games_needed}). "
              f"Try another username, ideally someone who plays a lot of 5+0 and asks for analysis.")
        return
    if len(games) > games_to_use:
        games = games.tail(games_to_use).reset_index(drop=True)
        print(f"Using the most recent {games_to_use}")

    print(f"\nTraining Naive Bayes on {features_csv}...")
    nb, cutoffs, n_players = train_model(features_csv, min_games, n_brackets, seed, leave_out=username)
    names = bracket_names(cutoffs)
    print(f"Trained on {n_players:,} players. Brackets: {', '.join(names)}\n")

    probs = nb.running_proba(games[ALL_FEATURES].to_numpy(dtype=float))
    print_table(games, probs, names)

    median_rating = games["rating"].median()
    actual = int(np.searchsorted(cutoffs, median_rating, side="right"))  # same rule as add_brackets
    final = int(np.argmax(probs[-1]))
    print(f"\nFinal guess after {len(games)} games: {names[final]} ({probs[-1][final]:.0%} sure)")
    print(f"Actual: median rating {median_rating:.0f}, bracket {names[actual]}  "
          f"({'right' if final == actual else 'wrong'})")

    chart = os.path.join(cache_dir, f"{username}.png")
    save_chart(username, probs, names, actual, median_rating, chart)
    print(f"Saved the chart to {chart}")


if __name__ == "__main__":
    main()
