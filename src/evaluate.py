"""Train Naive Bayes and test it against the baselines

Tests (on test data):
  1. Single game: guess the bracket from each game
  2. multiple games: for each test player, make the guess based on their first n games (n = 1, 5, 10, 25, 50)
"""

import json
import os
import numpy as np
import pandas as pd

from baselines import CentipawnRuleBaseline, MajorityBaseline
from features import ALL_FEATURES, QUALITY_FEATURES, TIME_FEATURES
from metrics import accuracy, confusion_matrix, macro_f1, off_by_one_accuracy
from naive_bayes import GaussianNaiveBayes
from split import add_brackets, bracket_cutoffs, bracket_names, load_features, split_players

FEATURE_SETS = {"all": ALL_FEATURES, "time": TIME_FEATURES, "quality": QUALITY_FEATURES}
GAME_COUNTS = [1, 5, 10, 25, 50]
MIN_PLAYERS = 10  # minimum number of test players to have enough games for the multiple games test

def single_game_results(test, feature_cols, nb, majority, rule, n_brackets):
    actual = test["bracket"].to_numpy()
    probs = nb.predict_proba(test[feature_cols].to_numpy(dtype=float))
    guesses = {
        "Naive Bayes": nb.classes_[np.argmax(probs, axis=1)],
        "Most common bracket": majority.predict(len(test)),
        "Centipawn-loss rule": rule.predict(test["avg_cp_loss"].to_numpy()),
    }
    rows = []
    for name, guess in guesses.items():
        rows.append({
            "model": name,
            "games": len(test),
            "accuracy": accuracy(actual, guess),
            "macro_f1": macro_f1(actual, guess, n_brackets),
            "off_by_one": off_by_one_accuracy(actual, guess),
        })

    # Avg probability NB gave to the right bracket
    right = probs[np.arange(len(actual)), np.searchsorted(nb.classes_, actual)]
    rows[0]["prob_right_bracket"] = float(right.mean())
    return pd.DataFrame(rows), confusion_matrix(actual, guesses["Naive Bayes"], n_brackets)


def several_games_results(test, feature_cols, nb, majority, rule, n_brackets, only_players=None):
    """Combine each test player's first n games into one guess, for each n in GAME_COUNTS."""
    # each test player's games, oldest first
    by_player = {}
    for player, games in test.groupby("player"):
        by_player[player] = games.sort_values("utc_datetime")
    if only_players:
        by_player = {p: g for p, g in by_player.items() if p in only_players}

    rows = []
    for n in GAME_COUNTS:
        players = {p: g.head(n) for p, g in by_player.items() if len(g) >= n}
        if len(players) < MIN_PLAYERS:
            continue
        actual, nb_guess, nb_right, majority_guess, rule_guess = [], [], [], [], []
        for games in players.values():
            bracket = int(games["bracket"].iloc[0])
            probs = nb.combined_proba(games[feature_cols].to_numpy(dtype=float))

            actual.append(bracket)
            nb_guess.append(int(nb.classes_[np.argmax(probs)]))
            nb_right.append(float(probs[np.searchsorted(nb.classes_, bracket)]))
            majority_guess.append(int(majority.predict_player(None)))
            rule_guess.append(int(rule.predict_player(games["avg_cp_loss"].to_numpy())))

        for name, guess in [("Naive Bayes", nb_guess), ("Most common bracket", majority_guess), ("Centipawn-loss rule", rule_guess)]:
            row = {
                "games_per_player": n,
                "model": name,
                "players": len(actual),
                "accuracy": accuracy(actual, guess),
                "macro_f1": macro_f1(actual, guess, n_brackets),
                "off_by_one": off_by_one_accuracy(actual, guess),
            }
            if name == "Naive Bayes":
                row["prob_right_bracket"] = float(np.mean(nb_right))
            rows.append(row)

    return pd.DataFrame(rows)

def games_needed(results, model="Naive Bayes", margin=0.02):
    """Fewest games where the model gets within 2 percentage points of its accuracy at the biggest n."""
    rows = results[results["model"] == model].sort_values("games_per_player")
    if rows.empty:
        return None, None
    best = rows["accuracy"].iloc[-1]
    close_enough = rows[rows["accuracy"] >= best - margin]
    return int(close_enough["games_per_player"].iloc[0]), int(rows["games_per_player"].iloc[-1])

def main():
    features_csv = "data/features.csv"
    feature_set = "all"  # "all", "time" or "quality"
    min_games = 25
    n_brackets = 4
    seed = 42
    results_dir = "results"

    feature_cols = FEATURE_SETS[feature_set]
    df = load_features(features_csv, min_games)
    if df.empty:
        raise SystemExit(f"No players with at least {min_games} games.")

    train, test = split_players(df, seed=seed)
    cutoffs = bracket_cutoffs(train, n_brackets)
    train, test = add_brackets(train, cutoffs), add_brackets(test, cutoffs)
    names = bracket_names(cutoffs)

    print(f"Players: {df['player'].nunique():,} ({train['player'].nunique():,} train / {test['player'].nunique():,} test)")
    print(f"Games:   {len(df):,} ({len(train):,} train / {len(test):,} test)")
    print(f"Brackets: {names}")
    print(f"Features ({feature_set}): {feature_cols}\n")
    if train["player"].nunique() < 10 * n_brackets:
        print("Warning: very few training players, so these numbers won't mean much.\n")

    nb = GaussianNaiveBayes().fit(train[feature_cols], train["bracket"])
    majority = MajorityBaseline().fit(train["bracket"])
    rule = CentipawnRuleBaseline().fit(train["avg_cp_loss"], train["bracket"])

    single, confusion = single_game_results(test, feature_cols, nb, majority, rule, n_brackets)
    print("Single game (each test game on its own):")
    print(single.round(3).to_string(index=False))
    print("\nNaive Bayes confusion matrix (rows = actual bracket, columns = predicted):")
    print(pd.DataFrame(confusion, index=names, columns=names).to_string())

    several = several_games_results(test, feature_cols, nb, majority, rule, n_brackets)
    print("\nSeveral games (first n games of each test player, combined into one guess):")
    if several.empty:
        print(f"  not enough test players (need at least {MIN_PLAYERS})")
    else:
        print(several.round(3).to_string(index=False))

    needed = largest_n = None
    if not several.empty:
        largest_n = int(several["games_per_player"].max())
        games = test["player"].value_counts()
        same_players = set(games[games >= largest_n].index)
        fair = several_games_results(test, feature_cols, nb, majority, rule, n_brackets, same_players)
        needed, largest_n = games_needed(fair)
        if needed:
            print(f"\nGames needed (within 2 points of the {largest_n}-game accuracy, "
                  f"same {len(same_players)} players at every n): {needed}")

    os.makedirs(results_dir, exist_ok=True)
    tag = feature_set
    single.to_csv(os.path.join(results_dir, f"single_game_{tag}.csv"), index=False)
    several.to_csv(os.path.join(results_dir, f"several_games_{tag}.csv"), index=False)
    pd.DataFrame(confusion, index=names, columns=names).to_csv(os.path.join(results_dir, f"confusion_nb_{tag}.csv"))
    summary = {
        "features": feature_cols,
        "min_games": min_games,
        "seed": seed,
        "bracket_cutoffs": cutoffs,
        "bracket_names": names,
        "train_players": int(train["player"].nunique()),
        "test_players": int(test["player"].nunique()),
        "games_needed": needed,
        "compared_with_n": largest_n,
    }
    with open(os.path.join(results_dir, f"summary_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {results_dir}/")

if __name__ == "__main__":
    main()
