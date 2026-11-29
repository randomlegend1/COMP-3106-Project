"""Week 3: compare all the models on 1 to 50 games, with each set of features.

Models: Naive Bayes, k-NN, decision tree, and the two baselines.
For each feature set (all, time only, quality only):
  1. Tune k (k-NN) and max_depth (tree) with 5-fold cross-validation on the
     training players only (tuning.py).
  2. Train every model on all the training players.
  3. Single game: guess the bracket of every test game on its own.
  4. Several games: for each test player, combine their first n games
     (oldest first) into one guess, for n = 1, 5, 10, 25, 50.
     Naive Bayes multiplies the probabilities (adds logs), k-NN and the tree
     average them.
  5. Games needed: the fewest games where a model gets within 2 percentage
     points of its accuracy at the biggest n, using the same players at every n.

Results are saved as CSV files in results/. Run plots.py after this to make
the charts.
"""

import json
import os
import time

import numpy as np
import pandas as pd

from baselines import CentipawnRuleBaseline, MajorityBaseline
from decision_tree import DecisionTree
from evaluate import FEATURE_SETS, GAME_COUNTS, MIN_PLAYERS, games_needed
from knn import KNearestNeighbours
from metrics import accuracy, confusion_matrix, macro_f1, off_by_one_accuracy
from naive_bayes import GaussianNaiveBayes
from split import add_brackets, bracket_cutoffs, bracket_names, load_features, split_players
from tuning import tune_depth, tune_k

MODELS = ["Naive Bayes", "k-NN", "Decision tree"]
BASELINES = ["Most common bracket", "Centipawn-loss rule"]


def scores(actual, guess, n_brackets):
    return {
        "accuracy": accuracy(actual, guess),
        "macro_f1": macro_f1(actual, guess, n_brackets),
        "off_by_one": off_by_one_accuracy(actual, guess),
    }


def per_game_numbers(models, X):
    """Work out each model's numbers for every test game once, so combining games is quick later.

    Naive Bayes: log P(game | bracket), which we add up over games (same as multiplying).
    k-NN and the tree: the bracket probabilities, which we average over games.
    """
    return {
        "Naive Bayes": models["Naive Bayes"].game_log_probs(X),
        "k-NN": models["k-NN"].predict_proba(X),
        "Decision tree": models["Decision tree"].predict_proba(X),
    }


def combine(name, model, per_game, rows):
    """Bracket probabilities for one player, from the rows of their games."""
    if name == "Naive Bayes":
        # the prior is only counted once, then one log-likelihood per game
        return model.to_probabilities(model.log_prior_ + per_game[rows].sum(axis=0))
    return per_game[rows].mean(axis=0)


def single_game_probs(name, model, per_game):
    """Bracket probabilities for every game on its own."""
    if name == "Naive Bayes":
        return model.to_probabilities(model.log_prior_ + per_game)
    return per_game


def single_game_table(test, models, per_game, majority, rule, n_brackets):
    actual = test["bracket"].to_numpy()
    rows, confusions = [], {}
    for name in MODELS:
        probs = single_game_probs(name, models[name], per_game[name])
        guess = models[name].classes_[np.argmax(probs, axis=1)]
        right = probs[np.arange(len(test)), np.searchsorted(models[name].classes_, actual)]
        rows.append({"model": name, "games": len(test), **scores(actual, guess, n_brackets),
                     "prob_right_bracket": float(right.mean())})
        confusions[name] = confusion_matrix(actual, guess, n_brackets)

    rows.append({"model": "Most common bracket", "games": len(test),
                 **scores(actual, majority.predict(len(test)), n_brackets)})
    rows.append({"model": "Centipawn-loss rule", "games": len(test),
                 **scores(actual, rule.predict(test["avg_cp_loss"].to_numpy()), n_brackets)})
    return pd.DataFrame(rows), confusions


def player_game_rows(test, only_players=None):
    """Each test player's row numbers in test, oldest game first.

    test has the index 0, 1, 2, ... (split_players resets it), so these are also
    the row numbers in the per-game arrays.
    """
    ordered = test.sort_values("utc_datetime", kind="stable")
    rows = {p: g.index.to_numpy() for p, g in ordered.groupby("player")}
    if only_players is not None:
        rows = {p: r for p, r in rows.items() if p in only_players}
    return rows


def several_games_table(test, models, per_game, majority, rule, n_brackets, only_players=None):
    """Combine each test player's first n games into one guess, for each n in GAME_COUNTS."""
    by_player = player_game_rows(test, only_players)
    cp_loss = test["avg_cp_loss"].to_numpy()
    brackets = test["bracket"].to_numpy()
    table, confusions = [], {}

    for n in GAME_COUNTS:
        players = [r[:n] for r in by_player.values() if len(r) >= n]
        if len(players) < MIN_PLAYERS:
            continue
        actual = [int(brackets[r[0]]) for r in players]
        guesses = {name: [] for name in MODELS + BASELINES}
        right = {name: [] for name in MODELS}

        for rows, bracket in zip(players, actual):
            for name in MODELS:
                model = models[name]
                probs = combine(name, model, per_game[name], rows)
                guesses[name].append(int(model.classes_[np.argmax(probs)]))
                right[name].append(float(probs[np.searchsorted(model.classes_, bracket)]))
            guesses["Most common bracket"].append(int(majority.predict_player(None)))
            guesses["Centipawn-loss rule"].append(int(rule.predict_player(cp_loss[rows])))

        for name, guess in guesses.items():
            row = {"games_per_player": n, "model": name, "players": len(players),
                   **scores(actual, guess, n_brackets)}
            if name in right:
                row["prob_right_bracket"] = float(np.mean(right[name]))
                confusions[(name, n)] = confusion_matrix(actual, guess, n_brackets)
            table.append(row)

    return pd.DataFrame(table), confusions


def confusion_rows(feature_set, games, confusions_by_model, names):
    """Turn confusion matrices into long rows for one CSV file."""
    rows = []
    for name, matrix in confusions_by_model.items():
        for i, actual_name in enumerate(names):
            for j, predicted_name in enumerate(names):
                rows.append({"feature_set": feature_set, "model": name, "games": games,
                             "actual": actual_name, "predicted": predicted_name, "count": int(matrix[i, j])})
    return rows


def run_feature_set(feature_set, train, test, names, n_brackets, k_values, depths, seed):
    cols = FEATURE_SETS[feature_set]
    X_train = train[cols].to_numpy(dtype=float)
    y_train = train["bracket"].to_numpy()
    players = train["player"].to_numpy()
    print(f"\n========== {feature_set} features: {', '.join(cols)}")

    # 1. tuning on the training players only
    start = time.time()
    best_k, k_table = tune_k(X_train, y_train, players, k_values)
    best_depth, depth_table = tune_depth(X_train, y_train, players, depths, seed=seed)
    print(f"5-fold tuning took {time.time() - start:.0f}s: best k = {best_k}, best max_depth = {best_depth}")
    if best_k == max(k_values):
        print("  (best k is the biggest one we tried, so it might be worth adding bigger ones to k_values)")
    if best_depth == max(depths):
        print("  (best max_depth is the biggest one we tried, so it might be worth adding bigger ones to depths)")
    tuning = [{"feature_set": feature_set, "model": "k-NN", "setting": "k", "value": k, "cv_macro_f1": f}
              for k, f in k_table.items()]
    tuning += [{"feature_set": feature_set, "model": "Decision tree", "setting": "max_depth", "value": d,
                "cv_macro_f1": f} for d, f in depth_table.items()]

    # 2. train on all the training players
    models = {
        "Naive Bayes": GaussianNaiveBayes().fit(X_train, y_train),
        "k-NN": KNearestNeighbours(k=best_k).fit(X_train, y_train),
        "Decision tree": DecisionTree(max_depth=best_depth, seed=seed).fit(X_train, y_train),
    }
    majority = MajorityBaseline().fit(y_train)
    rule = CentipawnRuleBaseline().fit(train["avg_cp_loss"], y_train)
    per_game = per_game_numbers(models, test[cols].to_numpy(dtype=float))

    # 3. single game
    single, single_conf = single_game_table(test, models, per_game, majority, rule, n_brackets)
    print("\nSingle game (each test game on its own):")
    print(single.round(3).to_string(index=False))

    # 4. several games
    several, several_conf = several_games_table(test, models, per_game, majority, rule, n_brackets)
    print("\nSeveral games (first n games of each test player combined):")
    print(several.round(3).to_string(index=False) if not several.empty
          else f"  not enough test players (need at least {MIN_PLAYERS})")

    # 5. games needed, with the same players at every n so the comparison is fair
    needed_rows = []
    if not several.empty:
        largest_n = int(several["games_per_player"].max())
        counts = test["player"].value_counts()
        same_players = set(counts[counts >= largest_n].index)
        fair, _ = several_games_table(test, models, per_game, majority, rule, n_brackets, same_players)
        print(f"\nGames needed (within 2 points of the {largest_n}-game accuracy, same {len(same_players)} players):")
        for name in MODELS:
            needed, _ = games_needed(fair, model=name)
            print(f"  {name}: {needed}")
            needed_rows.append({"feature_set": feature_set, "model": name, "games_needed": needed,
                                "compared_with_n": largest_n, "players": len(same_players)})

    conf = confusion_rows(feature_set, "single", single_conf, names)
    for n in sorted({n for _, n in several_conf}):
        conf += confusion_rows(feature_set, str(n), {m: several_conf[(m, n)] for m in MODELS}, names)

    settings = {"best_k": best_k, "best_max_depth": best_depth,
                "tree_feature_importance": models["Decision tree"].feature_importance(cols)}
    single.insert(0, "feature_set", feature_set)
    several.insert(0, "feature_set", feature_set)
    return single, several, pd.DataFrame(tuning), pd.DataFrame(needed_rows), pd.DataFrame(conf), settings


def main():
    # settings
    features_csv = "data/features.csv"
    min_games = 25
    n_brackets = 4
    seed = 42
    results_dir = "results"
    feature_sets = ["all", "time", "quality"]
    k_values = [1, 5, 11, 25, 51, 101, 201, 401]  # odd numbers, so a vote between two brackets can't tie
    depths = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]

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
    if train["player"].nunique() < 10 * n_brackets:
        print("Warning: very few training players, so these numbers won't mean much.")

    parts = [run_feature_set(fs, train, test, names, n_brackets, k_values, depths, seed) for fs in feature_sets]

    os.makedirs(results_dir, exist_ok=True)
    files = ["all_models_single_game.csv", "all_models_several_games.csv", "tuning.csv",
             "games_needed.csv", "confusion_matrices.csv"]
    for i, name in enumerate(files):
        pd.concat([p[i] for p in parts], ignore_index=True).to_csv(os.path.join(results_dir, name), index=False)

    summary = {
        "min_games": min_games,
        "seed": seed,
        "bracket_cutoffs": cutoffs,
        "bracket_names": names,
        "train_players": int(train["player"].nunique()),
        "test_players": int(test["player"].nunique()),
        "train_games": len(train),
        "test_games": len(test),
        "settings_per_feature_set": {fs: p[5] for fs, p in zip(feature_sets, parts)},
    }
    with open(os.path.join(results_dir, "experiments_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {results_dir}/. Run python src/plots.py next to make the charts.")


if __name__ == "__main__":
    main()
