"""Week 4: where and why do the models go wrong?

Uses the same player split, cut-offs and models as experiments.py (all features).
Four parts:
  1. Calibration: when a model says it's 90% sure, is it right 90% of the time?
     For each test player we combine their first n games (n = 1, 5, 10, 25),
     take the probability of the guessed bracket as the "confidence", put the
     players into confidence bins, and compare each bin's confidence with its accuracy.
  2. Mistakes near the cut-offs: Naive Bayes accuracy after 25 games, grouped by
     how far the player's median rating is from the nearest cut-off.
  3. How far off are the mistakes: share of wrong guesses that are 1 bracket off vs 2+.
  4. Which features matter: train and test Naive Bayes without one feature at a
     time and see how much accuracy drops.
  5. A simple fix for Naive Bayes being too sure: divide the games' log-likelihoods
     by a number T, picked with 5-fold cross-validation on the training players.
     The fixed version is added to the calibration results as "Naive Bayes (fixed)".

Saves calibration.csv, calibration.png, error_by_distance.csv and
drop_one_feature.csv to results/.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")  # save files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from decision_tree import DecisionTree
from experiments import combine, per_game_numbers, player_game_rows
from features import ALL_FEATURES
from knn import KNearestNeighbours
from naive_bayes import GaussianNaiveBayes
from plots import COLOURS, GREY, TEXT, setup_axes
from split import add_brackets, bracket_cutoffs, load_features, player_ratings, split_players
from tuning import player_folds

MODELS = ["Naive Bayes", "k-NN", "Decision tree"]
CONFIDENCE_BINS = [0.25, 0.4, 0.6, 0.8, 0.95, 1.0]
DISTANCE_GROUPS = [0, 50, 100, 200, np.inf]


def first_n_games(models, per_game, by_player, brackets, n):
    """Combine each player's first n games. Returns {model: (guesses, confidences)} and the actual brackets.

    Players with fewer than n games are skipped.
    """
    players = [rows[:n] for rows in by_player.values() if len(rows) >= n]
    actual = np.array([brackets[rows[0]] for rows in players])
    results = {}
    for name, model in models.items():
        probs = np.array([combine(name, model, per_game[name], rows) for rows in players])
        guesses = model.classes_[np.argmax(probs, axis=1)]
        results[name] = (guesses, probs.max(axis=1))
    return results, actual


def calibration_bins(confidence, correct, edges=CONFIDENCE_BINS):
    """Group guesses by confidence. For each bin: how many, average confidence, and accuracy."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    # the last bin includes 1.0 (a model can be 100% sure)
    which_bin = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        inside = which_bin == b
        rows.append({
            "bin": f"{edges[b]:.2f}-{edges[b + 1]:.2f}",
            "players": int(inside.sum()),
            "avg_confidence": float(confidence[inside].mean()) if inside.any() else np.nan,
            "accuracy": float(correct[inside].mean()) if inside.any() else np.nan,
        })
    return pd.DataFrame(rows)


def distance_to_cutoff(ratings, cutoffs):
    """How many rating points each player is from the closest cut-off."""
    ratings = np.asarray(ratings, dtype=float)
    return np.abs(ratings[:, None] - np.array(cutoffs)[None, :]).min(axis=1)


def error_by_distance(distance, actual, guesses, edges=DISTANCE_GROUPS):
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (distance >= low) & (distance < high)
        name = f"{low:.0f}+" if np.isinf(high) else f"{low:.0f}-{high:.0f}"
        rows.append({
            "distance_from_cutoff": name,
            "players": int(inside.sum()),
            "accuracy": float(np.mean(actual[inside] == guesses[inside])) if inside.any() else np.nan,
            "off_by_one": float(np.mean(np.abs(actual[inside] - guesses[inside]) <= 1)) if inside.any() else np.nan,
        })
    return pd.DataFrame(rows)


def naive_bayes_accuracy(train, test, cols, by_player, n):
    """Naive Bayes accuracy for one game on its own and for the first n games combined, using only cols."""
    nb = GaussianNaiveBayes().fit(train[cols].to_numpy(dtype=float), train["bracket"].to_numpy())
    per_game = {"Naive Bayes": nb.game_log_probs(test[cols].to_numpy(dtype=float))}
    brackets = test["bracket"].to_numpy()
    single = np.mean(nb.predict(test[cols].to_numpy(dtype=float)) == brackets)
    results, actual = first_n_games({"Naive Bayes": nb}, per_game, by_player, brackets, n)
    return float(single), float(np.mean(results["Naive Bayes"][0] == actual))


def tempered_proba(nb, log_probs, T):
    """Naive Bayes for several games, but with the games' log-likelihoods divided by T.

    Naive Bayes treats every game (and every feature) as independent evidence, but
    a player's games are very alike, so it counts the same evidence many times and
    gets too sure. Dividing by T > 1 makes each game count for less. T = 1 is normal NB.
    """
    return nb.to_probabilities(nb.log_prior_ + log_probs.sum(axis=0) / T)


def pick_temperature(train, temperatures, n, n_folds=5):
    """Pick T with 5-fold cross-validation on the training players (folds split by player).

    Score = average log probability of the right bracket after each player's first n games.
    That score punishes being sure and wrong, so it picks the T that's honest about how sure to be.
    """
    X, y = train[ALL_FEATURES].to_numpy(dtype=float), train["bracket"].to_numpy()
    scores = {T: [] for T in temperatures}
    for train_rows, check_rows in player_folds(train["player"].to_numpy(), n_folds):
        nb = GaussianNaiveBayes().fit(X[train_rows], y[train_rows])
        check = train.iloc[check_rows].reset_index(drop=True)
        log_probs = nb.game_log_probs(check[ALL_FEATURES].to_numpy(dtype=float))
        for rows in player_game_rows(check).values():
            if len(rows) < n:
                continue
            right = np.searchsorted(nb.classes_, check["bracket"].iloc[rows[0]])
            for T in temperatures:
                probs = tempered_proba(nb, log_probs[rows[:n]], T)
                scores[T].append(np.log(max(probs[right], 1e-12)))  # stop log(0) from being -infinity
    table = {T: float(np.mean(s)) for T, s in scores.items()}
    return max(table, key=table.get), table


def calibration_chart(calibration, n, path, models):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    setup_axes(ax)
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1, label="Perfect (confidence = accuracy)")
    for name in models:
        part = calibration[(calibration["model"] == name) & (calibration["games"] == n) & (calibration["players"] > 0)]
        colour = COLOURS.get(name, COLOURS["Naive Bayes"])
        style = "-" if name in COLOURS else ":"  # the fixed Naive Bayes is a dotted blue line
        ax.plot(part["avg_confidence"], part["accuracy"], color=colour, linestyle=style, linewidth=2, marker="o",
                label=name)
        # how many players are in each point
        for x, y, count in zip(part["avg_confidence"], part["accuracy"], part["players"]):
            ax.annotate(str(count), (x, y), xytext=(4, -10), textcoords="offset points", fontsize=7,
                        color=colour)
    ax.set_xlim(0.2, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Confidence (probability of the guessed bracket)", color=TEXT)
    ax.set_ylabel("Accuracy", color=TEXT)
    ax.set_title(f"Calibration after {n} games (numbers = players)", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    # settings (same as week 3)
    features_csv = "data/features.csv"
    min_games = 25
    n_brackets = 4
    seed = 42
    k = 51
    max_depth = 12
    game_counts = [1, 5, 10, 25]
    temperatures = [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24]  # T = 1 means no change
    n = 25  # number of games for parts 2 to 4
    results_dir = "results"

    df = load_features(features_csv, min_games)
    train, test = split_players(df, seed=seed)
    cutoffs = bracket_cutoffs(train, n_brackets)
    train, test = add_brackets(train, cutoffs), add_brackets(test, cutoffs)
    print(f"Test players: {test['player'].nunique():,}, cut-offs {cutoffs}")

    X_train, y_train = train[ALL_FEATURES].to_numpy(dtype=float), train["bracket"].to_numpy()
    models = {
        "Naive Bayes": GaussianNaiveBayes().fit(X_train, y_train),
        "k-NN": KNearestNeighbours(k=k).fit(X_train, y_train),
        "Decision tree": DecisionTree(max_depth=max_depth, seed=seed).fit(X_train, y_train),
    }
    per_game = per_game_numbers(models, test[ALL_FEATURES].to_numpy(dtype=float))
    by_player = player_game_rows(test)
    brackets = test["bracket"].to_numpy()
    os.makedirs(results_dir, exist_ok=True)

    # 5 first, because part 1 uses it: pick T for the fixed Naive Bayes on the training players only
    best_T, T_table = pick_temperature(train, temperatures, n)
    fixed = "Naive Bayes (fixed)"

    # 1. calibration
    tables = []
    summary = []
    for games in game_counts:
        results, actual = first_n_games(models, per_game, by_player, brackets, games)
        nb = models["Naive Bayes"]
        fixed_probs = np.array([tempered_proba(nb, per_game["Naive Bayes"][rows[:games]], best_T)
                                for rows in by_player.values() if len(rows) >= games])
        results[fixed] = (nb.classes_[np.argmax(fixed_probs, axis=1)], fixed_probs.max(axis=1))
        for name in MODELS + [fixed]:
            guesses, confidence = results[name]
            table = calibration_bins(confidence, guesses == actual)
            table.insert(0, "games", games)
            table.insert(0, "model", name)
            tables.append(table)
            summary.append({"model": name, "games": games, "players": len(actual),
                            "avg_confidence": confidence.mean(), "accuracy": np.mean(guesses == actual)})
    calibration = pd.concat(tables, ignore_index=True)
    calibration.to_csv(os.path.join(results_dir, "calibration.csv"), index=False)
    calibration_chart(calibration, n, os.path.join(results_dir, "calibration.png"), MODELS + [fixed])

    summary = pd.DataFrame(summary)
    summary["overconfidence"] = summary["avg_confidence"] - summary["accuracy"]
    print("\n1. Calibration (average confidence vs actual accuracy; overconfidence = the difference)")
    print(summary.round(3).to_string(index=False))
    print(f"\nNaive Bayes after {n} games, by confidence bin:")
    nb_bins = calibration[(calibration["model"] == "Naive Bayes") & (calibration["games"] == n)]
    print(nb_bins.drop(columns=["model", "games"]).round(3).to_string(index=False))

    # 2. mistakes near the cut-offs (Naive Bayes, first n games)
    results, actual = first_n_games(models, per_game, by_player, brackets, n)
    guesses = results["Naive Bayes"][0]
    players = [p for p, rows in by_player.items() if len(rows) >= n]  # same order as first_n_games
    ratings = player_ratings(test).loc[players].to_numpy()
    by_distance = error_by_distance(distance_to_cutoff(ratings, cutoffs), actual, guesses)
    by_distance.to_csv(os.path.join(results_dir, "error_by_distance.csv"), index=False)
    print(f"\n2. Naive Bayes after {n} games, by distance from the nearest cut-off ({len(players)} players)")
    print(by_distance.round(3).to_string(index=False))

    # 3. how far off the mistakes are
    wrong = guesses != actual
    off = np.abs(guesses - actual)[wrong]
    print(f"\n3. Naive Bayes after {n} games got {wrong.sum()} of {len(actual)} players wrong:")
    print(f"   1 bracket off: {np.sum(off == 1)} ({np.mean(off == 1):.0%})")
    print(f"   2+ brackets off: {np.sum(off >= 2)} ({np.mean(off >= 2):.0%})")

    # 4. drop one feature at a time
    base_single, base_n = naive_bayes_accuracy(train, test, ALL_FEATURES, by_player, n)
    rows = []
    for feature in ALL_FEATURES:
        cols = [f for f in ALL_FEATURES if f != feature]
        single, combined = naive_bayes_accuracy(train, test, cols, by_player, n)
        rows.append({"feature_dropped": feature,
                     "accuracy_1_game": single, "drop_1_game": base_single - single,
                     f"accuracy_{n}_games": combined, f"drop_{n}_games": base_n - combined})
    drop = pd.DataFrame(rows).sort_values(f"drop_{n}_games", ascending=False)
    drop.to_csv(os.path.join(results_dir, "drop_one_feature.csv"), index=False)
    print(f"\n4. Naive Bayes without one feature (all features: {base_single:.3f} for 1 game, "
          f"{base_n:.3f} for {n} games; a positive drop means the feature helps)")
    print(drop.round(3).to_string(index=False))

    # 5. the fix
    print(f"\n5. Fixing Naive Bayes: 5-fold score (average log probability of the right bracket after {n} games)")
    for T, score in T_table.items():
        print(f"   T = {T:<4} {score:.3f}" + ("   <- best" if T == best_T else ""))
    print(f"   With T = {best_T} on the test players, after {n} games:")
    for name in ["Naive Bayes", fixed]:
        row = summary[(summary["model"] == name) & (summary["games"] == n)].iloc[0]
        print(f"   {name:<20} confidence {row['avg_confidence']:.3f}, accuracy {row['accuracy']:.3f}")

    with open(os.path.join(results_dir, "experiments_summary.json")) as f:
        importance = json.load(f)["settings_per_feature_set"]["all"]["tree_feature_importance"]
    print("\nDecision tree feature importance (from experiments.py):")
    for feature, value in sorted(importance.items(), key=lambda item: -item[1]):
        print(f"   {feature:<22} {value:.3f}")

    print(f"\nSaved calibration.csv, calibration.png, error_by_distance.csv and drop_one_feature.csv to {results_dir}/")


if __name__ == "__main__":
    main()
