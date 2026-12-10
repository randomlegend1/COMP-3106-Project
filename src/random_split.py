"""Week 4: what happens if we split games at random instead of by player?

Everywhere else we split by player, so the model is always tested on people it
has never seen. Here we split the games at random instead (80/20), so most test
games come from players who also have games in training. The model could then
partly recognise the player instead of judging how they play, which would make
the results look better than they really are. This checks how big that effect is.

Each player keeps one bracket (from their median rating over all their games),
with the same cut-offs as the player split, so the numbers line up with week 3.

Saves results/random_vs_player_split.csv and results/random_vs_player_split.png.
"""

import os

import matplotlib

matplotlib.use("Agg")  # save files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import CentipawnRuleBaseline, MajorityBaseline
from decision_tree import DecisionTree
from features import ALL_FEATURES
from knn import KNearestNeighbours
from metrics import accuracy, macro_f1, off_by_one_accuracy
from naive_bayes import GaussianNaiveBayes
from plots import TEXT, setup_axes
from split import add_brackets, bracket_cutoffs, load_features, split_players

MODELS = ["Naive Bayes", "k-NN", "Decision tree", "Most common bracket", "Centipawn-loss rule"]
SPLIT_COLOURS = {"player": "#2a78d6", "random": "#a9cbf0"}
SPLIT_NAMES = {"player": "Split by player", "random": "Random split by game"}


def random_split_rows(df, test_fraction=0.2, seed=42):
    """Split the games (rows) at random, ignoring who played them. Returns train_df, test_df."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    n_test = int(round(len(df) * test_fraction))
    test_rows = np.sort(order[:n_test])
    train_rows = np.sort(order[n_test:])
    return df.iloc[train_rows].reset_index(drop=True), df.iloc[test_rows].reset_index(drop=True)


def random_split_scores(train, test, n_brackets, k, max_depth, seed):
    """Train every model on train and score it on each test game on its own."""
    X_train, y_train = train[ALL_FEATURES].to_numpy(dtype=float), train["bracket"].to_numpy()
    X_test, actual = test[ALL_FEATURES].to_numpy(dtype=float), test["bracket"].to_numpy()

    guesses = {
        "Naive Bayes": GaussianNaiveBayes().fit(X_train, y_train).predict(X_test),
        "k-NN": KNearestNeighbours(k=k).fit(X_train, y_train).predict(X_test),
        "Decision tree": DecisionTree(max_depth=max_depth, seed=seed).fit(X_train, y_train).predict(X_test),
        "Most common bracket": MajorityBaseline().fit(y_train).predict(len(test)),
        "Centipawn-loss rule": CentipawnRuleBaseline().fit(train["avg_cp_loss"], y_train)
                                                      .predict(test["avg_cp_loss"].to_numpy()),
    }
    rows = []
    for name in MODELS:
        rows.append({"model": name, "split": "random",
                     "accuracy": accuracy(actual, guesses[name]),
                     "macro_f1": macro_f1(actual, guesses[name], n_brackets),
                     "off_by_one": off_by_one_accuracy(actual, guesses[name])})
    return pd.DataFrame(rows)


def naive_bayes_over_seeds(df, seeds):
    """Naive Bayes single-game accuracy with both splits, for several seeds.

    With only ~337 test players, the player split moves around a lot from seed to
    seed, so this shows whether the gap between the two splits is bigger than that.
    """
    rows = []
    for seed in seeds:
        for split, (train, test) in [("player", split_players(df, seed=seed)),
                                     ("random", random_split_rows(df, seed=seed))]:
            nb = GaussianNaiveBayes().fit(train[ALL_FEATURES].to_numpy(dtype=float), train["bracket"].to_numpy())
            guess = nb.predict(test[ALL_FEATURES].to_numpy(dtype=float))
            rows.append({"seed": seed, "split": split, "accuracy": accuracy(test["bracket"].to_numpy(), guess)})
    return pd.DataFrame(rows)


def player_split_scores(path):
    """The week 3 single-game numbers (split by player, all features)."""
    week3 = pd.read_csv(path)
    week3 = week3[week3["feature_set"] == "all"]
    week3 = week3[["model", "accuracy", "macro_f1", "off_by_one"]].copy()
    week3.insert(1, "split", "player")
    return week3


def bar_chart(table, path):
    """Grouped bars: one group per model, player split vs random split."""
    fig, ax = plt.subplots(figsize=(9, 4))
    setup_axes(ax)
    x = np.arange(len(MODELS))
    width = 0.38
    for i, split in enumerate(["player", "random"]):
        part = table[table["split"] == split].set_index("model").reindex(MODELS)
        heights = part["accuracy"].to_numpy()
        bars = ax.bar(x + (i - 0.5) * width, heights, width - 0.03, color=SPLIT_COLOURS[split],
                      label=SPLIT_NAMES[split])
        ax.bar_label(bars, labels=[f"{h:.2f}" for h in heights], fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Single-game accuracy (4 brackets)", color=TEXT)
    ax.set_title("Split by player vs random split by game (one game, all features)", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    # settings (same as week 3, so the numbers line up)
    features_csv = "data/features.csv"
    min_games = 25
    n_brackets = 4
    seed = 42
    k = 51
    max_depth = 12
    extra_seeds = range(10)  # for the Naive Bayes noise check at the end
    results_dir = "results"

    df = load_features(features_csv, min_games)

    # brackets first, from each player's median over ALL their games, so a player has
    # the same bracket on both sides. The cut-offs are the ones from the player split.
    player_train, _ = split_players(df, seed=seed)
    cutoffs = bracket_cutoffs(player_train, n_brackets)
    df = add_brackets(df, cutoffs)

    train, test = random_split_rows(df, seed=seed)
    seen = test["player"].isin(set(train["player"]))
    print(f"Random split: {len(train):,} train games / {len(test):,} test games, cut-offs {cutoffs}")
    print(f"Test games from players who also have games in training: {seen.sum():,} of {len(test):,} "
          f"({seen.mean():.1%})")

    random_table = random_split_scores(train, test, n_brackets, k, max_depth, seed)
    player_table = player_split_scores(os.path.join(results_dir, "all_models_single_game.csv"))
    table = pd.concat([player_table, random_table], ignore_index=True)

    os.makedirs(results_dir, exist_ok=True)
    table.to_csv(os.path.join(results_dir, "random_vs_player_split.csv"), index=False)
    bar_chart(table, os.path.join(results_dir, "random_vs_player_split.png"))

    print("\nSingle game, all features:")
    print(table.round(3).to_string(index=False))

    print("\nHow much the random split adds (percentage points of accuracy):")
    for name in MODELS:
        by_split = table[table["model"] == name].set_index("split")["accuracy"]
        print(f"  {name:<20} {by_split['player']:.1%} -> {by_split['random']:.1%}  "
              f"({100 * (by_split['random'] - by_split['player']):+.1f})")

    # is that gap bigger than the normal seed-to-seed noise?
    seeds_table = naive_bayes_over_seeds(df, extra_seeds)
    seeds_table.to_csv(os.path.join(results_dir, "random_vs_player_split_seeds.csv"), index=False)
    print(f"\nNaive Bayes single-game accuracy over {len(extra_seeds)} seeds:")
    for split in ["player", "random"]:
        acc = seeds_table[seeds_table["split"] == split]["accuracy"]
        print(f"  {SPLIT_NAMES[split]:<22} mean {acc.mean():.1%}, lowest {acc.min():.1%}, highest {acc.max():.1%}")
    print(f"\nSaved random_vs_player_split.csv, random_vs_player_split_seeds.csv and "
          f"random_vs_player_split.png to {results_dir}/")


if __name__ == "__main__":
    main()
