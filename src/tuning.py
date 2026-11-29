"""5-fold cross-validation to pick k for k-NN and max_depth for the decision tree.

Only the training players are used here. The test players are saved for the
final results, so they never affect which setting we pick.

The folds are split by player (GroupKFold with the player as the group), so
a player's games are never in both the part we train on and the part we check
on. That's the same idea as our main train/test split.

We pick the setting with the best average macro F1 over the 5 folds. We use
macro F1 instead of accuracy so a setting can't look good just by guessing
the biggest bracket more often.
"""

import numpy as np
from sklearn.model_selection import GroupKFold

from decision_tree import DecisionTree
from knn import KNearestNeighbours
from metrics import macro_f1


def player_folds(players, n_folds=5):
    """List of (train rows, check rows) for each fold, with every player in only one fold."""
    players = np.asarray(players)
    return list(GroupKFold(n_splits=n_folds).split(np.zeros(len(players)), groups=players))


def best_setting(table):
    # highest average score, and the first one in the list if there's a tie
    return max(table, key=table.get)


def tune_k(X, y, players, k_values, n_folds=5):
    """Returns (best k, {k: average macro F1 over the folds})."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    n_brackets = int(y.max()) + 1
    scores = {k: [] for k in k_values}

    for train_rows, check_rows in player_folds(players, n_folds):
        knn = KNearestNeighbours().fit(X[train_rows], y[train_rows])
        # find the neighbours once with the biggest k. They come back closest first,
        # so the first k of them are the k nearest for every smaller k too.
        neighbours = knn.nearest(X[check_rows], max(k_values))
        for k in k_values:
            guess = knn.classes_[np.argmax(knn.vote(neighbours[:, :k]), axis=1)]
            scores[k].append(macro_f1(y[check_rows], guess, n_brackets))

    table = {k: float(np.mean(s)) for k, s in scores.items()}
    return best_setting(table), table


def tune_depth(X, y, players, depths, n_folds=5, seed=42):
    """Returns (best max_depth, {max_depth: average macro F1 over the folds})."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    n_brackets = int(y.max()) + 1
    scores = {d: [] for d in depths}

    for train_rows, check_rows in player_folds(players, n_folds):
        for d in depths:
            tree = DecisionTree(max_depth=d, seed=seed).fit(X[train_rows], y[train_rows])
            scores[d].append(macro_f1(y[check_rows], tree.predict(X[check_rows]), n_brackets))

    table = {d: float(np.mean(s)) for d, s in scores.items()}
    return best_setting(table), table
