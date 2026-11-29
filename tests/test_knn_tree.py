import numpy as np
import pytest

from decision_tree import DecisionTree
from fill_missing import MedianFiller
from knn import KNearestNeighbours
from tuning import player_folds, tune_depth, tune_k


def test_median_filler():
    X = np.array([[1.0, np.nan], [3.0, 10.0], [np.nan, 20.0], [5.0, 30.0]])
    filler = MedianFiller().fit(X)
    assert filler.medians_.tolist() == [3.0, 20.0]
    filled = filler.transform(X)
    assert filled[0, 1] == 20.0 and filled[2, 0] == 3.0
    assert np.isnan(X[0, 1])  # the original isn't changed


def test_knn_by_hand():
    # one feature: bracket 0 at 0, 1, 2 and bracket 1 at 10, 11, 12
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    knn = KNearestNeighbours(k=3).fit(X, y)
    assert knn.predict([[1.5], [10.5]]).tolist() == [0, 1]
    # 3 closest to 6.8 are 10 (3.2 away), 11 (4.2) and 2 (4.8): one vote for 0, two for 1
    assert knn.predict_proba([[6.8]])[0] == pytest.approx([1 / 3, 2 / 3])
    assert knn.nearest([[6.8]], 3)[0].tolist() == [3, 4, 2]


def test_knn_neighbours_match_the_slow_way():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(300, 4)), rng.integers(0, 4, 300)
    new = rng.normal(size=(50, 4))
    knn = KNearestNeighbours(k=7, chunk_size=16).fit(X, y)
    fast = knn.nearest(new, 7)

    mean, std = X.mean(axis=0), X.std(axis=0)
    train, new = (X - mean) / std, (new - mean) / std
    for i in range(len(new)):
        dist = ((train - new[i]) ** 2).sum(axis=1)
        assert fast[i].tolist() == np.argsort(dist)[:7].tolist()


def test_knn_puts_features_on_the_same_scale():
    # feature 1 has the answer but tiny numbers, feature 2 is just noise in the hundreds
    rng = np.random.default_rng(1)

    def make(n):
        y = np.repeat([0, 1], n)
        X = np.column_stack([y * 0.01 + rng.normal(0, 0.002, 2 * n), rng.normal(0, 3, 2 * n)])
        return X, y

    X, y = make(300)
    X[:, 1] *= 100
    new_X, new_y = make(100)
    new_X[:, 1] *= 100
    knn = KNearestNeighbours(k=15).fit(X, y)
    assert (knn.predict(new_X) == new_y).mean() > 0.85


def test_missing_values_dont_break_the_models():
    X = np.array([[0.0, np.nan], [1.0, 5.0], [10.0, 6.0], [11.0, np.nan]])
    y = np.array([0, 0, 1, 1])
    assert KNearestNeighbours(k=1).fit(X, y).predict([[0.5, np.nan]]).tolist() == [0]
    tree = DecisionTree(max_depth=2, min_games_per_leaf=1).fit(X, y)
    assert tree.predict([[10.5, np.nan]]).tolist() == [1]


def test_tree_learns_a_simple_split():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 100, size=(500, 2))
    y = (X[:, 0] > 60).astype(int)  # only the first feature matters
    tree = DecisionTree(max_depth=2).fit(X, y)
    assert (tree.predict(X) == y).mean() > 0.97
    assert tree.feature_importance(["a", "b"])["a"] > 0.9


def test_combining_games_averages_the_probabilities():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(200, 3)), rng.integers(0, 4, 200)
    games = rng.normal(size=(10, 3))
    for model in [KNearestNeighbours(k=9).fit(X, y), DecisionTree(max_depth=3).fit(X, y)]:
        combined = model.combined_proba(games)
        assert combined == pytest.approx(model.predict_proba(games).mean(axis=0))
        assert combined.sum() == pytest.approx(1.0)


def players_with_brackets(n_players=40, games_each=10, seed=4):
    rng = np.random.default_rng(seed)
    X, y, players = [], [], []
    for p in range(n_players):
        bracket = p % 4
        for _ in range(games_each):
            X.append(rng.normal(bracket, 0.7, size=2))
            y.append(bracket)
            players.append(f"p{p}")
    return np.array(X), np.array(y), np.array(players)


def test_folds_never_share_a_player():
    _, _, players = players_with_brackets()
    folds = player_folds(players)
    assert len(folds) == 5
    for train_rows, check_rows in folds:
        assert not set(players[train_rows]) & set(players[check_rows])


def test_tuning_picks_from_the_list():
    X, y, players = players_with_brackets()
    best_k, k_table = tune_k(X, y, players, [1, 5, 15])
    assert set(k_table) == {1, 5, 15} and best_k == max(k_table, key=k_table.get)
    assert k_table[15] > k_table[1]  # with noisy games, more neighbours should help

    best_depth, depth_table = tune_depth(X, y, players, [1, 3])
    assert set(depth_table) == {1, 3} and best_depth in (1, 3)
    assert all(0 <= v <= 1 for v in depth_table.values())
