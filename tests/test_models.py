import numpy as np
import pandas as pd
import pytest

from baselines import CentipawnRuleBaseline, MajorityBaseline
from metrics import accuracy, confusion_matrix, macro_f1, off_by_one_accuracy
from naive_bayes import GaussianNaiveBayes
from split import add_brackets, bracket_cutoffs, bracket_names, split_players


def two_class_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X0 = rng.normal([0, 0], 1.0, size=(n, 2))
    X1 = rng.normal([1, 1], 1.0, size=(n, 2))
    return np.vstack([X0, X1]), np.array([0] * n + [1] * n)


def test_naive_bayes_learns_means_and_predicts():
    X, y = two_class_data()
    nb = GaussianNaiveBayes().fit(X, y)
    assert nb.means_[0] == pytest.approx([0, 0], abs=0.15)
    assert nb.means_[1] == pytest.approx([1, 1], abs=0.15)
    assert accuracy(y, nb.predict(X)) > 0.7
    assert nb.predict_proba(X).sum(axis=1) == pytest.approx(np.ones(len(X)))


def test_more_games_means_more_confidence():
    X, y = two_class_data()
    nb = GaussianNaiveBayes().fit(X, y)
    games = np.random.default_rng(1).normal([1, 1], 1.0, size=(30, 2))  # a class-1 player
    running = nb.running_proba(games)
    assert running[-1, 1] > running[0, 1]
    assert running[-1, 1] > 0.95
    assert running[-1] == pytest.approx(nb.combined_proba(games))


def test_missing_features_are_skipped():
    X, y = two_class_data()
    nb = GaussianNaiveBayes().fit(X, y)
    with_nan = nb.predict_proba(np.array([[np.nan, 3.0]]))
    only_second = GaussianNaiveBayes().fit(X[:, 1:], y).predict_proba(np.array([[3.0]]))
    assert with_nan == pytest.approx(only_second, abs=1e-6)


def test_baselines():
    y = np.array([0, 0, 0, 1, 2])
    assert MajorityBaseline().fit(y).predict(3).tolist() == [0, 0, 0]
    rule = CentipawnRuleBaseline().fit([90, 100, 110, 60, 30], y)
    assert rule.predict([95, 55, 20]).tolist() == [0, 1, 2]
    assert rule.predict_player([28, 32]) == 2


def test_metrics():
    y_true, y_pred = [0, 1, 2, 3], [0, 2, 2, 0]
    assert accuracy(y_true, y_pred) == 0.5
    assert off_by_one_accuracy(y_true, y_pred) == 0.75
    assert confusion_matrix(y_true, y_pred, 4)[3, 0] == 1
    assert 0 < macro_f1(y_true, y_pred, 4) < 1


def test_split_keeps_players_on_one_side_and_brackets_are_even():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(100):
        rating = int(rng.integers(800, 2400))
        for _ in range(int(rng.integers(5, 15))):
            rows.append({"player": f"p{i}", "rating": rating + int(rng.integers(-20, 20))})
    df = pd.DataFrame(rows)
    train, test = split_players(df, test_fraction=0.2, seed=0)
    assert not set(train["player"]) & set(test["player"])
    assert test["player"].nunique() == 20

    cutoffs = bracket_cutoffs(train, 4)
    assert len(cutoffs) == 3 and cutoffs == sorted(cutoffs)
    counts = add_brackets(train, cutoffs).groupby("player")["bracket"].first().value_counts()
    assert counts.min() >= 18 and counts.max() <= 22  # 80 players -> about 20 each
    assert bracket_names([1300, 1550, 1800]) == ["<1300", "1300-1549", "1550-1799", "1800+"]
