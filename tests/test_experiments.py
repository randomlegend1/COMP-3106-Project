import numpy as np
import pandas as pd
import pytest

from baselines import CentipawnRuleBaseline, MajorityBaseline
from decision_tree import DecisionTree
from evaluate import games_needed
from experiments import combine, per_game_numbers, player_game_rows, several_games_table, single_game_table
from features import ALL_FEATURES
from knn import KNearestNeighbours
from naive_bayes import GaussianNaiveBayes


def fake_players(n_players=48, seed=0):
    """Small made-up data set: each player's features depend on their bracket, plus noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_players):
        bracket = p % 4
        n_games = 3 if p % 6 == 0 else 12  # some players don't have many games
        for g in range(n_games):
            row = {f: rng.normal(bracket, 1.0) for f in ALL_FEATURES}
            row["avg_cp_loss"] = 100 - 20 * bracket + rng.normal(0, 10)
            row.update({"player": f"p{p}", "bracket": bracket,
                        "utc_datetime": pd.Timestamp("2018-01-01") + pd.Timedelta(hours=n_games - g)})
            rows.append(row)
    return pd.DataFrame(rows)


def trained(df):
    X, y = df[ALL_FEATURES].to_numpy(dtype=float), df["bracket"].to_numpy()
    models = {
        "Naive Bayes": GaussianNaiveBayes().fit(X, y),
        "k-NN": KNearestNeighbours(k=5).fit(X, y),
        "Decision tree": DecisionTree(max_depth=3, min_games_per_leaf=5).fit(X, y),
    }
    return models, MajorityBaseline().fit(y), CentipawnRuleBaseline().fit(df["avg_cp_loss"], y)


def test_combine_matches_each_models_own_method():
    df = fake_players()
    models, _, _ = trained(df)
    X = df[ALL_FEATURES].to_numpy(dtype=float)
    per_game = per_game_numbers(models, X)
    rows = np.array([3, 7, 8, 20])
    for name, model in models.items():
        assert combine(name, model, per_game[name], rows) == pytest.approx(model.combined_proba(X[rows]))


def test_games_are_taken_oldest_first():
    df = fake_players()
    rows = player_game_rows(df)
    for r in rows.values():
        # the fake games are stored newest first, so this only passes if they get sorted
        assert df.loc[r, "utc_datetime"].is_monotonic_increasing


def test_several_games_table():
    train, test = fake_players(seed=1), fake_players(seed=2)
    models, majority, rule = trained(train)
    per_game = per_game_numbers(models, test[ALL_FEATURES].to_numpy(dtype=float))
    table, confusions = several_games_table(test, models, per_game, majority, rule, 4)

    # 48 players have 1 and 5 games, but only the 40 with 12 games have 10
    assert table.groupby("games_per_player")["players"].first().to_dict() == {1: 48, 5: 40, 10: 40}
    assert set(table["model"]) == {"Naive Bayes", "k-NN", "Decision tree", "Most common bracket",
                                   "Centipawn-loss rule"}
    assert table["accuracy"].between(0, 1).all()
    assert confusions[("Naive Bayes", 10)].sum() == 40
    # with this much signal, 10 games should beat 1 game for Naive Bayes
    nb = table[table["model"] == "Naive Bayes"].set_index("games_per_player")
    assert nb.loc[10, "accuracy"] >= nb.loc[1, "accuracy"]


def test_single_game_table():
    train, test = fake_players(seed=1), fake_players(seed=2)
    models, majority, rule = trained(train)
    per_game = per_game_numbers(models, test[ALL_FEATURES].to_numpy(dtype=float))
    table, confusions = single_game_table(test, models, per_game, majority, rule, 4)
    assert len(table) == 5 and (table["games"] == len(test)).all()
    assert confusions["k-NN"].sum() == len(test)


def test_games_needed_for_any_model():
    results = pd.DataFrame({
        "model": ["k-NN"] * 3 + ["Naive Bayes"] * 3,
        "games_per_player": [1, 10, 50] * 2,
        "accuracy": [0.30, 0.45, 0.46, 0.30, 0.40, 0.60],
    })
    assert games_needed(results, model="k-NN") == (10, 50)  # 0.45 is within 2 points of 0.46
    assert games_needed(results) == (50, 50)
