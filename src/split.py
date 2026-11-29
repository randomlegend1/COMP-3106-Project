"""load the features, split by player and give each player a bracket"""

import numpy as np
import pandas as pd

# Read the data and keep only players with at least min_games
def load_features(path, min_games=25):
    df = pd.read_csv(path)
    df["utc_datetime"] = pd.to_datetime(df["utc_datetime"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    games = df["player"].value_counts()
    keep = games[games >= min_games].index

    return df[df["player"].isin(keep)].reset_index(drop=True)

# Hold out split by player, returns train_df, test_df
def split_players(df, test_fraction=0.2, seed=42):
    players = np.array(sorted(df["player"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(players)
    n_test = int(round(len(players) * test_fraction))
    test_players = set(players[:n_test])
    in_test = df["player"].isin(test_players)

    return df[~in_test].reset_index(drop=True), df[in_test].reset_index(drop=True)

# Rating = median of a players ratings over all their games
def player_ratings(df):
    return df.groupby("player")["rating"].median()


# Makes sure that each bracket has the same number of training players
def bracket_cutoffs(train_df, n_brackets=4):
    ratings = player_ratings(train_df)
    points = np.linspace(0, 1, n_brackets + 1)[1:-1]

    return [int(round(r)) for r in np.quantile(ratings, points)]

# Add a 'bracket' column (0 = lowest) from each player's rating.
def add_brackets(df, cutoffs):
    ratings = player_ratings(df)
    player_bracket = pd.Series(np.searchsorted(cutoffs, ratings.values, side="right"), index=ratings.index)
    df = df.copy()
    df["bracket"] = df["player"].map(player_bracket)

    return df

# Names for printing, e.g. [1300, 1550, 1800] -> <1300, 1300-1549, 1550-1799, 1800+
# (the real cut-offs come from the training players, see bracket_cutoffs)
def bracket_names(cutoffs):
    names = [f"<{cutoffs[0]}"]
    for low, high in zip(cutoffs[:-1], cutoffs[1:]):
        names.append(f"{low}-{high - 1}")
    names.append(f"{cutoffs[-1]}+")

    return names
