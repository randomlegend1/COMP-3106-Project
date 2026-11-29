"""Decision tree, using scikit-learn.

The tree learns yes/no questions like "is avg_cp_loss above 60?" that split
the brackets apart the best. criterion="entropy" means each question is picked
by information gain (how much it lowers the entropy of the brackets).
max_depth, how many questions deep the tree can go, is the setting we tune.

The tree needs a number in every spot, so missing values are filled in with
the training median first (fill_missing.py). For several games of the same
player we average the tree's probabilities over the games, the same as k-NN.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from fill_missing import MedianFiller


class DecisionTree:
    def __init__(self, max_depth=5, min_games_per_leaf=20, seed=42):
        self.max_depth = max_depth
        # each leaf needs at least this many training games, so no leaf is based on just 1 or 2 odd games
        self.min_games_per_leaf = min_games_per_leaf
        self.seed = seed

    def fit(self, X, y):
        self.filler_ = MedianFiller().fit(X)
        self.tree_ = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=self.max_depth,
            min_samples_leaf=self.min_games_per_leaf,
            random_state=self.seed,
        )
        self.tree_.fit(self.filler_.transform(X), np.asarray(y))
        self.classes_ = self.tree_.classes_
        return self

    def predict_proba(self, X):
        return self.tree_.predict_proba(self.filler_.transform(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def combined_proba(self, X_games):
        """Bracket probabilities for one player: the average over their games."""
        return self.predict_proba(X_games).mean(axis=0)

    def feature_importance(self, feature_names):
        """How much each feature helped the tree split the brackets (they add up to 1)."""
        return {name: float(v) for name, v in zip(feature_names, self.tree_.feature_importances_)}
