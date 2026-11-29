"""k-nearest neighbour, written by hand.

1. Fill in missing values (fill_missing.py), then put every feature on the
   same scale: (value - training mean) / training standard deviation.
   Without this, avg_cp_loss (around 30 to 150) would count way more than
   clock_used (0 to 1) just because its numbers are bigger.
2. For a new game, find the k training games closest to it (Euclidean distance).
3. The probability of each bracket is the share of those k games in that
   bracket. The guess is the bracket with the most votes.

For several games of the same player we average the probabilities over the
games, like the proposal says.
"""

import numpy as np

from fill_missing import MedianFiller


class KNearestNeighbours:
    def __init__(self, k=25, chunk_size=200):
        self.k = k
        # test games are compared with the training games 200 at a time,
        # so the table of distances fits in memory
        self.chunk_size = chunk_size

    def fit(self, X, y):
        self.filler_ = MedianFiller().fit(X)
        X = self.filler_.transform(X)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0  # a feature that never changes, so don't divide by 0
        self.X_ = (X - self.mean_) / self.std_

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.y_index_ = np.searchsorted(self.classes_, y)  # each game's bracket as 0, 1, 2, ...
        return self

    def scale(self, X):
        return (self.filler_.transform(X) - self.mean_) / self.std_

    def nearest(self, X, k):
        """Row numbers of the k closest training games for each game in X, closest first."""
        X = self.scale(X)
        k = min(k, len(self.X_))
        train_squared = (self.X_ ** 2).sum(axis=1)
        result = np.empty((len(X), k), dtype=int)

        for start in range(0, len(X), self.chunk_size):
            part = X[start:start + self.chunk_size]
            # squared distance: |a - b|^2 = |a|^2 + |b|^2 - 2(a . b)
            # same answer as adding up (a - b)^2 over the features, but a lot faster in numpy
            dist = (part ** 2).sum(axis=1)[:, None] + train_squared[None, :] - 2 * part @ self.X_.T
            # argpartition finds the k smallest without sorting the whole row, then we sort just those k
            closest = np.argpartition(dist, k - 1, axis=1)[:, :k]
            order = np.argsort(np.take_along_axis(dist, closest, axis=1), axis=1, kind="stable")
            result[start:start + len(part)] = np.take_along_axis(closest, order, axis=1)

        return result

    def vote(self, neighbours):
        """Share of the neighbours in each bracket. Shape (games, brackets)."""
        labels = self.y_index_[neighbours]
        probs = np.zeros((len(labels), len(self.classes_)))
        for c in range(len(self.classes_)):
            probs[:, c] = (labels == c).mean(axis=1)
        return probs

    def predict_proba(self, X):
        return self.vote(self.nearest(X, self.k))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def combined_proba(self, X_games):
        """Bracket probabilities for one player: the average over their games."""
        return self.predict_proba(X_games).mean(axis=0)
