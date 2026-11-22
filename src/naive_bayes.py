"""Gaussian Naive Bayes model

Training: for each bracket, store its prior (share of training games) and
each feature's mean and variance

One game: P(bracket)*P(feature 1 | bracket)*...*P(feature 6 | bracket),
using the bell curve formula for each feature

Several games: P(bracket)*P(game 1 | bracket)*...*P(game n | bracket) 
treating the games as independent given the bracket

Multiplying lots of small probabilities rounds to 0, so we add logs instead of multiplying and use log(a*b) = log a + log b

If a feature is missing for a game we just leave that feature out of the product
"""

import numpy as np

class GaussianNaiveBayes:
    def __init__(self, min_variance=1e-6):
        # keeps a variance from being too close to 0
        self.min_variance = min_variance

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]

        self.log_prior_ = np.zeros(n_classes)
        self.means_ = np.zeros((n_classes, n_features))
        self.vars_ = np.zeros((n_classes, n_features))
        for k, c in enumerate(self.classes_):
            rows = X[y == c]
            self.log_prior_[k] = np.log(len(rows) / len(X))
            self.means_[k] = np.nanmean(rows, axis=0)            # nan-versions skip missing values
            self.vars_[k] = np.nanvar(rows, axis=0, ddof=1)      # sample variance, like Assignment 2

        # if a bracket never had a value for some feature, use the numbers from all brackets
        all_means, all_vars = np.nanmean(X, axis=0), np.nanvar(X, axis=0, ddof=1)
        self.means_ = np.where(np.isnan(self.means_), all_means, self.means_)
        self.vars_ = np.where(np.isnan(self.vars_), all_vars, self.vars_)
        self.vars_ = np.maximum(self.vars_, self.min_variance)
        return self

    def game_log_probs(self, X):
        """log P(game | bracket) for each game and bracket, shape (games, brackets)."""
        X = np.asarray(X, dtype=float)
        diff = X[:, None, :] - self.means_[None, :, :]
        # log of the normal formula: -1/2 * (log(2*pi*variance) + (x - mean)^2 / variance)
        log_normal = -0.5 * (np.log(2 * np.pi * self.vars_)[None, :, :] + diff**2 / self.vars_[None, :, :])
        log_normal = np.where(np.isnan(X)[:, None, :], 0.0, log_normal)  # missing feature: leave it out
        return log_normal.sum(axis=2)

    @staticmethod
    def to_probabilities(log_scores):
        """Turn log scores back into probabilities that add up to 1.

        We subtract the biggest score first so exp() doesn't round everything to 0.
        That doesn't change the answer because we divide by the total anyway.
        """
        log_scores = log_scores - log_scores.max(axis=-1, keepdims=True)
        probs = np.exp(log_scores)
        return probs / probs.sum(axis=-1, keepdims=True)

    def predict_proba(self, X):
        """Bracket probabilities for each game on its own."""
        return self.to_probabilities(self.log_prior_ + self.game_log_probs(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def combined_proba(self, X_games):
        """Bracket probabilities for one player after seeing all of X_games."""
        total = self.log_prior_ + self.game_log_probs(X_games).sum(axis=0)
        return self.to_probabilities(total)

    def running_proba(self, X_games):
        """Probabilities after game 1, after games 1-2, ..., after all games.

        Shape (games, brackets). Used for the demo and the plots.
        """
        running_total = np.cumsum(self.game_log_probs(X_games), axis=0)
        return self.to_probabilities(self.log_prior_ + running_total)
