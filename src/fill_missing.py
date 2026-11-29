"""Fill in missing feature values for k-NN and the decision tree.

Some features can be empty for a game, like time_at_first_blunder when the
player never blundered. Naive Bayes just leaves those out, but k-NN and the
tree need a number in every spot. We use that feature's median from the
training games (the median doesn't get pulled around by a few huge values
like the mean does).
"""

import numpy as np


class MedianFiller:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.medians_ = np.nanmedian(X, axis=0)
        # if a feature is empty in every training game, just use 0
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)  # np.array makes a copy, so the data passed in doesn't change
        rows, cols = np.where(np.isnan(X))
        X[rows, cols] = self.medians_[cols]
        return X
