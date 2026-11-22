"""
Baseline models that the GNB needs to beat

Most common bracket: always guess the bracket with the most training games.
Centipawn loss rule: uses one feature only. For each bracket we find the
   middle (median) average centipawn loss of its training games, then guess
   the bracket whose median is closest. For several games we average the
   player's centipawn loss over those games first.
"""

import numpy as np

class MajorityBaseline:
    def fit(self, y):
        values, counts = np.unique(y, return_counts=True)
        self.guess_ = values[np.argmax(counts)]
        return self

    def predict(self, n):
        return np.full(n, self.guess_)

    def predict_player(self, cp_losses):
        return self.guess_

class CentipawnRuleBaseline:
    def fit(self, cp_loss, y):
        cp_loss = np.asarray(cp_loss, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        medians = []
        for c in self.classes_:
            medians.append(np.nanmedian(cp_loss[y == c]))

        self.medians_ = np.array(medians)
        return self

    def predict(self, cp_loss):
        cp_loss = np.asarray(cp_loss, dtype=float)
        distance = np.abs(cp_loss[:, None] - self.medians_[None, :])

        return self.classes_[np.argmin(distance, axis=1)]

    # One guess for a player from all of their centipawn losses
    def predict_player(self, cp_losses):
        return self.predict([np.nanmean(cp_losses)])[0]
