import numpy as np

# correct predictions / all predictions
def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

# the correct bracket or the one right next to it
def off_by_one_accuracy(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= 1))

# Rows = actual elo bracket, columns = predicted bracket
def confusion_matrix(y_true, y_pred, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        matrix[int(actual), int(predicted)] += 1
    return matrix

def macro_f1(y_true, y_pred, n_classes):
    """
    One score from 0 to 1 for how well the model does on every bracket, we calculate
    precision and recall for each bracket and then take the average
    """

    matrix = confusion_matrix(y_true, y_pred, n_classes)
    scores = []

    for i in range(n_classes):
        true_pos = matrix[i, i]
        predicted_pos = matrix[:, i].sum()
        actual_pos = matrix[i, :].sum()

        precision = true_pos / predicted_pos if predicted_pos else 0.0
        recall = true_pos / actual_pos if actual_pos else 0.0

        f1 = 0.0
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        scores.append(f1)

    return float(np.mean(scores))
