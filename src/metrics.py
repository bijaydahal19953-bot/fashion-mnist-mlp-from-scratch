import numpy as np


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, num_classes=10):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, pred in zip(y_true, y_pred):
        matrix[int(target), int(pred)] += 1
    return matrix


def per_class_accuracy(confusion):
    denom = confusion.sum(axis=1)
    return np.divide(
        np.diag(confusion),
        np.maximum(denom, 1),
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
