# Метрики для Titanic, бинарная классификация, survival 0/1
from collections.abc import Sequence


def accuracy(actual: Sequence[int], predicted: Sequence[int]) -> float:
    """Доля верных предсказаний."""
    if len(actual) != len(predicted):
        raise ValueError("lengths differ")
    if len(actual) == 0:
        raise ValueError("empty")
    correct = sum(1 for a, p in zip(actual, predicted) if a == p)
    return correct / len(actual)


def precision(actual: Sequence[int], predicted: Sequence[int]) -> float:
    """Precision = TP / (TP + FP)."""
    if len(actual) != len(predicted):
        raise ValueError("lengths differ")
    if len(actual) == 0:
        raise ValueError("empty")
    tp = sum(1 for a, p in zip(actual, predicted) if a == 1 and p == 1)
    fp = sum(1 for a, p in zip(actual, predicted) if a == 0 and p == 1)
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)


def recall(actual: Sequence[int], predicted: Sequence[int]) -> float:
    """Recall = TP / (TP + FN)."""
    if len(actual) != len(predicted):
        raise ValueError("lengths differ")
    if len(actual) == 0:
        raise ValueError("empty")
    tp = sum(1 for a, p in zip(actual, predicted) if a == 1 and p == 1)
    fn = sum(1 for a, p in zip(actual, predicted) if a == 1 and p == 0)
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def main() -> None:
    actual = [0, 1, 1, 0, 1]
    predicted = [0, 1, 0, 0, 1]
    print("Accuracy:", round(accuracy(actual, predicted), 4))
    print("Precision:", round(precision(actual, predicted), 4))
    print("Recall:", round(recall(actual, predicted), 4))