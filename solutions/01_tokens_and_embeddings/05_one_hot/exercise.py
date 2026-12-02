import numpy as np


def one_hot(y: list, num_classes=None) -> np.ndarray:
    labels = np.asarray(y, dtype=int)
    width = int(labels.max()) + 1 if num_classes is None else num_classes
    encoded = np.zeros((labels.size, width), dtype=float)
    encoded[np.arange(labels.size), labels] = 1.0
    return encoded
