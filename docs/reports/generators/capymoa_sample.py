"""Draw n rows from a CapyMOA stream into NumPy arrays (X, y)."""
import numpy as np


def sample(stream, n):
    stream.restart()
    first = stream.next_instance()
    X = np.empty((n, len(first.x)))
    reg = not stream.get_schema().is_classification()
    y = np.empty(n, dtype=np.float64 if reg else np.int64)
    inst = first
    for i in range(n):
        if i:
            inst = stream.next_instance()
        X[i] = inst.x
        y[i] = inst.y_value if reg else inst.y_index
    return X, y
