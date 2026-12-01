import numpy as np

def average_growth(factors):
    arr = np.asarray(factors, dtype=float)
    if arr.size == 0:
        return 1.0
    return float(np.prod(arr) ** (1.0 / arr.size))
