import numpy as np
def final_grade(scores, weights):
    # scores: one per piece of work, e.g. [80, 90, 70]
    # weights: how much each one counts, e.g. [20, 30, 50]
    # return one final grade
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(weights, dtype=float)
    return float(np.sum(scores * weights) / np.sum(weights))
