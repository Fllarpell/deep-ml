import numpy as np
def average_speed(speeds):
    speeds = np.asarray(speeds, dtype=int)
    return len(speeds) / np.sum(1 / speeds)
