import numpy as np

def softmax(values):
    values = np.asarray(values, dtype=float)
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

def pattern_weaver(n, crystal_values, dimension):
    v = np.asarray(crystal_values, dtype=float)
    
    scores = np.outer(v, v) / np.sqrt(dimension)
    
    weights = softmax(scores)
    
    outputs = weights @ v
    
    return [round(float(x), 4) for x in outputs]