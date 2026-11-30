import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    max_score = np.max(scores)
    shifted = scores - max_score
    
    return shifted - np.log(np.sum(np.exp(shifted)))