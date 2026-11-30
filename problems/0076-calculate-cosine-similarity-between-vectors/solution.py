import numpy as np

def cosine_similarity(v1, v2):
    """
    Calculate the cosine_similarity of two vectors.
    Args:
        vec1 (numpy.ndarray): 1D array representing the first vector.
        vec2 (numpy.ndarray): 1D array representing the second vector.
    Returns:
        The cosine_similarity of the two vectors.
    """
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    cos_sim = np.dot(v1, v2) / denom if denom > 0 else 0.0

    return cos_sim
