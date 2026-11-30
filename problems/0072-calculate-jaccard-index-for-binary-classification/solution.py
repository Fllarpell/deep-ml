
import numpy as np

def jaccard_index(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    intersection = np.sum((y_true == 1) & (y_pred == 1))
    union = np.sum((y_true == 1) | (y_pred == 1))
    
    if union == 0:
        return 0.0
        
    result = float(intersection / union)
    return round(result, 3)
