
import numpy as np

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Arrays must have the same non-empty shape.")
        
    mse = np.mean((y_true - y_pred) ** 2)
    
    return round(float(np.sqrt(mse)), 3)
