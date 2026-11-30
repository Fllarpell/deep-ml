import numpy as np

def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    weights = np.array(initial_weights, dtype=float)
    bias = float(initial_bias)
    mse_values = []
    
    n_samples = len(y)
    
    for _ in range(epochs):
        z = X @ weights + bias
        predictions = 1.0 / (1.0 + np.exp(-z))
        
        mse = np.mean((predictions - y) ** 2)
        mse_values.append(round(float(mse), 4))
        
        errors = predictions - y
        sigmoid_grad = predictions * (1.0 - predictions)
        delta = (2.0 / n_samples) * errors * sigmoid_grad
        
        grad_w = X.T @ delta
        grad_b = np.sum(delta)
        
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
        
    updated_weights = [round(float(w), 4) for w in weights]
    updated_bias = round(float(bias), 4)
    
    return updated_weights, updated_bias, mse_values
