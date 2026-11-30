import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    X = features.detach().clone().to(dtype=torch.float64)
    y = labels.detach().clone().to(dtype=torch.float64)
    
    weights = initial_weights.detach().clone().to(dtype=torch.float64).requires_grad_(True)
    bias = torch.tensor(float(initial_bias), dtype=torch.float64, requires_grad=True)
    
    criterion = nn.MSELoss()
    mse_values = []
    
    for _ in range(epochs):
        z = X @ weights + bias
        predictions = torch.sigmoid(z)
        
        loss = criterion(predictions, y)
        mse_values.append(round(loss.item(), 4))
        
        loss.backward()
        
        with torch.no_grad():
            weights -= learning_rate * weights.grad
            bias -= learning_rate * bias.grad
            
            weights.grad.zero_()
            bias.grad.zero_()
            
    updated_weights = [round(w, 4) for w in weights.detach().tolist()]
    updated_bias = round(bias.item(), 4)
    
    return updated_weights, updated_bias, mse_values