import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initializes the RNN with random weights and zero biases using PyTorch modules.
        """
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn_cell = nn.RNNCell(input_size, hidden_size, nonlinearity='tanh')
        self.fc = nn.Linear(hidden_size, output_size)

        nn.init.normal_(self.rnn_cell.weight_ih, mean=0.0, std=0.01)
        nn.init.normal_(self.rnn_cell.weight_hh, mean=0.0, std=0.01)
        nn.init.zeros_(self.rnn_cell.bias_ih)
        nn.init.zeros_(self.rnn_cell.bias_hh)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc.bias)

        self.optimizer = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the RNN for a given sequence of inputs.
        """
        x = x.to(dtype=self.fc.weight.dtype)
        T = x.shape[0]
        
        h = torch.zeros(1, self.hidden_size, dtype=x.dtype, device=x.device)
        outputs = []
        
        for t in range(T):
            x_t = x[t].unsqueeze(0)
            h = self.rnn_cell(x_t, h)
            y_t = self.fc(h)
            outputs.append(y_t.squeeze(0).unsqueeze(-1))
            
        self.last_outputs = torch.stack(outputs, dim=0)
        return self.last_outputs

    def backward(self, x: torch.Tensor, y: torch.Tensor, learning_rate: float) -> None:
        """
        Backpropagation through time to adjust weights based on error gradient.
        Loss: 0.5 * sum of squared errors over all time steps, followed by one plain SGD step
        (no momentum) on every parameter of self.rnn_cell and self.fc.
        """
        y_pred = self.forward(x)
        y_true = y.to(dtype=y_pred.dtype, device=y_pred.device).reshape_as(y_pred)
        
        loss = 0.5 * torch.sum((y_pred - y_true) ** 2)
        
        self.zero_grad()
        
        loss.backward()
        
        with torch.no_grad():
            for param in self.parameters():
                if param.grad is not None:
                    param -= learning_rate * param.grad
