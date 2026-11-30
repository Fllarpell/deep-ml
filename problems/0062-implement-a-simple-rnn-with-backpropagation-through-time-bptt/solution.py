import numpy as np

class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initializes the RNN with random weights and zero biases.
        """
        self.hidden_size = hidden_size
        self.W_xh = np.random.randn(hidden_size, input_size)*0.01
        self.W_hh = np.random.randn(hidden_size, hidden_size)*0.01
        self.W_hy = np.random.randn(output_size, hidden_size)*0.01
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))

    def forward(self, x):
        """
        Forward pass through the RNN for a given sequence of inputs.
        """
        x = np.asarray(x, dtype=float)
        T, input_size = x.shape
        
        self.h_states = [np.zeros((self.hidden_size, 1))]
        self.y_preds = []
        
        h = self.h_states[0]
        for t in range(T):
            x_t = x[t].reshape(input_size, 1)
            h = np.tanh(self.W_xh @ x_t + self.W_hh @ h + self.b_h)
            y_t = self.W_hy @ h + self.b_y
            
            self.h_states.append(h)
            self.y_preds.append(y_t)
            
        return np.array(self.y_preds)

    def backward(self, x, y, learning_rate):
        """
        Backpropagation through time to adjust weights based on error gradient.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        T, input_size = x.shape
        output_size = self.b_y.shape[0]
        
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)
        
        dh_next = np.zeros((self.hidden_size, 1))
        
        for t in reversed(range(T)):
            x_t = x[t].reshape(input_size, 1)
            y_true_t = y[t].reshape(output_size, 1)
            
            h_t = self.h_states[t + 1]
            h_prev = self.h_states[t]
            y_pred_t = self.y_preds[t]
            
            dy = y_pred_t - y_true_t
            
            dW_hy += dy @ h_t.T
            db_y += dy
            
            dh = self.W_hy.T @ dy + dh_next
            
            dh_raw = (1.0 - h_t ** 2) * dh
            
            dW_xh += dh_raw @ x_t.T
            dW_hh += dh_raw @ h_prev.T
            db_h += dh_raw
            
            dh_next = self.W_hh.T @ dh_raw
            
        self.W_xh -= learning_rate * dW_xh
        self.W_hh -= learning_rate * dW_hh
        self.W_hy -= learning_rate * dW_hy
        self.b_h -= learning_rate * db_h
        self.b_y -= learning_rate * db_y
