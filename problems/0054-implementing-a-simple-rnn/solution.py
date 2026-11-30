import numpy as np

def rnn_forward(input_sequence: list[list[float]], initial_hidden_state: list[float], Wx: list[list[float]], Wh: list[list[float]], b: list[float]) -> list[float]:
    h = np.asarray(initial_hidden_state, dtype=float)
    Wx = np.asarray(Wx, dtype=float)
    Wh = np.asarray(Wh, dtype=float)
    b = np.asarray(b, dtype=float)

    for x in input_sequence:
        x_t = np.asarray(x, dtype=float)
        h = np.tanh(Wx @ x_t + Wh @ h + b)
    
    final_hidden_state = [round(float(val), 4) for val in h]
    
    return final_hidden_state