import torch

class LSTM:
    def __init__(self, input_size: int, hidden_size: int):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize weights and biases as float64 tensors
        self.Wf = torch.randn(hidden_size, input_size + hidden_size, dtype=torch.float64)
        self.Wi = torch.randn(hidden_size, input_size + hidden_size, dtype=torch.float64)
        self.Wc = torch.randn(hidden_size, input_size + hidden_size, dtype=torch.float64)
        self.Wo = torch.randn(hidden_size, input_size + hidden_size, dtype=torch.float64)

        self.bf = torch.zeros(hidden_size, 1, dtype=torch.float64)
        self.bi = torch.zeros(hidden_size, 1, dtype=torch.float64)
        self.bc = torch.zeros(hidden_size, 1, dtype=torch.float64)
        self.bo = torch.zeros(hidden_size, 1, dtype=torch.float64)

    def forward(self, x: torch.Tensor, initial_hidden_state: torch.Tensor, initial_cell_state: torch.Tensor):
        """
        Processes a sequence of inputs and returns the hidden states,
        final hidden state, and final cell state.
        """
        x = x.to(dtype=torch.float64)
        h = initial_hidden_state.to(dtype=torch.float64).reshape(self.hidden_size, 1)
        c = initial_cell_state.to(dtype=torch.float64).reshape(self.hidden_size, 1)

        outputs = []

        for t in range(x.shape[0]):
            # Текущий шаг x_t как вектор-столбец формы (D, 1)
            x_t = x[t].reshape(self.input_size, 1)

            # Объединяем скрытое состояние и вход по вертикали (dim=0): сначала h, затем x_t -> (H + D, 1)
            z_t = torch.cat((h, x_t), dim=0)

            # Вычисляем вентили через встроенные функции PyTorch
            f_t = torch.sigmoid(self.Wf @ z_t + self.bf)
            i_t = torch.sigmoid(self.Wi @ z_t + self.bi)
            c_tilde = torch.tanh(self.Wc @ z_t + self.bc)
            o_t = torch.sigmoid(self.Wo @ z_t + self.bo)

            # Обновляем долгосрочную (c) и краткосрочную (h) память
            c = f_t * c + i_t * c_tilde
            h = o_t * torch.tanh(c)

            outputs.append(h)

        # Собираем список тензоров (H, 1) в один тензор формы (T, H, 1)
        outputs = torch.stack(outputs, dim=0)
        return outputs, h, c
