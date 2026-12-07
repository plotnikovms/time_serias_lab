import torch
from torch import nn


class RNN(nn.Module):
    """Autoregressive Elman RNN trained with one-step teacher forcing.

    The RNN receives the previous observation as an input and outputs the
    next observation. During forecasting, predictions replace future inputs.

    Args:
        n_observed: Number of observed variables.
        n_hidden: Dimension of the recurrent hidden state.
    """

    def __init__(self, n_observed: int, n_hidden: int):
        super().__init__()
        self.n_observed = n_observed
        self.n_hidden = n_hidden
        self.W_h = nn.Parameter(torch.randn(n_hidden, n_hidden) * 0.1)
        self.W_x = nn.Parameter(torch.randn(n_hidden, n_observed) * 0.1)
        self.W_y = nn.Parameter(torch.randn(n_observed, n_hidden) * 0.1)
        self.b_h = nn.Parameter(torch.zeros(n_hidden))
        self.b_y = nn.Parameter(torch.zeros(n_observed))

    def forward(
        self, history: torch.Tensor, future_steps: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute in-sample one-step errors and autoregressive forecasts.

        Args:
            history: Observations with shape (steps, n_observed).
            future_steps: Number of steps to forecast beyond history.

        Returns:
            errors: (steps - 1, n_observed) tensor.
            forecast: (future_steps, n_observed) tensor.
        """
        if history.ndim != 2 or history.shape[1] != self.n_observed or len(history) < 2:
            raise ValueError("Expected history of shape (steps>=2, n_observed)")
        if future_steps < 0:
            raise ValueError("future_steps must be nonnegative")

        hidden = history.new_zeros(self.n_hidden)
        errors = []
        previous = history[0]

        for i in range(1, len(history)):
            hidden = torch.tanh(self.W_h @ hidden + self.W_x @ previous + self.b_h)
            expected = self.W_y @ hidden + self.b_y
            errors.append(expected - history[i])
            previous = history[i]

        forecast = []
        for _ in range(future_steps):
            hidden = torch.tanh(self.W_h @ hidden + self.W_x @ previous + self.b_h)
            previous = self.W_y @ hidden + self.b_y
            forecast.append(previous)

        out = torch.stack(forecast) if forecast else history.new_empty((0, self.n_observed))
        return torch.stack(errors), out
