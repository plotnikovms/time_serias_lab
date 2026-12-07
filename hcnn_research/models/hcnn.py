import torch
from torch import nn


class HCNN(nn.Module):
    """Historical Consistent Neural Network for a single time series.

    Args:
        n_observed: Number of observed variables.
        n_state: Total number of observed and hidden variables.
        density: Fraction of active connections in the state transition matrix A.
                 Must be in (0, 1]. A value of 1.0 corresponds to a fully connected
                 matrix. The sparsity mask remains fixed throughout training.
    """

    def __init__(
        self,
        n_observed: int,
        n_state: int,
        density: float = 1.0,
        smoothing: bool = False,
    ) -> None:
        super().__init__()

        assert n_state >= n_observed >= 1

        self.n_state = n_state
        self.n_observed = n_observed
        self.A = nn.Parameter(torch.randn(n_state, n_state) * 0.1)

        mask = torch.rand(n_state, n_state) < density
        self.register_buffer("mask", mask)

        self.d = nn.Parameter(torch.full((n_state,), 0.5)) if smoothing else None

    def transition(
        self,
        state: torch.Tensor,
        A: torch.Tensor,
    ) -> torch.Tensor:
        predicted = A @ torch.tanh(state)

        if self.d is None:
            return predicted

        return (1 - self.d) * state + self.d * predicted

    def forward(
        self,
        history: torch.Tensor,
        future_steps: int = 0,
        ptf_probability: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process historical observations and forecast future values.

        Args:
            history: Tensor of shape (steps, n_observed).
                Must contain at least two observations.
            future_steps: Number of future steps to predict.
            ptf_probability: Probability of using a predicted value
                instead of the actual observation during training.

        Returns:
            past_errors: Tensor of shape (steps - 1, n_observed).
            forecast: Tensor of shape (future_steps, n_observed).
        """
        steps, n_observed = history.shape

        assert steps >= 2 and n_observed == self.n_observed
        assert future_steps >= 0
        assert 0.0 <= ptf_probability <= 1.0

        hidden = history.new_zeros(self.n_state - self.n_observed)
        r = torch.cat((history[0], hidden))
        errors = []

        A = self.A * self.mask

        for i in range(1, steps):
            state = self.transition(r, A)
            predicted = state[:n_observed]

            errors.append(predicted - history[i])

            if self.training and ptf_probability > 0:
                mask = (torch.rand(n_observed, device=history.device) < ptf_probability)
                observed = torch.where(mask, predicted, history[i])
            else:
                observed = history[i]

            r = torch.cat((observed, state[n_observed:]))

        forecast = []
        state = r

        for _ in range(future_steps):
            state = self.transition(state, A)
            forecast.append(state[:n_observed])

        out = torch.stack(forecast) if forecast else history.new_empty((0, n_observed))
        return torch.stack(errors), out
