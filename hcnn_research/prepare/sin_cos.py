import numpy as np


def prepare_sin_cos(
    n_points=220,
    dt=0.1,
    amplitude=0.6,
) -> np.ndarray:
    """Generate a two-dimensional periodic time series."""
    t = np.arange(n_points) * dt

    return amplitude * np.column_stack((np.sin(t), np.cos(t))).astype(np.float32)
