import numpy as np
from scipy.integrate import solve_ivp


def lorenz_rhs(t, state, sigma, rho, beta):
    """Compute the derivatives of the Lorenz system."""
    x, y, z = state

    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z

    return dx, dy, dz


def generate_lorenz(
    sigma=10.0,
    rho=28.0,
    beta=8.0 / 3.0,
    initial_state=(0.0, 1.0, 1.05),
    raw_points=12000,
    dt=0.01,
    stride=8,
) -> np.ndarray:
    """Generate a Lorenz time series of shape (steps, 3)."""
    t = np.arange(raw_points) * dt

    solution = solve_ivp(
        lorenz_rhs,
        (t[0], t[-1]),
        initial_state,
        args=(sigma, rho, beta),
        t_eval=t,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution.y.T[::stride].astype(np.float32)
