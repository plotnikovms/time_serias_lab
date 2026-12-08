import math
from torch.nn import functional as F


def log_cosh(errors):
    """Stable mean log(cosh(error))."""
    return (F.softplus(2.0 * errors) - errors - math.log(2.0)).mean()


def mse(errors):
    return errors.square().mean()


def rmse(errors):
    return mse(errors).sqrt()


def mae(errors):
    return errors.abs().mean()
