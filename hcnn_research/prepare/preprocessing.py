import numpy as np


def split_data(
    data: np.ndarray,
    train_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split the last observations into training and test sets."""
    if train_length <= 0 or horizon <= 0 or train_length + horizon > len(data):
        raise ValueError("Invalid train length or horizon")

    train = data[:train_length]
    test = data[train_length:train_length + horizon]

    return train, test


def normalize_data(
    train: np.ndarray,
    test: np.ndarray,
    scaler,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize data using training statistics."""
    train_norm = scaler.fit_transform(train)
    test_norm = scaler.transform(test)

    return train_norm, test_norm
