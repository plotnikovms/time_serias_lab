import numpy as np
import pandas as pd


def prepare_gold(
    path,
    n_points=None,
    start=0,
    features=("Open", "High", "Low", "Close", "Volume"),
) -> np.ndarray:
    """Load gold futures data in chronological order."""
    df = pd.read_csv(
        path,
        header=None,
        names=["Date", "Time", "Open", "High", "Low", "Close", "Volume"],
    )

    df = df.dropna(how="all").sort_values(["Date", "Time"])

    end = None if n_points is None else start + n_points
    df = df.iloc[start:end].copy()

    df["Volume"] = np.log1p(df["Volume"])

    return df[list(features)].to_numpy(dtype=np.float32)
