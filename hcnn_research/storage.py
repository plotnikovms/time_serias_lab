import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


RUNS_DIR = Path(__file__).parent / "results" / "runs"


def save_run(
    *,
    experiment,
    model,
    seed,
    dataset,
    model_params,
    training_params,
    metrics,
    arrays=None,
    timings=None,
):
    """Save experiment results."""
    run_id = uuid4().hex
    path = RUNS_DIR / run_id

    metadata = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "model": model,
        "seed": seed,
        "dataset": dataset,
        "model_params": model_params,
        "training_params": training_params,
        "metrics": metrics,
        "timings": timings,
    }

    payload = json.dumps(metadata, indent=4, ensure_ascii=False)

    path.mkdir(parents=True)

    if arrays is not None:
        np.savez_compressed(path / "arrays.npz", **arrays)

    (path / "run.json").write_text(payload, encoding="utf-8")

    return run_id


def load_run(run_id):
    """Load run metadata."""
    path = RUNS_DIR / run_id / "run.json"

    return json.loads(path.read_text(encoding="utf-8"))


def load_arrays(run_id):
    """Load run arrays."""
    path = RUNS_DIR / run_id / "arrays.npz"

    if not path.exists():
        return {}

    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def list_runs():
    """Return a table of all runs."""
    runs = [load_run(path.parent.name) for path in RUNS_DIR.glob("*/run.json")]

    return pd.json_normalize(runs)
