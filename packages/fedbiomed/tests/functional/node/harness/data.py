"""Small CSV datasets whose statistics the tests know exactly."""

import numpy as np
import pandas as pd

# Columns of `write_regression_csv`
FEATURES = ["x1", "x2"]
TARGET = "y"


def write_regression_csv(path: str, rows: int = 40, seed: int = 0) -> pd.DataFrame:
    """Writes a CSV with two features and a linear target.

    Args:
        path: File to write.
        rows: Number of rows.
        seed: Seed of the random features.

    Returns:
        The data written, as ground truth.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=rows).round(4),
            "x2": rng.normal(size=rows).round(4),
        }
    )
    frame[TARGET] = (2.0 * frame["x1"] - frame["x2"] + 0.5).round(4)
    frame.to_csv(path, index=False)
    return frame


def write_fedcombat_csv(path: str, rows: int = 30, seed: int = 0) -> pd.DataFrame:
    """Writes a CSV with covariates and phenotypes, as FedComBat expects.

    Args:
        path: File to write.
        rows: Number of rows.
        seed: Seed of the random values.

    Returns:
        The data written, as ground truth.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "AGE": rng.integers(50, 90, size=rows).astype(float),
            "SEX": rng.integers(0, 2, size=rows).astype(float),
            "SCORE": rng.normal(10.0, 2.0, size=rows).round(4),
        }
    )
    frame.to_csv(path, index=False)
    return frame
