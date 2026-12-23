"""Small helper functions."""

import numpy as np


def to_scorer_format(pred):
    """Convert our output (cluster numbers) to the format of score_validation (scene = clusterN / outliers)."""
    out = pred.copy()
    out["scene"] = out["cluster"].map(lambda c: "outliers" if c < 0 else f"cluster{c}")
    out["R"] = [R if c >= 0 else np.eye(3) for R, c in zip(out["R"], out["cluster"])]
    out["t"] = [t if c >= 0 else np.zeros(3) for t, c in zip(out["t"], out["cluster"])]
    return out[["image", "scene", "R", "t"]]
