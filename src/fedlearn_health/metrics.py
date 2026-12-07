"""Evaluation metrics named in the project plan.

- Accuracy and ROC AUC of the federated model, compared with a centralized
  model trained on the pooled data (the upper reference).
- The utility cost of privacy: how much the metric drops at each privacy
  budget (epsilon) relative to the non-private model.

Communication cost per round is in ``aggregation.round_cost``.

All functions are numpy/pandas only.

Milestones: weeks 5-8 (accuracy, AUC) and 9-12 (privacy-utility table).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def accuracy(y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5) -> float:
    """Fraction of rows where ``int(y_prob >= threshold)`` equals ``y_true``."""
    raise NotImplementedError("accuracy")


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve: the probability that a random positive row
    scores higher than a random negative row, counting ties as one half.
    Raise ``ValueError`` if ``y_true`` contains only one class.
    Implement with numpy (ranks), not scikit-learn, so it has no extra
    dependency."""
    raise NotImplementedError("roc_auc")


def privacy_utility_table(metric_by_epsilon: Mapping[float, float],
                          non_private: float) -> pd.DataFrame:
    """Tabulate the cost of privacy.

    ``metric_by_epsilon`` maps a privacy budget epsilon (use ``float("inf")``
    for no noise) to the test metric reached with it. Return a DataFrame
    sorted by epsilon ascending with columns ``epsilon``, ``metric`` and
    ``drop`` (``non_private - metric``).
    """
    raise NotImplementedError("privacy_utility_table")


def _as_arrays(*xs) -> list[np.ndarray]:
    """Helper: convert inputs to 1-D numpy arrays of equal length."""
    arrays = [np.asarray(x).ravel() for x in xs]
    if len({len(a) for a in arrays}) > 1:
        raise ValueError("inputs must have the same length")
    return arrays
