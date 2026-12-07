import math

import pytest

from fedlearn_health import metrics


def test_accuracy_uses_threshold():
    # predictions at 0.5: [1, 0, 1, 1] -> 3 of 4 correct
    assert metrics.accuracy([1, 0, 1, 0], [0.9, 0.4, 0.5, 0.6]) == pytest.approx(0.75)


def test_roc_auc_simple():
    # 3 of the 4 positive/negative pairs are ordered correctly
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_roc_auc_counts_ties_as_half():
    # pairs: (0.5 vs 0.5) = 0.5, (0.5 vs 0.2) = 1, (0.9 vs 0.5) = 1, (0.9 vs 0.2) = 1
    assert metrics.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.2, 0.9]) == pytest.approx(0.875)


def test_roc_auc_perfect_ranking():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_roc_auc_needs_both_classes():
    with pytest.raises(ValueError):
        metrics.roc_auc([1, 1, 1], [0.2, 0.5, 0.9])


def test_privacy_utility_table():
    table = metrics.privacy_utility_table({8.0: 0.78, 1.0: 0.70, math.inf: 0.80}, non_private=0.82)
    assert list(table.columns) == ["epsilon", "metric", "drop"]
    assert list(table["epsilon"]) == [1.0, 8.0, math.inf]
    assert table["drop"].tolist() == pytest.approx([0.12, 0.04, 0.02])


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        metrics._as_arrays([1, 2], [1, 2, 3])
