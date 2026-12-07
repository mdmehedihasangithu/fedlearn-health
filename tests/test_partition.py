import numpy as np
import pytest

from fedlearn_health import partition


def _assert_exact_cover(parts, n_rows):
    combined = np.concatenate([np.asarray(p, dtype=int) for p in parts])
    assert len(combined) == n_rows
    assert sorted(combined.tolist()) == list(range(n_rows))


def _labels(n=1000, positives=300, seed=0):
    y = np.zeros(n, dtype=int)
    y[:positives] = 1
    return np.random.default_rng(seed).permutation(y)


def test_iid_partition_covers_every_row_once():
    parts = partition.iid_partition(103, n_sites=4, seed=0)
    assert len(parts) == 4
    _assert_exact_cover(parts, 103)
    sizes = sorted(len(p) for p in parts)
    assert sizes == [25, 26, 26, 26]


def test_iid_partition_is_reproducible():
    a = partition.iid_partition(50, n_sites=3, seed=7)
    b = partition.iid_partition(50, n_sites=3, seed=7)
    for pa, pb in zip(a, b):
        np.testing.assert_array_equal(pa, pb)


def test_iid_partition_rejects_bad_site_count():
    with pytest.raises(ValueError):
        partition.iid_partition(3, n_sites=5)


def test_dirichlet_partition_covers_every_row_once():
    y = _labels()
    parts = partition.dirichlet_label_partition(y, n_sites=5, alpha=0.5, seed=0)
    assert len(parts) == 5
    _assert_exact_cover(parts, len(y))


def test_dirichlet_partition_is_reproducible():
    y = _labels()
    a = partition.dirichlet_label_partition(y, n_sites=4, alpha=0.3, seed=3)
    b = partition.dirichlet_label_partition(y, n_sites=4, alpha=0.3, seed=3)
    for pa, pb in zip(a, b):
        np.testing.assert_array_equal(pa, pb)


def test_large_alpha_gives_near_global_rate():
    y = _labels()  # global positive rate 0.3
    parts = partition.dirichlet_label_partition(y, n_sites=4, alpha=1e4, seed=0)
    for p in parts:
        assert len(p) > 0
        assert abs(y[p].mean() - 0.3) < 0.05


def test_small_alpha_gives_skewed_sites():
    # Averaged over seeds so the test does not depend on one random draw.
    y = _labels()
    spreads = []
    for seed in range(20):
        parts = partition.dirichlet_label_partition(y, n_sites=4, alpha=0.05, seed=seed)
        rates = [y[p].mean() for p in parts if len(p) > 0]
        spreads.append(max(rates) - min(rates))
    assert np.mean(spreads) > 0.3


def test_dirichlet_min_size_is_respected():
    y = _labels()
    parts = partition.dirichlet_label_partition(y, n_sites=4, alpha=1.0, seed=0, min_size=20)
    assert min(len(p) for p in parts) >= 20


def test_group_partition_keeps_groups_together():
    # Group sizes: A=5, B=3, C=2, D=2. Largest first to the emptiest site:
    # A->site0 (5), B->site1 (3), C->site1 (5), D->site0 (tie, lowest index).
    groups = ["A"] * 5 + ["B"] * 3 + ["C"] * 2 + ["D"] * 2
    parts = partition.group_partition(groups, n_sites=2)
    np.testing.assert_array_equal(parts[0], [0, 1, 2, 3, 4, 10, 11])
    np.testing.assert_array_equal(parts[1], [5, 6, 7, 8, 9])


def test_group_partition_needs_enough_groups():
    with pytest.raises(ValueError):
        partition.group_partition(["A", "A", "B"], n_sites=3)


def test_label_skew_summary():
    y = np.array([1, 0, 0, 1, 1, 0])
    parts = [np.array([0, 1]), np.array([2, 3, 4, 5]), np.array([], dtype=int)]
    table = partition.label_skew_summary(y, parts)
    assert list(table["site"]) == [0, 1, 2]
    assert list(table["n_rows"]) == [2, 4, 0]
    assert list(table["n_positive"]) == [1, 2, 0]
    assert table["positive_rate"].iloc[0] == pytest.approx(0.5)
    assert table["positive_rate"].iloc[1] == pytest.approx(0.5)
    assert np.isnan(table["positive_rate"].iloc[2])
