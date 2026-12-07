import numpy as np
import pytest

from fedlearn_health import partition
from fedlearn_health.federated import HospitalClient, SiteData, run_federated


def _sites(n=900, n_sites=3, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < 0.4).astype(np.int64)
    X = np.column_stack([rng.normal(size=n) + 3 * y, rng.normal(size=n)]).astype(np.float32)
    sites = []
    for k, rows in enumerate(partition.iid_partition(n, n_sites, seed=seed)):
        cut = int(0.8 * len(rows))
        tr, te = rows[:cut], rows[cut:]
        sites.append(SiteData(f"site{k}", X[tr], y[tr], X[te], y[te]))
    return sites


def test_client_fit_returns_parameters_and_count():
    pytest.importorskip("torch")
    site = _sites()[0]
    client = HospitalClient(site, local_epochs=1)
    start = client.get_parameters({})
    new_params, n, fit_metrics = client.fit(start, {})
    assert n == len(site.y_train)
    assert len(new_params) == len(start)
    assert "loss" in fit_metrics
    loss, n_test, eval_metrics = client.evaluate(new_params, {})
    assert n_test == len(site.y_test)
    assert 0.0 <= eval_metrics["accuracy"] <= 1.0


def test_federated_run_learns_and_counts_bytes():
    pytest.importorskip("torch")
    pytest.importorskip("flwr")
    result = run_federated(_sites(), n_rounds=5, local_epochs=2, seed=0)
    assert [r["round"] for r in result.rounds] == [1, 2, 3, 4, 5]
    assert all(r["total_bytes"] > 0 for r in result.rounds)
    assert result.rounds[-1]["accuracy"] > 0.8
    assert result.rounds[-1]["epsilon"] is None
