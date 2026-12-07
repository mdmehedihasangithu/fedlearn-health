import numpy as np
import pytest

from fedlearn_health import aggregation, metrics
from fedlearn_health.training import (PrivacyConfig, build_model, get_parameters,
                                      predict_proba, set_parameters, train_local)


def _separable(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < 0.4).astype(np.int64)
    X = np.column_stack([rng.normal(size=n) + 3 * y, rng.normal(size=n)]).astype(np.float32)
    return X, y


def test_model_outputs_one_probability_per_row():
    pytest.importorskip("torch")
    X, _ = _separable(n=10)
    proba = predict_proba(build_model(n_features=2), X)
    assert proba.shape == (10,)
    assert np.all((proba >= 0) & (proba <= 1))


def test_parameters_round_trip_between_models():
    pytest.importorskip("torch")
    X, _ = _separable(n=10)
    a = build_model(n_features=2, seed=1)
    b = build_model(n_features=2, seed=2)
    set_parameters(b, get_parameters(a))
    np.testing.assert_allclose(predict_proba(a, X), predict_proba(b, X), rtol=1e-6)


def test_same_seed_gives_identical_start():
    pytest.importorskip("torch")
    a = get_parameters(build_model(n_features=3, seed=0))
    b = get_parameters(build_model(n_features=3, seed=0))
    for la, lb in zip(a, b):
        np.testing.assert_array_equal(la, lb)


def test_set_parameters_rejects_wrong_shapes():
    pytest.importorskip("torch")
    model = build_model(n_features=2)
    bad = [np.zeros((1, 1), dtype=np.float32) for _ in get_parameters(model)]
    with pytest.raises(ValueError):
        set_parameters(model, bad)


def test_local_training_learns_separable_data():
    pytest.importorskip("torch")
    X, y = _separable()
    model = build_model(n_features=2, seed=0)
    stats = train_local(model, X, y, epochs=20, lr=0.1, batch_size=32)
    assert stats.n_examples == len(y)
    assert stats.epsilon is None
    assert metrics.accuracy(y, predict_proba(model, X)) > 0.85


def test_fedavg_on_real_model_parameters():
    pytest.importorskip("torch")
    a = get_parameters(build_model(n_features=2, seed=1))
    b = get_parameters(build_model(n_features=2, seed=2))
    avg = aggregation.weighted_average([a, b], [1, 1])
    for la, lb, lavg in zip(a, b, avg):
        np.testing.assert_allclose(lavg, (la + lb) / 2, rtol=1e-6)


def test_dp_training_reports_epsilon_within_budget():
    pytest.importorskip("torch")
    pytest.importorskip("opacus")
    X, y = _separable()
    model = build_model(n_features=2, seed=0)
    cfg = PrivacyConfig(target_epsilon=5.0, target_delta=1e-5, max_grad_norm=1.0, total_epochs=3)
    stats = train_local(model, X, y, epochs=3, lr=0.1, batch_size=32, privacy=cfg)
    assert stats.epsilon is not None
    assert 0.0 < stats.epsilon <= 5.0 + 0.1
