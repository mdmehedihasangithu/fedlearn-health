import numpy as np
import pytest

from fedlearn_health import aggregation


def _two_clients(dtype=np.float64):
    a = [np.array([1.0, 2.0], dtype=dtype), np.zeros((2, 2), dtype=dtype)]
    b = [np.array([3.0, 6.0], dtype=dtype), np.array([[4.0, 4.0], [8.0, 8.0]], dtype=dtype)]
    return a, b


def test_weighted_average_by_example_count():
    a, b = _two_clients()
    # weights 1 and 3: layer 0 = (1*[1,2] + 3*[3,6]) / 4 = [2.5, 5.0]
    #                  layer 1 = (1*0 + 3*[[4,4],[8,8]]) / 4 = [[3,3],[6,6]]
    out = aggregation.weighted_average([a, b], [1, 3])
    np.testing.assert_allclose(out[0], [2.5, 5.0])
    np.testing.assert_allclose(out[1], [[3.0, 3.0], [6.0, 6.0]])


def test_equal_weights_give_plain_mean():
    a, b = _two_clients()
    out = aggregation.weighted_average([a, b], [10, 10])
    np.testing.assert_allclose(out[0], [2.0, 4.0])
    np.testing.assert_allclose(out[1], [[2.0, 2.0], [4.0, 4.0]])


def test_weighted_average_keeps_dtype():
    a, b = _two_clients(np.float32)
    out = aggregation.weighted_average([a, b], [1, 1])
    assert all(layer.dtype == np.float32 for layer in out)


@pytest.mark.parametrize("weights", [[0, 0], [1, -1], [1]])
def test_weighted_average_rejects_bad_weights(weights):
    a, b = _two_clients()
    with pytest.raises(ValueError):
        aggregation.weighted_average([a, b], weights)


def test_weighted_average_rejects_shape_mismatch():
    a, b = _two_clients()
    b[1] = np.zeros((3, 2))
    with pytest.raises(ValueError):
        aggregation.weighted_average([a, b], [1, 1])


def test_weighted_average_rejects_no_clients():
    with pytest.raises(ValueError):
        aggregation.weighted_average([], [])


def test_payload_bytes():
    params = [np.zeros((3, 4), dtype=np.float32), np.zeros(4, dtype=np.float32)]
    # (12 + 4) values * 4 bytes
    assert aggregation.payload_bytes(params) == 64


def test_round_cost():
    params = [np.zeros((3, 4), dtype=np.float32), np.zeros(4, dtype=np.float32)]
    cost = aggregation.round_cost(params, n_clients=5)
    assert cost == {"download_bytes": 320, "upload_bytes": 320, "total_bytes": 640}
