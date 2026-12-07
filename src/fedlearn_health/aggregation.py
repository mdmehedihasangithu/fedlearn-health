"""Server-side aggregation (FedAvg) and communication-cost accounting.

Model parameters travel between server and sites as a list of numpy arrays,
one per layer tensor, in a fixed order (the order of the model's
``state_dict``). Keeping this module numpy-only means the averaging and the
cost accounting can be tested without torch or Flower.

Communication cost is counted as raw parameter bytes (``ndarray.nbytes``).
That is a lower bound: Flower adds serialization headers and gRPC framing.
State this in docs/methods.md, and if you also measure actual message sizes,
report both.

Milestones: weeks 5-8 (federated training).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def weighted_average(client_params: Sequence[Sequence[np.ndarray]],
                     weights: Sequence[float]) -> list[np.ndarray]:
    """FedAvg (McMahan et al., 2017): layer-by-layer weighted mean.

    ``client_params[i][j]`` is layer ``j`` of client ``i``; ``weights[i]`` is
    usually client ``i``'s number of training examples. For each layer ``j``
    return ``sum_i weights[i] * client_params[i][j] / sum_i weights[i]``.

    - Compute in float64, then cast each layer back to the dtype of the
      first client's layer.
    - Raise ``ValueError`` if there are no clients, if ``weights`` has a
      different length from ``client_params``, if any weight is negative,
      if the weights sum to zero, or if clients disagree on the number of
      layers or on any layer's shape.
    """
    raise NotImplementedError("weighted_average")


def payload_bytes(params: Sequence[np.ndarray]) -> int:
    """Total size of one copy of the parameters: the sum of ``a.nbytes``."""
    raise NotImplementedError("payload_bytes")


def round_cost(params: Sequence[np.ndarray], n_clients: int) -> dict[str, int]:
    """Bytes moved in one FedAvg round with ``n_clients`` participating.

    The server sends the global parameters to each participating client
    (download) and each client sends its updated parameters back (upload).
    Return ``{"download_bytes": ..., "upload_bytes": ..., "total_bytes": ...}``
    where download = upload = ``n_clients * payload_bytes(params)``.
    """
    raise NotImplementedError("round_cost")
