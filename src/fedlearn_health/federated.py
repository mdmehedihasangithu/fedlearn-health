"""Federated training across simulated hospitals with Flower (flwr).

``HospitalClient`` holds one site's data and follows the method signatures
of ``flwr.client.NumPyClient`` (``get_parameters``, ``fit``, ``evaluate``),
so it can be wrapped for Flower with ``.to_client()`` on a NumPyClient
subclass or adapter. It is a plain class here so the package imports
without flwr; check the Flower version in requirements.txt for the current
client and simulation API before wiring it up.

``run_federated`` runs the whole simulation on one machine. Raw data never
leaves a ``HospitalClient``; only parameters (and summary metrics) do.

Note: Flower's simulation engine needs the ``flwr[simulation]`` extra (Ray).
If you use it, add the extra to requirements.txt and pyproject.toml.

Milestone: weeks 5-8 (federated training), DP in weeks 9-12.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .training import PrivacyConfig


@dataclass
class SiteData:
    """One simulated hospital's data, already split into train and test."""

    site_id: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


@dataclass
class FederatedResult:
    """Output of ``run_federated``.

    ``rounds`` has one dict per round with at least the keys ``round``
    (1-based), ``accuracy`` and ``auroc`` (test metrics of the global model,
    pooled over all sites' test rows), ``total_bytes`` (from
    ``aggregation.round_cost``) and ``epsilon`` (largest epsilon spent by any
    site so far, or None without DP).
    """

    rounds: list[dict[str, Any]] = field(default_factory=list)
    final_parameters: list[np.ndarray] | None = None


class HospitalClient:
    """One site in the federation.

    Parameters
    ----------
    site : SiteData
    local_epochs : int
        Epochs of local training per round.
    privacy : PrivacyConfig or None
        If given, local training uses DP-SGD and the client keeps its Opacus
        accountant across rounds.
    """

    def __init__(self, site: SiteData, local_epochs: int = 1, lr: float = 0.05,
                 batch_size: int = 64, privacy: PrivacyConfig | None = None,
                 seed: int = 0) -> None:
        self.site = site
        self.local_epochs = local_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.privacy = privacy
        self.seed = seed
        self.model_ = None
        self.privacy_state_ = None

    def get_parameters(self, config: dict) -> list[np.ndarray]:
        """Current local parameters (build the model on first call with
        ``training.build_model`` and the shared seed)."""
        raise NotImplementedError("HospitalClient.get_parameters")

    def fit(self, parameters: list[np.ndarray], config: dict
            ) -> tuple[list[np.ndarray], int, dict]:
        """Load the global ``parameters``, train locally on this site's
        training rows, and return ``(new_parameters, n_train_rows, metrics)``
        where ``metrics`` has ``"loss"`` and, with DP, ``"epsilon"``."""
        raise NotImplementedError("HospitalClient.fit")

    def evaluate(self, parameters: list[np.ndarray], config: dict
                 ) -> tuple[float, int, dict]:
        """Load ``parameters`` and return ``(loss, n_test_rows, metrics)`` on
        this site's test rows, with ``"accuracy"`` in ``metrics``."""
        raise NotImplementedError("HospitalClient.evaluate")


def run_federated(sites: list[SiteData], n_rounds: int = 10, fraction_fit: float = 1.0,
                  local_epochs: int = 1, privacy: PrivacyConfig | None = None,
                  seed: int = 0) -> FederatedResult:
    """Run FedAvg for ``n_rounds`` rounds over ``sites``.

    Each round: sample ``ceil(fraction_fit * len(sites))`` clients with
    ``numpy.random.default_rng(seed)``, send them the global parameters, call
    ``fit``, aggregate with ``aggregation.weighted_average`` weighted by each
    client's number of training rows, record ``aggregation.round_cost`` for
    the clients that took part, and evaluate the new global model on the
    pooled test rows of all sites.

    Use Flower's strategy/simulation machinery (``flwr.server.strategy.FedAvg``)
    for the main experiments. Whatever engine you use, the aggregation must
    give the same result as ``aggregation.weighted_average``.
    """
    raise NotImplementedError("run_federated")


def train_centralized(sites: list[SiteData], epochs: int = 10,
                      privacy: PrivacyConfig | None = None, seed: int = 0) -> dict[str, float]:
    """Reference model: pool every site's training rows, train one model with
    ``training.train_local`` for ``epochs`` epochs, and return
    ``{"accuracy": ..., "auroc": ...}`` on the pooled test rows. Only
    possible in simulation; it is the ceiling the federated model is
    compared against."""
    raise NotImplementedError("train_centralized")
