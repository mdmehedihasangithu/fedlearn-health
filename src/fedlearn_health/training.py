"""Local model training with PyTorch, optionally with differential privacy
(DP-SGD through Opacus).

The same functions are used three ways:

1. Centralized reference: train on all sites' data pooled together (only
   possible in simulation; it is the accuracy ceiling).
2. Federated: each site calls ``train_local`` on its own data every round.
3. Federated + DP: ``train_local`` with a ``PrivacyConfig``.

torch and opacus are imported inside the functions, so the rest of the
package works without them.

Privacy accounting note: a site's data is used in every round, so its
privacy loss adds up across rounds. Keep one Opacus accountant per site for
the whole run (pass the same ``PrivacyState`` back in each round) and
report the final epsilon, not the per-round value. The guarantee is
record-level (one patient row at one site), not for a patient who appears
at several sites.

Milestones: weeks 5-8 (training) and 9-12 (differential privacy).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PrivacyConfig:
    """Settings for DP-SGD.

    Give ``target_epsilon`` (and let Opacus choose the noise multiplier for
    the planned number of epochs across all rounds) or give
    ``noise_multiplier`` directly; not both.
    """

    target_epsilon: float | None = None
    target_delta: float = 1e-5
    max_grad_norm: float = 1.0
    noise_multiplier: float | None = None
    total_epochs: int = 1     # local epochs per round x number of rounds


@dataclass
class TrainStats:
    """What ``train_local`` reports back."""

    loss: float               # mean training loss over the last epoch
    n_examples: int
    epsilon: float | None = None   # privacy spent so far (None without DP)


def build_model(n_features: int, hidden: Sequence[int] = (32,), seed: int = 0):
    """Return a ``torch.nn.Module`` mapping ``(n, n_features)`` float32 input
    to ``(n,)`` logits: a small MLP with ReLU, or logistic regression when
    ``hidden`` is empty. Seed with ``torch.manual_seed(seed)`` before
    creating layers, so every site can start from identical weights.
    Use only layers Opacus supports (``nn.Linear`` is fine; avoid BatchNorm).
    """
    raise NotImplementedError("build_model")


def get_parameters(model) -> list[np.ndarray]:
    """Model parameters as numpy arrays in ``state_dict`` order (copies, on
    CPU). If the model is wrapped by Opacus (``GradSampleModule``), return
    the parameters of the inner module so the keys and order match an
    unwrapped model."""
    raise NotImplementedError("get_parameters")


def set_parameters(model, params: Sequence[np.ndarray]) -> None:
    """Load ``params`` (as returned by ``get_parameters``) into ``model``.
    Raise ``ValueError`` if the number of arrays or any shape does not match."""
    raise NotImplementedError("set_parameters")


def train_local(model, X: np.ndarray, y: np.ndarray, epochs: int = 1, lr: float = 0.05,
                batch_size: int = 64, privacy: PrivacyConfig | None = None,
                privacy_state: Any = None, seed: int = 0) -> TrainStats:
    """Train ``model`` in place with SGD and binary cross-entropy on logits.

    Without ``privacy``: ordinary mini-batch SGD.
    With ``privacy``: call ``make_private`` (or reuse ``privacy_state`` from
    an earlier round so the accountant keeps adding up), train, and return
    the epsilon spent so far at ``privacy.target_delta``.
    """
    raise NotImplementedError("train_local")


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """Return a 1-D numpy array of probabilities (sigmoid of the logits),
    computed in ``eval`` mode without gradients."""
    raise NotImplementedError("predict_proba")


def make_private(model, optimizer, data_loader, privacy: PrivacyConfig):
    """Wrap model, optimizer and data loader with ``opacus.PrivacyEngine``.

    Use ``make_private_with_epsilon`` when ``privacy.target_epsilon`` is set
    (with ``epochs=privacy.total_epochs``), otherwise ``make_private`` with
    ``privacy.noise_multiplier``. Return
    ``(model, optimizer, data_loader, privacy_engine)``. Import opacus here.
    """
    raise NotImplementedError("make_private")
