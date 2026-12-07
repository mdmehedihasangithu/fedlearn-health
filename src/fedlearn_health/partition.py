"""Split one dataset into simulated hospitals ("sites").

Real hospitals do not see identical patients: case mix, outcome rates and
coding habits differ from site to site (non-IID data). Federated learning
results depend heavily on how different the sites are, so the simulation
must control that difference explicitly:

- ``iid_partition``: random, equal-sized sites (the easy, unrealistic case).
- ``dirichlet_label_partition``: label skew; each site gets a different
  outcome rate, controlled by ``alpha`` (small alpha = very different sites).
- ``group_partition``: feature skew; whole groups (for example a Synthea
  organization, or a UCI ``admission_source_id``) are kept together.

Every function returns a list with one ``numpy`` array of row positions per
site. Together the arrays must contain every row exactly once. Everything
here is numpy-only so it can be tested without torch.

Milestone: weeks 1-4 (multi-site simulation).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def iid_partition(n_rows: int, n_sites: int, seed: int = 0) -> list[np.ndarray]:
    """Shuffle row positions ``0 .. n_rows-1`` with
    ``numpy.random.default_rng(seed)`` and deal them into ``n_sites`` parts
    whose sizes differ by at most one. Sort the positions inside each part.
    Raise ``ValueError`` if ``n_sites < 1`` or ``n_sites > n_rows``.
    """
    raise NotImplementedError("iid_partition")


def dirichlet_label_partition(labels: Sequence[int], n_sites: int, alpha: float,
                              seed: int = 0, min_size: int = 0,
                              max_tries: int = 100) -> list[np.ndarray]:
    """Label-skewed partition (the scheme of Hsu, Qi & Brown, 2019).

    For each class ``c`` separately: draw site proportions
    ``p_c ~ Dirichlet(alpha * ones(n_sites))``, shuffle the row positions of
    class ``c``, and cut them into ``n_sites`` consecutive pieces with sizes
    proportional to ``p_c``. Site ``k`` receives piece ``k`` of every class.

    - Use one ``numpy.random.default_rng(seed)`` for all draws, so the same
      seed gives the same partition.
    - Large ``alpha`` (for example 1000) gives nearly the global outcome rate
      at every site; small ``alpha`` (for example 0.1) concentrates each
      class at a few sites.
    - If ``min_size > 0``, redraw the whole partition until every site has
      at least ``min_size`` rows; raise ``RuntimeError`` after ``max_tries``.
    - Sort the positions inside each part.
    """
    raise NotImplementedError("dirichlet_label_partition")


def group_partition(groups: Sequence, n_sites: int) -> list[np.ndarray]:
    """Feature-skewed partition that never splits a group across sites.

    Sort the distinct group values by size (number of rows), largest first,
    breaking ties by the group value in ascending order. Assign each group in
    that order to the site that currently has the fewest rows (ties: the
    lowest site index). Return the row positions of each site, sorted.

    Raise ``ValueError`` if there are fewer distinct groups than sites.
    """
    raise NotImplementedError("group_partition")


def label_skew_summary(labels: Sequence[int], parts: Sequence[np.ndarray]) -> pd.DataFrame:
    """One row per site, in order, with columns ``site`` (0, 1, ...),
    ``n_rows``, ``n_positive`` and ``positive_rate`` (NaN for an empty site).
    Report this table for every partition used in an experiment.
    """
    raise NotImplementedError("label_skew_summary")
