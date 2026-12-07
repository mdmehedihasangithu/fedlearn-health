"""Dataset loaders and feature encoding.

Every loader returns a ``pandas.DataFrame`` with one row per patient (or per
encounter, see each loader), the columns ``PATIENT_ID`` and ``LABEL``, and the
dataset's own feature columns. Synthea also provides a real ``SITE`` column
(the organization where the patient was mostly seen); the UCI file has no
hospital identifier, so its sites are simulated with ``partition.py``.

Download instructions are in ``data/README.md``; the files themselves are
never committed.

Milestone: weeks 1-4 (multi-site simulation).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

PATIENT_ID = "patient_id"
LABEL = "label"          # 1 = outcome happened, 0 = it did not (int)
SITE = "site"            # simulated hospital the row belongs to


def load_uci_diabetes(path: str | Path, first_encounter_only: bool = True) -> pd.DataFrame:
    """Load ``diabetic_data.csv`` from the UCI Diabetes 130-US Hospitals dataset.

    - Treat the string ``"?"`` as a missing value (NaN).
    - LABEL = 1 when ``readmitted == "<30"`` (readmitted within 30 days),
      0 for ``">30"`` and ``"NO"``.
    - PATIENT_ID comes from ``patient_nbr``. Keep ``encounter_id``.
    - If ``first_encounter_only``, keep only the row with the smallest
      ``encounter_id`` for each patient, so the same patient cannot appear in
      two simulated hospitals or in both train and test.
    - Drop the ``readmitted`` column (it is the label) and keep every other
      column unchanged. Sort the result by ``encounter_id``.

    Whether to also drop encounters that ended in death or hospice
    (``discharge_disposition_id``), since those patients cannot be
    readmitted, is your decision; record it in docs/methods.md.
    """
    raise NotImplementedError("load_uci_diabetes")


def load_synthea(csv_dir: str | Path, cutoff: str = "2020-01-01",
                 horizon_days: int = 365) -> pd.DataFrame:
    """Build a per-patient risk table from a Synthea CSV export.

    Reads ``patients.csv`` (columns ``Id``, ``BIRTHDATE``, ``DEATHDATE``,
    ``GENDER``, ...) and ``encounters.csv`` (columns ``Id``, ``START``,
    ``PATIENT``, ``ORGANIZATION``, ``ENCOUNTERCLASS``, ...). Parse dates as
    UTC. Only encounters that START on or before ``cutoff`` may be used for
    features; the label looks only after it.

    One row per patient who has at least one encounter on or before
    ``cutoff`` (others are dropped), with columns:

    - PATIENT_ID: the patient ``Id``.
    - SITE: the ``ORGANIZATION`` of the patient's encounters on or before the
      cutoff that occurs most often (ties: the alphabetically first).
    - ``age``: age in years at the cutoff, ``days / 365.25``.
    - ``gender``: the raw ``GENDER`` value.
    - ``n_encounters``: number of encounters on or before the cutoff.
    - ``n_inpatient``: how many of those have ``ENCOUNTERCLASS == "inpatient"``.
    - LABEL: 1 if the patient has an ``"inpatient"`` encounter that STARTs
      after the cutoff and no later than ``cutoff + horizon_days``, else 0.

    Sort by PATIENT_ID. Decide how to treat patients who died before the
    cutoff and document it in docs/methods.md. Add more features as you need
    them, always computed from data on or before the cutoff.
    """
    raise NotImplementedError("load_synthea")


def to_arrays(df: pd.DataFrame, numeric: Sequence[str],
              categorical: Mapping[str, Sequence[str]] | None = None
              ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Turn a table into ``(X, y, feature_names)`` for training.

    - ``X`` is ``float32`` with the ``numeric`` columns first, in the order
      given, followed by one-hot columns for each categorical column.
    - ``categorical`` maps a column name to the agreed list of its categories.
      Every site must use the same list (agreed in advance, like a common
      data model) so all sites produce the same columns. A value that is not
      in the list gets all zeros. One-hot columns are named ``"<col>=<value>"``.
    - ``y`` is ``int64`` from the LABEL column.
    - Raise ``ValueError`` if a numeric column contains NaN; impute first and
      document how in docs/methods.md.
    """
    raise NotImplementedError("to_arrays")
