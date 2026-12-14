# fedlearn-health

**Federated clinical risk models across simulated hospitals, and what differential privacy costs in accuracy.**

![tests](https://github.com/mdmehedihasangithu/fedlearn-health/actions/workflows/tests.yml/badge.svg)
License: Apache-2.0 · Status: in development (pre-release)

## Problem

Hospitals that want a shared readmission or risk model usually cannot pool
patient records: privacy law, contracts, and patient trust all stand in the
way. Federated learning trains one model while the data stays at each
hospital; only model parameters travel. Two practical questions remain open
for a health system considering it: how much accuracy is lost compared with
pooling the data, given that hospitals see different patients (non-IID
data), and how much more is lost when differential privacy is added so the
shared parameters reveal little about any single patient.

This tool simulates several hospitals on one machine, trains a clinical risk
model with federated averaging (Flower) with and without differential
privacy (Opacus DP-SGD), and reports accuracy against a centralized model,
accuracy at several privacy budgets (epsilon), and the bytes exchanged per
training round.

It is part of an open-source program on secure, explainable AI for real-time
risk detection in U.S. financial and healthcare information systems, and
builds on:

> Rahman, M. A., Jim, M. M. I., Uzzaman, A., & Hasan, M. M. (2024). Addressing
> privacy and ethical considerations in health information management systems (IMS).
> *International Journal of Health and Medical, 1*(2), 1–13.

## Installation

```bash
git clone https://github.com/mdmehedihasangithu/fedlearn-health.git
cd fedlearn-health
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
pytest
```

Requires Python 3.12 or later. PyTorch, Flower and Opacus are large; the
partitioning, averaging, cost and metric code runs with numpy and pandas
alone, and their tests run without the deep-learning stack.

## Quick start (planned API for v0.1)

```python
from fedlearn_health import data, partition
from fedlearn_health.federated import SiteData, run_federated, train_centralized
from fedlearn_health.training import PrivacyConfig

df = data.load_uci_diabetes("data/diabetic_data.csv")
X, y, names = data.to_arrays(df, numeric=["time_in_hospital", "num_medications",
                                          "number_inpatient", "number_emergency"])

parts = partition.dirichlet_label_partition(y, n_sites=5, alpha=0.5, seed=0)
print(partition.label_skew_summary(y, parts))

sites = []
for k, rows in enumerate(parts):
    cut = int(0.8 * len(rows))
    tr, te = rows[:cut], rows[cut:]
    sites.append(SiteData(f"hospital_{k}", X[tr], y[tr], X[te], y[te]))

central = train_centralized(sites, epochs=10)
fed = run_federated(sites, n_rounds=20, local_epochs=1)
dp = run_federated(sites, n_rounds=20, local_epochs=1,
                   privacy=PrivacyConfig(target_epsilon=4.0, total_epochs=20))

print("centralized AUROC:", central["auroc"])
print("federated AUROC:  ", fed.rounds[-1]["auroc"])
print("federated + DP:   ", dp.rounds[-1]["auroc"], "epsilon", dp.rounds[-1]["epsilon"])
print("bytes per round:  ", fed.rounds[-1]["total_bytes"])
```

## Datasets

Only public or synthetic data is used. Nothing is redistributed in this
repository; see [data/README.md](data/README.md) for download links and
licenses.

| Dataset | Rows | Outcome | Sites |
|---|---|---|---|
| Synthea synthetic patients | You choose (generated) | Inpatient admission within a horizon after a cutoff date | Real simulated organizations in the export (`ORGANIZATION`) |
| UCI Diabetes 130-US Hospitals (1999–2008) | ~101,766 encounters | Readmission within 30 days | No hospital ID in the file; sites simulated by label skew or by grouping a feature |

## Evaluation

| Metric | Why it matters |
|---|---|
| AUROC and accuracy vs. a centralized model | The accuracy cost of keeping data at each hospital |
| AUROC at several privacy budgets (epsilon) | The extra cost of differential privacy |
| Bytes per round (download + upload) | Whether the training fits a hospital network's limits |
| Per-site outcome rates (`label_skew_summary`) | How different the simulated hospitals are |

Every federated result is reported with the partition used (IID, Dirichlet
alpha, or by group), the number of sites, rounds, local epochs, and seed.
The privacy budget is reported as the final epsilon after all rounds, with
its delta.

## Results

No results yet. This table will be filled from `results/` once experiments
are run, with the commit and random seed used for each row.

| Dataset | Partition | Setting | Epsilon | AUROC | Accuracy | Bytes per round |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — |

## Limitations

- All sites run on one machine. Network delay, dropped clients, and
  hospital IT constraints are not modeled; communication cost is counted
  from parameter sizes, not measured on a real network.
- Synthea patients are synthetic and their organizations are simulated; the
  UCI file has no hospital identifier, so its sites are constructed.
- The differential privacy guarantee is record-level within each site. It
  does not cover a patient who appears at several hospitals, and it does not
  protect against every attack (for example a malicious server altering the
  protocol).
- Results on these datasets may not transfer to a specific health system's
  records.

## Responsible use

This is research software, not a clinical decision tool. A model trained
here must not be used to make care decisions. Federated learning reduces
data movement but is not by itself a privacy guarantee; pair it with
de-identification review (see the companion tool `deid-risk-scorer`),
access monitoring (`ehr-access-anomaly`), and a documented evaluation
(`ai-rmf-report`) before any real-world pilot, under the governance of the
participating institutions.

## How to cite

Use the "Cite this repository" button on GitHub, which reads
[CITATION.cff](CITATION.cff). Each release is archived on Zenodo with a DOI.

## License

Apache License 2.0. See [LICENSE](LICENSE).
