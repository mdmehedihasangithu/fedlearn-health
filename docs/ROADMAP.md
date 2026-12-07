# Roadmap to v0.1

Project D, tool D1. Work begins **December 2026**. Every function below
currently raises `NotImplementedError`, and its tests are skipped until you
implement it; once implemented, the tests run and must pass.

## Before you start
- [x] GitHub repository created and this starter kit pushed as the first
      commit.
- [ ] Add your ORCID iD to CITATION.cff.
- [ ] Create a virtual environment, install `requirements.txt`, and confirm
      `pytest` runs. If pip reports a version conflict, adjust the pins and
      note the change in CHANGELOG.md.
- [ ] Connect the repository to Zenodo (zenodo.org → GitHub → enable this
      repo) so each GitHub release gets a DOI.

## Weeks 1–4: multi-site simulation
- [ ] `data.load_uci_diabetes`, `data.load_synthea`
- [ ] `data.to_arrays`
- [ ] `partition.iid_partition`, `partition.dirichlet_label_partition`,
      `partition.group_partition`
- [ ] `partition.label_skew_summary`
- [ ] `metrics.accuracy`, `metrics.roc_auc`
- [ ] Notebook `01_site_simulation.ipynb`; per-site outcome-rate tables saved
      to `results/`

## Weeks 5–8: federated training
- [ ] `training.build_model`, `training.get_parameters`,
      `training.set_parameters`, `training.train_local` (without privacy),
      `training.predict_proba`
- [ ] `aggregation.weighted_average`, `aggregation.payload_bytes`,
      `aggregation.round_cost`
- [ ] `federated.HospitalClient` (`get_parameters`, `fit`, `evaluate`)
- [ ] `federated.run_federated` with Flower, and `federated.train_centralized`
- [ ] Notebook `02_federated_vs_centralized.ipynb`; accuracy and bytes-per-round
      tables saved to `results/`

## Weeks 9–12: differential privacy, release
- [ ] `training.make_private`, and `training.train_local` with a
      `PrivacyConfig` (accountant kept across rounds)
- [ ] `metrics.privacy_utility_table`
- [ ] Notebook `03_privacy_budget.ipynb`; accuracy at each epsilon saved to
      `results/`
- [ ] Fill the Results table in README.md from `results/`
- [ ] Complete `docs/methods.md`, including what did not work
- [ ] Update CHANGELOG.md, set `version` in pyproject.toml and CITATION.cff
      to 0.1.0, and publish GitHub release `v0.1.0` (Zenodo mints the DOI)
- [ ] Add the DOI to CITATION.cff and README.md
- [ ] Short methods write-up or preprint that cites the repository and DOI

## Ground rules
- Commit your own work as you go; never backdate commits or releases.
- Public or synthetic data only; never commit data files.
- Report results honestly, including limitations and negative results.
