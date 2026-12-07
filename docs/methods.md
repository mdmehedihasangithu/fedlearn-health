# Method notes

Working notes on design decisions. Write down what you tried, what you chose,
and why, including approaches that did not work. These notes become the
methods section of the write-up.

## 1. Data preparation
- Download / generation dates, Synthea version, seed, population size, and
  file checksums:
- UCI: encounters excluded (for example death or hospice discharges) and why:
- Synthea: cutoff date, outcome horizon, how deaths before the cutoff were handled:
- Features used, the agreed category lists for `to_arrays`, and imputation:
- Train/test split inside each site (proportion, seed):

## 2. Site simulation (non-IID data)
- Number of sites:
- Partitions compared (IID, Dirichlet alpha values, by group) and the
  grouping column used:
- `label_skew_summary` table for each partition:

## 3. Local model and training
- Model architecture (layers, sizes) and why it is Opacus-compatible:
- Optimizer, learning rate, batch size, local epochs; how chosen:
- Centralized reference: same model and budget of epochs?

## 4. Federated training (FedAvg with Flower)
- Flower version and API used (strategy, simulation engine):
- Rounds, fraction of clients per round, client sampling seed:
- Check that Flower's aggregation matches `aggregation.weighted_average`:

## 5. Differential privacy (Opacus)
- Opacus version, accountant, delta and how it relates to the site size:
- Target epsilons compared, and the resulting noise multipliers:
- Clipping norm and how it was chosen:
- How privacy loss was accumulated across rounds:

## 6. Communication cost
- Parameter count and bytes per copy:
- Whether actual Flower message sizes were also measured, and the overhead
  compared with raw parameter bytes:

## 7. What did not work
-
