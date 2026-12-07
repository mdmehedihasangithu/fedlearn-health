# Data

Datasets are **not** stored in this repository. Download or generate them
into this folder; `.gitignore` keeps everything here except this file out
of git. Check each dataset's license before use and do not re-upload the
files anywhere.

| Dataset | Official source | File(s) to place here | License / terms |
|---|---|---|---|
| Synthea synthetic patients (CSV export) | https://github.com/synthetichealth/synthea | `synthea/csv/patients.csv`, `synthea/csv/encounters.csv` (plus any other tables you use) | Synthea is Apache-2.0; the records are synthetic |
| UCI Diabetes 130-US Hospitals for Years 1999–2008 | https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 | `diabetic_data.csv`, `IDs_mapping.csv` | CC BY 4.0 |

Confirm the license shown on each source page at download time and record
the date you downloaded (or generated) each file in `docs/methods.md`.

## Generating Synthea data

Synthea is a Java program; follow the build instructions in its repository.
Turn on the CSV exporter and fix the seed so the population can be
regenerated exactly:

```bash
git clone https://github.com/synthetichealth/synthea.git
cd synthea
./run_synthea -s 42 -p 10000 --exporter.csv.export=true Massachusetts
# copy output/csv/ to <this repo>/data/synthea/csv/
```

Record the Synthea version (commit), seed, population size, and state in
`docs/methods.md`.

## Downloading the UCI dataset

Download the zip from the UCI page above and extract `diabetic_data.csv`
and `IDs_mapping.csv` into this folder. The file has no hospital
identifier, so sites for this dataset are simulated with
`fedlearn_health.partition`.
