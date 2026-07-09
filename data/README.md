This directory is intentionally not populated with raw datasets.

Download the public benchmark files from their original sources and place them
under this directory before running the experiments:

```text
data/
├── adult/adult.data
├── compas/compas-scores-two-years.csv
├── german/german.data
└── bank/
    ├── bank.csv
    └── bank-full.csv
```

Sources:

- Adult, German Credit, and Bank Marketing: UCI Machine Learning Repository.
- COMPAS two-year recidivism data: ProPublica.

The experiment scripts read from this relative `data/` directory by default.
