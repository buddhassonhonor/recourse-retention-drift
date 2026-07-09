# Recourse-Retention Weighted Regularization

**Paper:** *Preserving Actionable Recourse under Concept Drift via Recourse-Retention Weighted Regularization*  
**Venue:** Knowledge-Based Systems (under submission)  
**Artifact repo:** https://github.com/buddhassonhonor/recourse-retention-drift

---

## Overview

This repository contains the complete experiment code, data-loading utilities, and analysis scripts to reproduce all results in the paper.
The method appends previously issued counterfactual (CF) points as **weighted positive pseudo-samples** during batch decision-tree retraining, causing CART to prefer split thresholds that keep cached CFs in the positive-class region.

---

## Repository Layout

```
recourse-retention-drift/
├── src/harnesses/
│   ├── sci_experiment_harness.py      # Original MVE harness (Phase 1)
│   └── sci_experiment_harness_v2.py   # Phase 2: OneHotEnc + CF variants + 10 seeds
├── scripts/
│   ├── analyze_phase2.py              # Aggregate results with 95% CI
│   ├── run_reviewer_experiments.py    # Reviewer-motivated robustness checks
│   ├── reproduce_phase2.ps1           # One-click reproduce (PowerShell)
│   ├── gen_figures.py                 # Generate Pareto and sensitivity figures
│   └── analyze_results.py            # Legacy Phase 1 analysis
├── data/
│   └── README.md                       # Public data-source and placement notes
├── figures/                            # Generated manuscript figures
├── runs/phase2_full/                  # Experiment outputs (generated)
│   ├── metrics_phase2.jsonl           # Raw per-seed results
│   ├── summary_main.csv               # Main W=5, rho=0.3 table
│   ├── summary_robust.csv             # Simple vs centroid CF table
│   ├── summary_multidrift.csv         # Single vs multi-feature drift table
│   └── stats_tests.csv                # Paired sign-flip randomization tests
├── runs/reviewer/                      # Baseline disentangling and stress tests
├── runs/diverse_cf/                    # Diversity/actionability CF results
├── runs/temporal/                      # Bank Marketing temporal diagnostics
└── requirements.txt                   # Python dependencies
```

---

## Reproducing Results

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare datasets

Place datasets under `data/` with the following structure:

```
data/
├── adult/adult.data
├── compas/compas-scores-two-years.csv
├── german/german.data
└── bank/
    ├── bank.csv
    └── bank-full.csv
```

Adult, German Credit, and Bank Marketing are publicly available from the UCI
Machine Learning Repository. COMPAS is available from ProPublica's COMPAS
two-year recidivism release. Raw datasets are not redistributed in this artifact.

### 3. Run experiments (10 seeds, 4 datasets)

```powershell
.\scripts\reproduce_phase2.ps1
```

Or manually:

```bash
python src/harnesses/sci_experiment_harness_v2.py --run-dir runs/phase2_full --datasets adult,compas,german,bank --seeds 42,43,44,45,46,47,48,49,50,51 --drift-ratios 0.1,0.3,0.5 --weights 1,5,10,50 --drift-types single,multi --cf-types simple,centroid --jobs 6
python scripts/analyze_phase2.py --run-dir runs/phase2_full
```

### 4. Generate figures

```bash
python scripts/gen_figures.py
```

### 5. Run reviewer-motivated checks

```bash
python scripts/run_reviewer_experiments.py --run-dir runs/reviewer
```

This script produces the baseline-disentangling, cache hold-out, future-cache,
label-drift, multi-learner, actionability, and temporal diagnostic summaries
used in the revised manuscript.

---

## Key Design Decisions

| Choice | Rationale |
|---|---|
| `OneHotEncoder` for categoricals | Prevents illegal interpolation of discrete features |
| Greedy Nearest-Neighbor CF generator | 100% validity guaranteed; high sparsity (>91%) |
| Centroid CF baseline | Tests whether deeper positive-region CFs alone preserve recourse |
| Multi-feature covariate shift | More realistic than single-feature noise |
| 10 random seeds + 95% CI | Meets rigorous statistical reporting standards |
| Paired sign-flip tests | Tests matched-seed retention and accuracy changes without normality assumptions |

---

## Citation

```bibtex
@article{huang2026recourse,
  title   = {Preserving Actionable Recourse under Concept Drift via
             Recourse-Retention Weighted Regularization},
  author  = {Huang, Zhigao and Li, Quanfa and Wu, Pinghui},
  journal = {Knowledge-Based Systems},
  year    = {2026}
}
```
