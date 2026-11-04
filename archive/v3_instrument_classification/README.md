# Horizon Europe funding-instrument differentiation

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CORDIS data](https://img.shields.io/badge/data-CORDIS-003399.svg)](https://cordis.europa.eu/projects)

Reproducibility package for **“Measuring funding-instrument differentiation through observable project portfolios: Evidence from Horizon Europe.”**

The study asks a deliberately descriptive research-evaluation question: **How strongly and consistently do Horizon Europe instrument families differ in the observable portfolios of funded projects?** It compares MSCA, ERC, RIA, CSA, IA and EIC using project scale, collaboration structure, organisation mix, thematic breadth and text-structure features.

## What the analysis does — and does not do

The package measures portfolio differentiation among funded projects. It does **not** recover evaluator preferences or official weights, rank proposals, evaluate applicant quality, or estimate causal programme effects. Rejected applications and evaluator scores are not available in CORDIS, so those claims would not be identified.

Direct target encodings and near-identifiers are excluded from predictors: funding scheme, call identifiers, topic codes, legal basis, project identifier, acronym, title and status. Start year is used only to define validation cohorts.

## Frozen study design

| Element | Specification |
|---|---|
| Official snapshot | CORDIS Horizon Europe CSV archive served 6 August 2026 |
| Raw project records | 23,451 unique projects |
| Mapped instrument-family records | 23,370 |
| Primary cohort | 17,866 projects starting in 2021–2025 |
| Provisional sensitivity cohort | 5,504 projects starting in 2026–2027 |
| Target families | MSCA, ERC, RIA, CSA, IA, EIC |
| Main validation | train 2021–2024; test 2025 |
| Random seed | 20260811 |

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

To use an existing extracted snapshot:

```bash
python run_all.py --skip-download --raw-dir /path/to/extracted/cordis
```

The full workflow can take several minutes. Raw and processed row-level data are ignored by Git; derived diagnostics, tables and figures are versioned.

## Workflow

1. `scripts/00_download_data.py` downloads and records the official archive.
2. `scripts/01_build_dataset.py` repairs malformed rows deterministically, maps instrument families, constructs features and writes the role/leakage audit.
3. `scripts/02_statistical_analysis.py` creates portfolio summaries, effect sizes, PERMANOVA and PCA diagnostics.
4. `scripts/03_model_analysis.py` compares classifiers, performs forward-time validation, evaluates calibration, and estimates grouped importance and ablation effects.
5. `scripts/04_robustness.py` runs exclusion, missingness, outlier, alternative-feature and temporal checks.

## Key frozen results

- Multivariate differentiation in the 2021–2025 cohort: PERMANOVA pseudo-*F* = 699.81, *R*² = 0.164, *p* = 0.001 (999 permutations).
- Forward-time 2025 holdout: histogram gradient boosting macro-F1 = 0.851 and balanced accuracy = 0.849.
- Collaborative-family subset (RIA/CSA/IA/EIC): macro-F1 = 0.825.
- Finance/scale provides the largest predictive contribution, but non-financial structure alone retains macro-F1 = 0.733.
- The provisional 2026–2027 cohort is weaker (macro-F1 = 0.774), appropriately signalling temporal drift and incomplete cohort maturity.

## Repository map

```text
scripts/          reproducible analysis
outputs/          main derived tables, diagnostics and figures
notes/            release and deposition notes
archive/          superseded v2 proxy-profile workflow (provenance only)
```

## Data and licence

The scripts download third-party CORDIS data from the European Commission. Raw data are not redistributed. Code is released under the MIT License; the source dataset remains governed by its own terms.

## Version history

`v3.0.0` establishes the funding-instrument differentiation identity. The superseded proxy-profile code and outputs are retained in `archive/v2_proxy_profiles/` for provenance and should not be used to support the new article's claims.
