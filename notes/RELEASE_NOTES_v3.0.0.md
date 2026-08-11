# Release 3.0.0 — funding-instrument differentiation

This release replaces the repository's former proxy-importance-profile research identity with a new, descriptive research-evaluation design.

## Scientific changes

- New question: how strongly and consistently do Horizon Europe instrument families differ in observable funded-project portfolios?
- New target: six pre-specified instrument families (MSCA, ERC, RIA, CSA, IA and EIC).
- New feature-role and leakage audit. Funding scheme, calls, topics, legal basis, identifiers, titles and status are not model predictors.
- No row-wise normalisation, constructed weight vector or evaluator-preference claim.
- Primary cohort restricted to projects starting in 2021–2025; projects starting in 2026–2027 are used only as a provisional forward sensitivity test.
- Descriptive profiles, effect sizes, PERMANOVA, random cross-validation, forward-time validation, calibration, grouped permutation importance, ablation and robustness analyses.
- Dedicated collaborative-family check to show that the result is not reducible to the single-beneficiary structure of ERC and MSCA.

## Reproducibility changes

- Official CORDIS data are downloaded directly by `scripts/00_download_data.py`.
- A deterministic repair handles the small number of malformed delimiter rows in the current project extract.
- All random operations use seed `20260811`.
- Detailed machine-readable results are CSV files; publication figures are 600 dpi PNG files.

The previous workflow and outputs remain available under `archive/v2_proxy_profiles/` for provenance only. They do not support the claims of the new article.
