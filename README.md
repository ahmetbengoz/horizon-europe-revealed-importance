# Horizon Europe thematic overlap and portfolio structure

Version 4 is a descriptive reanalysis of funded-project portfolios. It asks how research themes overlap across funding families, how comparisons change inside shared calls, and which comparisons are limited by incomplete classification. It does not present a new prediction or weighting method.

The active workflow uses transparent summaries and a limited shared-call comparison. The superseded instrument-classification workflow is preserved, unchanged, under `archive/v3_instrument_classification/`. Its prediction scores are not results of version 4.

## Frozen source and scope

| Item | Frozen specification |
|---|---|
| Source | Official CORDIS Horizon Europe CSV archive |
| Retrieval date | 4 November 2026 UTC |
| CSV member date | 5 October 2026 |
| Raw projects | 23,954 unique IDs |
| Primary cohort | 17,809 projects starting in 2021-2025 |
| Primary scope | Mapped Horizon funding-scheme codes; Euratom excluded |
| EuroSciVoc-classified projects | 14,804 |
| Domains | Six first-level scientific domains |
| Field categories | 41 observed second-level fields plus five explicit unspecified-field categories |
| Primary shared-call comparison | RIA versus IA; 38 cluster calls with at least five classified projects of each type |
| Common-support sample | 709 RIA and 464 IA projects; 597 and 394 classified, respectively |
| Random-allocation reference | 2,000 within-call reassignments; seed 20261104 |

The six broad groups (MSCA, ERC, RIA, CSA, IA and EIC) are **descriptive funding families**, not six equivalent programmes or homogeneous instruments. Subtype tables separate ERC Proof of Concept/Synergy, MSCA action types, and EIC Pathfinder/Transition/Accelerator. Call identifiers are observed comparison contexts, not prediction features.

## Key results and qualifications

| Quantity | Result |
|---|---|
| EuroSciVoc coverage, CSA | 52.1% |
| EuroSciVoc coverage, other families | 79.4%-89.9% |
| Shared-call RIA-IA pooled domain overlap, common call mix | 97.7% |
| Shared-call RIA-IA pooled field overlap, common call mix | 89.7% |
| Weighted within-call domain overlap | 81.5%; random-allocation reference mean 81.5% |
| Weighted within-call field overlap | 55.2%; random-allocation reference mean 61.6% |
| Shared-call mean private for-profit beneficiary share (PRC) | RIA 42.9%; IA 52.1% |

High thematic overlap can coexist with different project architectures. The lower within-call overlap must not be read as entirely substantive differentiation: sparse group sizes explain the domain-level reduction. Field-level overlap is about 6.3 percentage points below its finite-cell random-allocation reference, not 34.5 points of independently established instrument-specific separation.

These results are conditional on the available classification. Worst-case missing-classification bounds include zero for every RIA-IA, RIA-CSA and IA-CSA broad-domain share difference; unrestricted missingness therefore prevents signing those full-portfolio differences without further assumptions. The primary shared-call sample covers only 24.7% of RIA projects and 38.2% of IA projects. The human-validated subset supports only one eligible shared call and is not an independent replication of the full comparison.

No result identifies causal programme effects, impact, additionality, selection quality, evaluator preferences, formal rule compliance or instrument effectiveness. The analysis is exploratory, not preregistered. See [analysis definitions](notes/ANALYSIS_DEFINITIONS.md), [policy context](notes/POLICY_CONTEXT.md) and [interpretation limits](notes/INTERPRETATION_LIMITS.md).

## Reproduce

Python 3.12.14 and the package versions in `requirements.txt` were used for the frozen outputs.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/download_snapshot.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_all.py --archive data_raw/cordis-HORIZONprojects-csv.zip --replicates 2000
```

On Windows, activate with `.venv\Scripts\activate` and omit the two environment-variable prefixes if necessary.

For an already downloaded source archive:

```bash
python run_all.py --archive /path/to/cordis-HORIZONprojects-csv.zip --replicates 2000
```

**The public CORDIS download is mutable.** The source archive is not bundled in this repository. Its SHA-256 is pinned in `config/source_snapshot.json`; the downloader and analysis stop if it does not match. Exact project-level replay requires that matching archive. A later CORDIS snapshot must never silently replace the frozen source:

```bash
python run_all.py --archive /path/to/later-snapshot.zip --allow-new-snapshot --output-dir /path/to/separate-replication-output --replicates 2000
```

All four figures can also be recreated from the versioned aggregate tables alone:

```bash
python scripts/render_frozen_figures.py
```

## Outputs

- `outputs/tables/`: cohort coverage, architectural summaries, domain/field portfolios, all pairwise overlaps, common-support flows, within-call comparisons, finite-cell references and sensitivity checks.
- `outputs/diagnostics/`: source fingerprints, cohort attrition, organisation diagnostics, analysis invariants and output checksums.
- `outputs/figures/`: four 600 dpi JPEG figures with captions and alternative text.
- `portfolio/`: active analysis implementation; no instrument classifier, PERMANOVA, PCA or calibration pipeline.
- `tests/`: synthetic tests of CSV repair, missingness, fractional allocation, common support and random-allocation references.
- `config/`: frozen source and analysis definitions.

Raw files, private project-level caches and simulated reference draws are not tracked. Code uses the MIT licence; third-party CORDIS data remain subject to their source terms.

## Releases and citation

Use the existing repository and publish the next release as **`v4.0.0`**. `.zenodo.json` supplies updated software metadata. [Release and DOI instructions](notes/RELEASE_AND_DOI.md) distinguish the existing version DOI from the all-version concept DOI.

Do not cite `10.5281/zenodo.19147888` as the archive of these v4 results: it identifies v3.0.0. Obtain the DOI for the actual v4.0.0 Zenodo record after release publication. No v4 DOI has been invented or inserted in advance. The related manuscript is intentionally not included in this code-first release preparation.

## Version history

- `v4.0.0`: thematic overlap, shared-call comparison, selective classification coverage and policy-context interpretation.
- `v3.0.0`: superseded instrument-classification analysis, retained under `archive/v3_instrument_classification/` and the original tag.
- `v2`: superseded proxy-profile workflow under `archive/v2_proxy_profiles/`.
