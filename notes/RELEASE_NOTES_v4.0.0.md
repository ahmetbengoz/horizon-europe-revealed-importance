## Horizon Europe thematic overlap and portfolio structure - v4.0.0

This release replaces the active instrument-prediction workflow with a transparent descriptive analysis of research themes, shared-call portfolios and classification coverage.

### Main changes

- Summarises grant size, duration and beneficiary structure directly, without treating predictable design differences as methodological novelty.
- Compares six EuroSciVoc domains and 41 observed second-level fields, retaining five explicit unspecified-field categories.
- Reports classification coverage and missingness bounds rather than treating unclassified projects as theme-free.
- Compares RIA and IA inside 38 shared cluster calls and distinguishes pooled, common-call-mix and within-call overlap.
- Uses a finite-cell random-allocation reference to avoid confusing small-group estimation effects with thematic specialisation.
- Adds transparent subtype, start-year, classification, membership and common-support sensitivity checks.
- Documents official policy purposes and limits of what project metadata can establish.
- Corrects surplus-delimiter handling in both objective and keyword fields; validates record metadata and rejects ambiguous repairs.
- Separates beneficiaries from associated partners and third parties; does not interpret the empty organisation active field as a boolean.

### Frozen data and results

- Official CORDIS archive retrieved 4 November 2026; CSV files dated 5 October 2026.
- 23,954 raw project records; 17,809 mapped Horizon projects starting in 2021-2025, excluding Euratom action codes.
- 14,804 classified projects. Coverage is 52.1% for CSA and 79.4%-89.9% for the other descriptive families.
- Shared-call RIA-IA sample: 709 and 464 projects, respectively; 597 and 394 classified.
- Common-call-mix pooled overlap: 97.7% for domains and 89.7% for fields.
- Weighted within-call domain overlap: 81.5%, essentially the random-allocation reference mean.
- Weighted within-call field overlap: 55.2%, versus reference mean 61.6%.

The software release includes aggregate CSV results, source fingerprints, four 600 dpi JPEG figures and automated tests. Raw and processed row-level CORDIS files are not redistributed. The mutable upstream archive must match the pinned SHA-256 for exact end-to-end replay.

The superseded v3 classifier workflow remains under `archive/v3_instrument_classification/`; the v2 workflow remains under `archive/v2_proxy_profiles/`. Neither is part of the active v4 analysis.

These descriptive results do not identify causal programme effects, effectiveness, evaluator preferences, proposal quality, formal rule compliance or realised research-to-market progression.
