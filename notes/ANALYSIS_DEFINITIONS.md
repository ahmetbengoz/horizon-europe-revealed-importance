# Analysis definitions

## Scope and descriptive groups

The primary cohort retains projects starting in 2021-2025 with an explicitly mapped `HORIZON-` funding-scheme code. The export also includes Euratom-coded projects; those are excluded. Six broad families provide context, but they mix programme labels and action types and are not treated as equivalent homogeneous instruments. Subtype outputs expose ERC Proof of Concept and Synergy, the MSCA action types, and the EIC schemes identified from their calls. Other unmapped action codes and projects starting after 2025 are outside the primary scope. Counts describe recorded grants/projects, not unique researchers, applications or a deduplicated chain of grant extensions.

## Project architecture

EC contribution is the amount reported in the project export, not a complete measure of EIC equity/investment support or eventual spending. Nonpositive total-cost entries are unavailable cost measures, not evidence of costless projects. Duration is the reported start-to-end interval, not observed completion performance.

Beneficiaries are distinct organisations in coordinator or participant roles. Associated partners and third parties are excluded from the primary beneficiary denominator; an all-reported-participant sensitivity includes them. Conflicting organisation-type or country values within the same project-organisation pair cause an error. Private for-profit share is the proportion with activity code PRC among beneficiaries with a recognised activity code; its portfolio mean is an average of project proportions, not the fraction of all pooled organisations. The source `active` column is empty; it is not interpreted. A separate not-ended-beneficiary sensitivity uses `endOfParticipation=false`, which does not establish whether the project itself is currently active.

## Thematic allocation

EuroSciVoc is CORDIS's semi-automatic, revisable taxonomy classification, not author-validated outcome evidence. A project lacking all tags is unclassified and retains an all-missing thematic vector. It is never assigned a zero vector and never labelled theme-free.

Each classified project contributes total mass one. At domain level this is divided equally across its distinct first-level domains. At second level, each domain's mass is divided equally across that project's distinct second-level fields in the domain. Duplicate term assignments do not add weight. A broad-only domain tag gets an explicit unspecified-field category; it does not add unspecified mass when a specific field is already present in that domain. The observed cohort has 41 specified fields and five such unspecified categories. Leaf-frequency domain weighting and equal-flat-field weighting are separately labelled sensitivities, not interchangeable definitions.

## Overlap and comparison contexts

Thematic overlap is the sum, across aligned fields, of the minimum of two portfolio shares. It lies between zero (no common mass) and one (identical distributions). It is not a percentage of identical projects, a classifier accuracy, an impact score or the share of funding objectives achieved.

The primary RIA-IA comparison uses exact shared `masterCall` values among standard cluster calls, including `HORIZON-HLTH` as cluster 1. A call must contain at least five recorded and five classified projects of each action type. The common-support sample comprises 38 calls, 709 RIA and 464 IA projects, of which 597 and 394 are classified. Selection is based on recorded counts, not on observed thematic effect sizes.

Three quantities are distinct: the unadjusted pooled overlap of those same projects; pooled overlap after both action types receive the same call mix; and a weighted mean of within-call overlaps. Reference call weights are proportional to the pooled number of all recorded projects of both action types in each eligible call, including unclassified projects. Within each family/call, theme shares use classified projects only. Architectural comparisons use all observed projects in the same support sample. Call-by-year cluster comparisons and start-year standardisation are secondary contexts.

Shared calls are not identical topics, applicants or randomly assigned interventions. Conditioning on them does not eliminate project selection or differences between topics in the same call. These are descriptive comparisons, not causal adjustments.

## Finite-cell reference and sensitivity

Overlap estimated in small groups is lower even when both labels draw from the same call-level thematic mixture. A 2,000-draw reference randomly reallocates the complete observed thematic vectors within each call, preserving the two classified group sizes and the pooled call distribution. It retains correlations between themes and the same call weights. The reported central reference ranges are not population confidence intervals. Lower-tail probabilities refer to that explicit exchangeability reference, not to random instrument assignment or causal programme effects.

The observed within-call domain overlap (0.8154) is essentially its random-allocation mean (0.8153). The observed field overlap (0.5524) is 0.0633 below its reference mean (0.6156). Accordingly, the difference between pooled and local overlap is not interpreted in full as substantive specialisation.

Classification coverage is reported for every group and year. Worst-case marginal bounds allocate any missing classification arbitrarily across domains: with coverage c and observed classified share s, the all-project share lies between c*s and c*s+1-c. These bounds make no missing-at-random assumption. In this snapshot all broad-domain differences for the three collaborative-family pairs have intervals including zero. Human-validated flags, terminated-project exclusion, restricted start years, ERC subtype exclusion, joint-undertaking exclusion, unspecified fields, and alternative minimum cell sizes are labelled checks. Only one call remains in the human-validated primary comparison, so this is not claimed as a full independent validation.
