# Source data

The official source is https://cordis.europa.eu/data/cordis-HORIZONprojects-csv.zip.

The frozen v4 analysis uses a ZIP retrieved on 4 November 2026 UTC with CSV members dated 5 October 2026. The HTTP Last-Modified header was 8 October 2026. These are different provenance dates; none is described as the 6 August v3 snapshot.

Archive SHA-256:

`b9919057b77e897a884bbbd82005db1e25defd56f7c7be9e97d6ef9495ace6c4`

The archive contains 23,954 project records and 22 project fields. The primary v4 cohort has 17,809 mapped Horizon projects starting in 2021-2025. Euratom scheme codes are excluded even though the export's broad `frameworkProgramme` field can still say `HORIZON` for those records. No project is excluded from thematic analysis merely because its finance or duration fields are missing.

The CSV reader reconstructs 198 records with surplus delimiters using a unique content-update timestamp, numeric record number and matching-or-empty grant DOI anchor. It distinguishes objective fragments from keyword fragments and validates stable metadata. Short or ambiguous records fail explicitly. Private row-level repair logs are written to `data_processed/`, not to Git.

EuroSciVoc missingness means unavailable classification, not no research theme. The empty organisation `active` column is not interpreted as a boolean. A separately labelled beneficiary sensitivity uses `endOfParticipation=false`.

Raw and processed row-level files are not redistributed. Exact end-to-end replay requires the matching source ZIP. The changing public URL alone does not guarantee that a future download reproduces the frozen numbers. A hash mismatch stops the default analysis; later-snapshot replications require their own output directory. Versioned aggregate tables permit figure recreation without access to row-level data.
