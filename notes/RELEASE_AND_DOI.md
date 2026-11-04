# Publish the next version

This is the existing repository's next software release, not a new repository or an independent Zenodo deposit.

| GitHub field | Value |
|---|---|
| Tag | `v4.0.0` (create a new tag) |
| Target | `main`, after the v4 update commit |
| Title | `v4.0.0 - Horizon Europe Thematic Overlap and Portfolio Structure` |
| Description | Copy `notes/RELEASE_NOTES_v4.0.0.md` |
| Latest release | Yes |
| Pre-release | No |
| Extra assets | None required; do not upload a manuscript submission package |

Before publishing, verify that this repository remains enabled in the owner's Zenodo GitHub settings. Publish the GitHub release once. If the integration is enabled and succeeds, Zenodo should archive it as the next linked version. Do not also create a second independent deposit for the same release.

## Existing identifiers

- Prior version DOI: `10.5281/zenodo.19147888`, verified to identify **v3.0.0**.
- All-version concept DOI: `10.5281/zenodo.18913513`.

The old version DOI stays valid for the old files. It must not be relabelled as v4.0.0 or cited as the archive of the new outputs. The concept DOI refers to the version family, not a frozen v4-specific object.

## Verification after publication

Confirm all of the following on the new Zenodo record:

1. The version is `v4.0.0`.
2. The software title describes thematic overlap and portfolio structure, not the old classification/proxy study.
3. The related GitHub link points to this repository at `v4.0.0`.
4. The downloaded archive contains the new `portfolio/` implementation and current aggregate results.
5. The new record belongs to the existing concept DOI lineage.
6. Copy the **new version DOI** exactly as displayed; do not guess its numeric identifier.

If automatic archiving fails, inspect the integration error before taking any further deposition action. Do not overwrite v3, move the old tag, claim that v4 is archived, or create duplicate records as an automatic workaround.

The revised manuscript text and its availability statement are intentionally deferred until this verification is complete.

## Official guidance

- [Zenodo GitHub metadata](https://help.zenodo.org/docs/github/describe-software/zenodo-json/)
- [Zenodo version management](https://help.zenodo.org/docs/deposit/manage-versions/)
