# Data

Raw CORDIS files are not redistributed in this repository. Run `python run_all.py` to download the official Horizon Europe CSV archive from CORDIS and reproduce the analysis.

The frozen analysis used the archive served on 6 August 2026. The build script records the downloaded archive's SHA-256 digest in `data_raw/snapshot_manifest.txt` and repairs 193 project rows containing unescaped semicolons in the objective field by joining surplus fragments while preserving the stable leading and trailing columns.

Source: https://cordis.europa.eu/data/cordis-HORIZONprojects-csv.zip

CORDIS data are third-party public data. Users remain responsible for complying with the source terms and for documenting any later snapshot drift.
