# Packaging verification

- Three primary script fingerprints match archived run metadata.
- 37 selected summary files are verified by `tools/verify_release.py`.
- Python syntax compilation passed.
- Ten existing replay unit tests passed on the packaging environment.
- Packaging environment only: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, matplotlib 3.10.8.
- Full archive download, neural/tree training, and independent-month refit were not rerun during repository packaging. The exact original complete dependency lock and final composite manuscript figures are not available in the provided code packages.
- Credential-pattern scan found no obvious key or token patterns in the staged files; this is not a guarantee. Inspect all files before public release.
