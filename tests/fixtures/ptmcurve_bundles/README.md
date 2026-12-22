# ptmcurve bundles and ptmweave ids (copied in, not imported)

Invented data only. Made on 2026-12-22 for the contract tests in `tests/test_ptmcurve_bundle_contract.py`.

- `format2_v040/`: ptmcurve 0.4.0's own test fixture `tests/fixtures/bundle_format2` (format 2, no `ptm_id`;
  `site_id`s `S0`–`S5`), files `metadata.json`, `observations.csv`, `contrasts.csv`.
- `entities_ptmcurve_v050.csv`: `ptmcurve entities` (0.5.0, branch `feat/bundle-format-3` at fb49783) of the same
  input with the invented genes of ptmweave's UniProt test fixture (KINA, SUBB) as `gene`, `residue`, `position`,
  `ptm` columns. `S5` is at position 9999, beyond KINA's sequence.
- `ids_ptmweave_v021.csv`: `ptmweave map entities_ptmcurve_v050.csv --key site_id --offline` (ptmweave 0.2.1, cache
  seeded with ptmweave's `tests/fixtures/uniprot`): 5 `ok`, `S5` `residue_mismatch`.
- `format3_v050/`: `ptmcurve smooth --id-map ids_ptmweave_v021.csv --value-type log2-intensity --time-unit min`
  (0.5.0) of that input: format 3, `ptm_id` on 5 site_ids, `identifiers.unresolved = {residue_mismatch: 1}`.
  First made with 0.5.0 before its release (branch `feat/bundle-format-3` at fb49783). Rebuilt with the released
  ptmcurve 0.5.0 (crates.io, `--features cli`) and ids from ptmweave 0.3.0 on 2026-12-22: `observations.csv` and
  `contrasts.csv` are byte-identical; `metadata.json` is the release's (it drops `bayes_fit: null`, adds the
  `noise_sd` counts, and records the sha256 of the long-table input it was rebuilt from).
- ptmweave 0.3.0 (PyPI) `map --key site_id --offline` of `entities_ptmcurve_v050.csv` writes a file byte-identical to
  `ids_ptmweave_v021.csv`.
- `entities_isoform.csv`: `entities_ptmcurve_v050.csv` with `S0` on `Q9ZZA1-1` (protein column, no gene).
  `ids_ptmweave_v030_isoform.csv`: ptmweave 0.3.0 `map --key site_id --offline` of it: `S0` `isoform`, 4 `ok`, `S5`
  `residue_mismatch`.

ptmweave 0.2.1's and 0.3.0's `tests/fixtures/example_network/` are byte-identical to 0.2.0's (`../ptmweave_example_network/`).
