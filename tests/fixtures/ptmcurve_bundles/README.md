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

ptmweave 0.2.1's `tests/fixtures/example_network/` is byte-identical to 0.2.0's (`../ptmweave_example_network/`).
