# Proposal: ptmcurve writes the canonical site id

Status: proposal for the ptmcurve owner, 2026-12-21. Nothing here is applied. Read against ptmcurve 0.4.0
(`README.md`, `src/ingest/`, `src/data.rs`, `src/bundle.rs`, `tests/fixtures/bundle_v030/`).

## Problem

The ecosystem joins entities on ptmweave's id: `UNIPROT` for a protein, `UNIPROT-RES-POS-PTM` for a site
(`P04637-S-15-phospho`, regex `^[A-Z0-9]+(-[A-Z]-[1-9][0-9]*-[a-z]+)?$`). What ptmcurve writes today differs.

- `site_id` is `<protein>_<residue><position>` (`P04637_S15`) when a reader knows residue and position
  (`CanonicalRow::make_site_id`). It carries no PTM name, and uses `_`, not `-`.
- For DIA-NN (main report), PEAKS and mzTab the id is `<protein>|<peptide>|<residue><position in peptide>`. The
  position is relative to the peptide, so the id cannot join to anything.
- `CanonicalRow` already holds `protein`, `gene`, `residue` and `position`, and `ptmcurve convert` writes them.
  The `smooth` bundle (`observations.csv`, `curves.csv`, `series.csv`) drops them: only `site_id` survives, and the
  long input table (`site_id, condition, replicate, time, value[, sigma, tech_replicate]`) has no place for them.
- The data model calls `site_id` "opaque", so a user with a hand-made long table may use any string.

A consumer (PhosKinTime study folder, KinOpt, TFOpt) must therefore parse or guess. The owner rule is that tools join
only on the canonical id; gene names are display only.

## Proposal

### 1. `site_id` is the canonical id

When residue, position and PTM are known, `site_id = UNIPROT-RES-POS-PTM`, built by one function
(`ids::site_id(protein, residue, position, ptm)`). `protein` is the accession without an isoform suffix. `ptm` is a
ptmweave PTM id (`phospho`, `acetyl`, `ubiquitin`, ...). It is `phospho` for the phospho site reports every vendor
reader supports today, and comes from `--ptm` for `smooth --input` of a long table.

### 2. Readable columns beside it

`observations.csv`, `curves.csv` and `series.csv` get five columns after `site_id`:

| column | content | empty when |
|---|---|---|
| `protein` | UniProt accession | never (a series needs a protein, else see 3) |
| `gene` | gene symbol, display only | the file has none |
| `residue` | one-letter residue | position unknown |
| `position` | 1-based, in `protein` | position unknown |
| `ptm` | ptmweave PTM id | never |

`stats.csv`, `contrasts.csv`, `covariance.csv`, `samples.csv` and `shapes.csv` keep `site_id, condition` only: they
join to `series.csv`.

A series whose position is relative to a peptide (DIA-NN main report, PEAKS, mzTab) keeps its peptide key in
`site_id`, leaves `residue` and `position` empty and sets a new `series.csv` column `id_status = peptide_relative`
(other values: `canonical`, `opaque`). Consumers skip or report such rows. They are never guessed.

### 3. Readers and the long input table

- Vendor readers already fill `CanonicalRow.protein/gene/residue/position`. Only `make_site_id` changes, plus a `ptm`
  field on `CanonicalRow` (constant `phospho` in all eight readers). Isoform accessions (`P04637-2`) are mapped to the
  canonical protein only if the file also gives the position in the canonical sequence; otherwise `id_status = opaque`.
  ptmcurve does not fetch sequences: ptmweave's check does that.
- The long table accepts the optional columns `protein, gene, residue, position, ptm`. If `site_id` already matches the
  regex, they are filled from it. If not, and `protein`, `residue`, `position` are given, `site_id` is rebuilt. If
  neither holds, `site_id` stays opaque and the series gets `id_status = opaque`.
- `ptmcurve convert` writes the same canonical `site_id`.
- `SeriesKey` stays `(site_id, condition)`. The five columns are attached when the bundle is written, from a
  `BTreeMap<String, SiteInfo>` in `Dataset`.

### 4. `metadata.json`

Already declared: `dataset.time_unit` (`min`), `dataset.value_type` (`log2_intensity`, `log2_ratio`, `log2_fc`),
`dataset.warp`, `input.source.sha256`, `format_version` (2 since ptmcurve 0.4.0, `src/bundle.rs`; the
`tests/fixtures/bundle_v030` fixture also says 2). Proposed additions, all optional keys:

```json
"ids": {"scheme": "ptmweave/1", "site_id": "UNIPROT-RES-POS-PTM", "ptm": "phospho",
        "n_canonical": 11, "n_peptide_relative": 0, "n_opaque": 1},
"curves_policy": "smooth curves in curves.csv; fit the raw observations.csv (used = true)"
```

`curves_policy` is documentation only. The point is that a consumer can tell from `metadata.json` alone whether the
ids are joinable, and that `time_unit` and `value_type` are read from there and never assumed (the README says vendor-file designs are
converted to minutes, while a long table keeps the unit given with `--time-unit`).

## Compatibility and migration

- The id change breaks anyone who joins on `P04637_S15`. Bump `format_version` to 3 (0.4.0 already writes 2) and write `ids.scheme` so a reader
  can refuse or adapt. Provide `ptmcurve upgrade-ids <bundle>` that rewrites `site_id` and adds the columns for a
  format-1 or format-2 bundle whose ids are `<protein>_<residue><position>` (PTM assumed `phospho`, stated in the output).
- New columns are appended after `site_id`, so a reader that selects columns by name is unaffected.
  A reader that reads by position breaks, which is why this is format 3.
- `tests/fixtures/bundle_v030` stays as the fixture of the old ids (its ids `S0`.. are opaque). Add a `bundle_v040_ids`
  fixture with canonical ids, one peptide-relative and one opaque series.
- No statistics, curves or GP numbers change. Only labels and added columns do.

## Open questions

1. Should `--ptm` be required for a long table, or default to `phospho`? A silent default is a guess.
2. Multi-site peptides: tools report one row per site with localisation probability. Is a site below a localisation
   threshold still a canonical id? ptmcurve keeps `localization_prob` in `convert` only.
3. Should ptmcurve validate the residue against a sequence (needs a UniProt table), or leave that to
   `ptmweave check`? This proposal leaves it to ptmweave.
4. One version bump to format 3, or an additive change within format 2 with `site_id` unchanged and a new `site_key`
   column? The second avoids breaking joins but leaves two ids in circulation, against the owner rule.
