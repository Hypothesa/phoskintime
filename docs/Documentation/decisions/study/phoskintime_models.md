# Proposal: phoskintime-models builds a study folder

Status: proposal for the phoskintime-models owner, 2026-12-21. Nothing here is applied. phoskintime-models is not on
this machine; what is said about it comes from the ecosystem diagram (row 6) and the owner's description. Check it
against the repository before acting.

## Problem

phoskintime-models builds a model for one kinase and one condition, per the owner's description of it:

- it pins `phoskintime==0.7.1`, and PhosKinTime has moved on (mechanism format 2, multi-condition fits, the study
  folder);
- it takes no KinOpt or TFOpt input, so it cannot use the weighted networks those tools produce;
- it edits the example config with regular expressions. Any change to a key name or table layout in
  `configs/config.toml` breaks it silently or produces a config that does not mean what was meant.

PhosKinTime will now expose a public interface for a whole study: `phoskintime.study.run(path)`,
`phoskintime study init <dir>` and `phoskintime study check <dir>`. phoskintime-models should use it and stop
touching config text.

## Proposal

### 1. Build a study folder, then call `run`

For each model, `pkt-models build` writes a folder and calls one function:

```
<model>/
  config.toml          written from a dict (tomlkit), never by regex; keys checked by `study check`
  mechanism.toml       format phoskintime-mechanism/2
  data.xlsx            one sheet per layer   (or  ptmcurve/<name>/  bundles, named by [[observables]] bundle)
  network/             optional ptmweave-network/1 folder
```

```python
import phoskintime.study as study
report = study.check(path)         # same as `phoskintime study check`
run_dir = study.run(path)          # one study folder -> one run -> one run bundle (in run_dir)
```

`pkt-models` starts from `phoskintime study init <dir>` output and overrides keys through a typed dict
(`overrides = {"fit": {...}}`), merged with the library's own loader. If `study.check` reports an error,
`pkt-models` stops and prints it. It does not repair the folder.

One kinase and one condition become a special case, not the design: several kinases or conditions are several
mechanism edges or condition columns in the same folder.

### 2. Move the pin with each PhosKinTime release

- `pyproject.toml` pins `phoskintime==X.Y.Z`; a CI job runs `phoskintime study check` on the tiny example study
  (`phoskintime study init`) against the newest release and fails on any warning.
- Each PhosKinTime release note lists what changed for a study folder. The pin is raised in the same week, with the
  model registry rebuilt. A model's record stores the PhosKinTime version that ran it (already in the bundle).
- No regex over `config.toml` remains. The one place where a config key is read or written is the `study` module.

### 3. ptmweave's M-1 and M-2 (from `ptmweave/docs/INTEGRATION.md`)

**M-1, a script per study**, inside the study folder:

```bash
ptmweave fetch uniprot && ptmweave fetch omnipath
ptmweave build <model>/entities.csv -o <model>/network --expand upstream:1 --min-evidence curated
ptmweave check <model>/network && ptmweave licences <model>/network
pkt-models build <model> && pkt-models run <model>      # calls phoskintime.study.run
```

Since the study folder reads a ptmweave network folder directly, the `tools/from_ptmweave.py` adapter (P-1) is no
longer a models script: it is the study loader's job, tracked in the PhosKinTime queue. The network stays under
`private/`, because it holds the sources' data.

**M-2, refuse public registration when the network forbids it.** `pkt-models register --public` reads
`network/manifest.json` and refuses when `licences.no_redistribution` is true, or when `licences.non_commercial` is
true and the study's licence record does not explicitly accept non-commercial share-alike data. This matches the
existing `redistribute_data` gate. The refusal message names the licence and the network's `input.sha256`. The same
fields are expected in the run bundle's `network_provenance` key (P-3), so the check can use the bundle if the
folder is gone.

### 4. How chronosptm data reaches a study

chronosptm serves log2 fold changes with time in hours. Two routes, both lossless:

- **xlsx sheet.** One sheet per layer (as built, docs: Study folders): `protein`, `residue`, `position`, `ptm`
  and/or `ptm_id` (canonical, `P04637-S-15-phospho`; it wins, and a mismatch is an error), optional `gene`,
  `condition`, `replicate`, then one numeric column per time (`0`, `0.5`, `2`, `24`), with a `meta` sheet
  declaring `time_unit = h` and `value_type = log2_fc` for the sheet.
- **ptmcurve input.** The same data as a long table (`site_id, condition, replicate, time, value`) passed to
  `ptmcurve smooth --time-unit h --value-type log2-fc`. The bundle's `metadata.json` then carries `time_unit: h` and
  `value_type: log2_fc` (see `ptmcurve_ids.md`).

In both cases the unit is declared and never guessed. PhosKinTime converts to its internal unit; `study check` fails
if `time_unit` or `value_type` is missing. chronosptm keys are matched to canonical ids once, by gene, residue and
position, with `ptmweave`'s table; rows that do not map are listed and not used. Fitting uses the raw observations
(`used = true`); smoothed curves enter only through opt-in options. Noise weights come from `sigma` or the replicate
spread, not from the GP sd.

## Compatibility and migration

1. Models built with 0.7.1 are rebuilt, not converted. Their records keep the old pin as history.
2. One release is run with both paths (old regex builder behind `--legacy`) and compared on the tiny example: the
   bundle's fit metrics must agree to the tolerances PhosKinTime already uses in its tests. Then `--legacy` is removed.
3. The registry gains `phoskintime_version` and `network_sha256` fields; old records have them empty.

## Open questions

1. Does `pkt-models` still need its own model-family logic, or does everything move into the mechanism file?
2. Who owns the typed override schema: PhosKinTime (`study.init` output) or `pkt-models`?
3. Should `register` also refuse a study whose KinOpt/TFOpt bundles carry a network hash that differs from the
   study's own `network/`?
4. How are multi-kinase models registered: one record per study, or one per kinase?
