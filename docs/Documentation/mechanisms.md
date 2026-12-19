# Mechanism files

A **mechanism file** declares the reactions of the model and their rate laws, per protein of the network. PhosKinTime
ships one file per model family in `models/`; a run may name its own file instead, for another type of
post-translational modification (PTM) or other rate laws. From the file and the network, PhosKinTime builds the run's
SBML model. Every simulation, fit, profile, posterior and export uses that SBML model.

Tutorial [01. Model creation](../tutorials/01_model_creation.md) walks through a file, the SBML model built from it, and
a file of your own. The ODE system of each shipped family, generated from its SBML model, is on the
[Model equations](equations/index.md) pages.

## The shipped files

| file | family (model code) | per protein |
|---|---|---|
| `models/distributive.toml` | `distributive` (0) | mRNA R, protein P, one form X per site; each site is modified from P and returns to P |
| `models/sequential.toml` | `sequential` (1) | mRNA R, protein P, a chain P → X₁ → X₂ → … in residue order; X_j has j sites modified |
| `models/combinatorial.toml` | `combinatorial` (2) | mRNA R, one form M_m per modification pattern m (a bit mask over the sites; M₀ is unmodified) |
| `models/saturation.toml` | `saturation` (4) | as distributive, with saturating translation C·R/(1+R) and modification S·P/(1+P) |
| `models/examples/acetylation_mm.toml` | `distributive` (0) | example: lysine acetylation with saturating deacetylation E·X/(1+X) |

The **family** fixes the state layout: which species exist and how the observables are read from them (the site fold
change of a distributive model is X; that of a combinatorial model is the sum over the patterns with the site set).
The file fixes the reactions between those species and their rate laws.

## What the file does not declare

The network part is the same for every mechanism. PhosKinTime builds it from the inputs
(`phoskintime.networkmodel.exchange.sbml.make_plan`):

- the kinase drives K_k(t) = c_k · PCHIP(kinase fold changes), with the fitted gains c_k;
- the inflow of each site, S = W · K, where W holds the KinOpt weights of the site's kinases;
- the TF input of each target gene from the TFOpt weights and the TF proteins, and the synthesis rate `synth`, which
  is A modulated by that input through `tf_scale`;
- the per-protein parameters A, B, C, D, E, the per-site Dp, and the initial state of every species.

The file uses these as symbols in its rate laws. It cannot add parameters, species or observables.

## Using a file in a run

```toml
[networkmodel]
mechanism = "models/examples/acetylation_mm.toml"

[networkmodel.models]
default_model = "distributive"   # must be the file's family
```

- Empty `mechanism` (the default) uses `models/<default_model>.toml`.
- A relative path resolves against the config file's folder first, then the working directory, then the repository
  root.
- A file whose family is not `default_model` is refused.
- The command line takes `--mechanism <file>`.
- The library takes `api.problem(config, ["--mechanism", file])`, which builds the estimation problem without fitting.
- When `mechanism` is set, the run records the file and its sha256 in `model_spec/spec.json`, and a rebuild of the run
  (profiles, posterior, exports) fails if the file has changed since. A run with an empty `mechanism` records no file;
  the SBML model's notes name the built-in file and its sha256.

## Format `phoskintime-mechanism/1`

```toml
format = "phoskintime-mechanism/1"

[mechanism]
name = "distributive"
family = "distributive"     # distributive | sequential | combinatorial | saturation
doc = "mRNA -> protein -> one form per modified site (distributive)"

[ptm]
name = "phosphorylation"
modification = "phosphorylation"       # reaction kind of the forward step
demodification = "dephosphorylation"   # reaction kind of the reverse step

[[reactions]]
kind = "phosphorylation"
per = "site"
reactants = ["P"]
products = ["X"]
modifiers = "site_kinases"
rate = "{S} * {P}"
reversible_if_signed_drive = true
sbo = "SBO:0000216"
go = "GO:0006468"
```

### `[[reactions]]` keys

| key | meaning |
|---|---|
| `kind` | an identifier; the SBML reaction id is `rx_<kind>_<label>` and its name `<kind> <label>` |
| `per` | the scope the reaction is repeated over: `protein`, `site` (distributive, sequential, saturation), or `state` and `state_site` (combinatorial) |
| `when` | `state_site` only, and required there: `bit_clear` (the site is unmodified in the pattern) or `bit_set` |
| `reactants`, `products` | lists of species symbols of the scope |
| `modifiers` | `"regulators"` (the protein's TF regulators), `"site_kinases"` (the site's kinases) or a list of species symbols |
| `rate` | an SBML Level 3 infix formula with `{symbol}` placeholders of the scope |
| `reversible_if_signed_drive` | `true`: the SBML reaction is marked reversible when the site's fitted drive S is negative somewhere |
| `sbo`, `go` | the reaction's SBO term and GO biological process (annotations in the SBML model) |

### Symbols per scope

| scope | symbols |
|---|---|
| `protein` | `gene`, `R`, `A`, `B`, `C`, `D`, `E`, `synth`, and `P` (not combinatorial) or `M0` (combinatorial: the unmodified pattern) |
| `site` | the protein symbols, `site`, `X` (the site's form), `S` (its inflow), `Dp`, `prev` (sequential: the previous form of the chain; otherwise `P`) |
| `state` | the protein symbols, `m` (the pattern index), `M` (its form), `D_state` (D plus the Dp of the pattern's modified sites) |
| `state_site` | the state symbols, `site`, `S`, `Dp`, `M_to` (the pattern with the site's bit flipped) |

The species symbols are `R`, `P`, `M0`, `X`, `prev`, `M` and `M_to`; the others are parameters, assignments or
labels.

### What the loader refuses

`phoskintime.networkmodel.model.mechanism.load` raises `MechanismError`, naming the file and the reaction, for:

- an unknown key, a `format` other than `phoskintime-mechanism/1`, or an unknown family;
- a missing or empty `[ptm]` entry;
- a scope that the family does not have, or `when` missing or misplaced;
- an unknown symbol in a rate;
- a species in a rate that the reaction does not list as reactant, product or modifier;
- two reactions of the same kind in the same scope;
- a file with no reaction of the `[ptm]` modification kind whose modifiers are `"site_kinases"`. The kinases' inflow S
  must drive the modification.

## Parameter bounds (`[[parameters]]`)

The bounds of the fitted parameter groups are declared in the file, one `[[parameters]]` entry per group
(`A_i`, `B_i`, `C_i`, `D_i`, `E_i`, `c_k`, `tf_scale`, `Dp_i`). Each gives two expressions, evaluated once when the
problem is built; physical units, rates in 1/min:

```toml
[[parameters]]
id = "c_k"
doc = "kinase gain"
bounds = { lower = "k_min_phospho", upper = "if_else(var(kinase_drive) <= 0, 15, clip(0.1 / var(kinase_drive), 5, 15))" }
bounds_without_data = { lower = "k_min_phospho", upper = "15" }

[[parameters]]
id = "A_i"
bounds = { lower = "B_i.lower * R_lo / if_else(tf_edges > 0, 1.0 + tf_scale.upper / 2.0, 1.0)",
           upper = "B_i.upper * R_hi / if_else(tf_edges > 0, 1.0 / (1.0 + tf_scale.upper), 1.0)" }
```

A rule can be a constant, read the data, or read another group's bound (`B_i.lower`, `tf_scale.upper`). These
references must not form a cycle. The expressions are arithmetic (`+ - * / ^`), comparisons, `min`, `max`, `clip`,
`abs`, `exp`, `log`, `sqrt`, `if_else(condition, a, b)` (only the branch taken is evaluated) and reductions of an array
(`var`, `mean`, `amin`, `amax`, `count`). They are parsed and checked, never run as Python
(`phoskintime.networkmodel.model.expressions`).

The names a rule can read are fixed and computed by PhosKinTime (`phoskintime.networkmodel.model.bound_rules`):

| name | meaning | needs data |
|---|---|---|
| `k_min_<grid>`, `k_max_<grid>` | sampling-design rate bounds of the `protein`, `rna` or `phospho` observation grid: k_min = -ln(1 - δ)/T, k_max = -ln(δ)/Δt_min | no |
| `tf_edges`, `tf_density` | nonzero TF weights, and their number per protein | no |
| `max_sites`, `n_proteins`, `n_kinases` | the most sites of one protein (at least 1), proteins, kinases | no |
| `R_lo`, `R_hi`, `P_lo`, `P_hi` | the fold-change range of the RNA and protein data, widened by 1.5 and always containing 1; [1/5, 5] for a modality without data | yes |
| `kinase_drive` | the kinase drive at its knots (an array, e.g. `var(kinase_drive)`) | yes |

`bounds_without_data` is used when a model is built with no data. A rule that reads data with no data present is an
error, unless the group gives `bounds_without_data`.

The shipped files carry v0.7.1's rules as text; only `C_i` differs between the families. A file without
`[[parameters]]` takes the rules of its family's shipped file (logged); a file with the section must give every
group. Every run compares the file's bounds with v0.7.1's `calculate_bio_bounds`, logs any difference as a warning and
records the rules, their values and the comparison in `model_spec/spec.json` (`bounds`).

## The parameter table

The same `[[parameters]]` entries say what each group is. PhosKinTime reads them as the model's parameter table
(`phoskintime.networkmodel.model.parameter_table`). Code that names, groups or selects parameters asks the table
instead of listing groups itself:

| key | meaning |
|---|---|
| `per` | what one parameter of the group belongs to: `protein`, `kinase`, `site` (named `<protein>_<site>`) or `global` (one parameter) |
| `sbml` | the SBML id: a prefix (`A` gives `A_<gene>`, `Dp` gives `Dp_<gene>_<site>`), or the full id of a `global` group |
| `unit` | `per_min` or `dimensionless` |
| `tags` | what the group is, e.g. `rate`, `decay`, `synthesis`, `kinase_gain`, `nonnegative` |
| `label` | a short name for tables and the app |

The entries must come in θ order (`A_i`, `B_i`, `C_i`, `D_i`, `E_i`, `c_k`, `tf_scale`, `Dp_i`). These code paths read
the tags:

- an `inhibit` or `knockout` perturbation scales the group tagged `kinase_gain`;
- a `knockdown` scales the group tagged `synthesis`;
- a sensitivity analysis keeps the groups tagged `nonnegative` at or above zero;
- a `set:<group>@<entity>` perturbation may name any group per protein or per kinase.

The weight-smoothing strengths `lambda_kin` and `lambda_tf` are not mechanism parameters. The table adds them when a
run fits them.

Every run writes the table, one row per parameter, to `model_spec/parameter_table.tsv`. Its columns are the name, the
group, `per`, the protein, site and kinase, the SBML id, the unit, the tags, the physical bounds, the start, and
`estimate` (0 for a parameter fixed because it has no influence on the data). The fit also writes the run's PEtab
problem (`problem/petab_v1`, `problem/petab_v2`), whose `parameters.tsv` uses the same SBML ids.

## Writing your own file

1. Copy the shipped file of the family you want, e.g. `models/distributive.toml`.
2. Change `[mechanism] name`, and `[ptm]` for another modification type. Rename the modification and demodification
   reactions' `kind` to match.
3. Change the rate laws. Each rate may use only the symbols of its scope, and every species it uses must be listed in
   the reaction.
4. Load it to check it: `python -c "from phoskintime.networkmodel.model import mechanism; print(mechanism.load('my_model.toml'))"`.
5. Set `mechanism` and `default_model` in the config, then run `phoskintime validate` before the fit.

The site data are compared with the forms of the file's family whatever PTM the file names. For another PTM type, the
site table (input1) holds that PTM's sites, and the kinase network (input2) holds the enzymes that add it.

## Python interface

| name | use |
|---|---|
| `load(path)` | load and check a file; returns a `Mechanism` (name, family, model_code, ptm, reactions, path, sha256, doc) |
| `builtin(model_code)` | PhosKinTime's own file of a model code |
| `for_run(path, model_code)` | the file of a run: `path`, or the built-in file when empty; refuses another family |
| `resolve_path(value, config_path)` | the absolute path of `[networkmodel] mechanism` |
| `SYMBOLS`, `SPECIES`, `FAMILIES`, `MODELS_DIR` | the symbols per scope, the species symbols, the families with their model codes, the `models/` folder |
