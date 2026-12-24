# Mechanism files

A **mechanism file** declares the reactions of the model and their rate laws, per protein of the network. PhosKinTime
ships one file per model family in `models/`; a run may name its own file instead, for another type of
post-translational modification (PTM) or other rate laws. From the file and the network, PhosKinTime builds the run's
SBML model. Every simulation, fit, profile, posterior and export uses that SBML model.

Tutorial [01. Model creation](../tutorials/01_model_creation.md) walks through a file, the SBML model built from it, and
a file of your own. The ODE system of each shipped family, generated from its SBML model, is on the
[Model equations](equations/index.md) pages.

## The shipped files

| file | `[forms] sets` | family label (model code) | per protein |
|---|---|---|---|
| `models/distributive.toml` | `singletons` | `distributive` (0) | mRNA R, protein P, one form X per site; each site is modified from P and returns to P |
| `models/sequential.toml` | `prefixes` | `sequential` (1) | mRNA R, protein P, a chain P → X₁ → X₂ → … in residue order; X_j has j sites modified |
| `models/combinatorial.toml` | `subsets` | `combinatorial` (2) | mRNA R, one form M_m per modification pattern m (a bit mask over the sites; M₀ is unmodified) |
| `models/saturation.toml` | `singletons` | `saturation` (4) | as distributive, with saturating translation C·R/(1+R) and modification S·P/(1+P) |
| `models/examples/acetylation_mm.toml` | `singletons` | `distributive` (0) | example: lysine acetylation with saturating deacetylation E·X/(1+X) |
| `models/examples/site_weighted_activity.toml` | `singletons` | `distributive` (0) | example T1: S = Σ w c_k K_k a_k, a_k the kinase's activity from its own forms (β-weighted, 1 at t0) |
| `models/examples/tf_site_weighted_activity.toml` | `singletons` | `distributive` (0) | example (#87): TFinput = Σ w a_j / deg, a_j the TF's activity from its own forms (its protein level and β-weighted sites, 1 at t0) |
| `models/examples/tf_site_weighted_activity_tfopt_beta.toml` | `singletons` | `distributive` (0) | the #87 example with TFOpt's β: the TF-level β held, the TF-site β fitted from TFOpt's |
| `models/examples/saturating_drive.toml` | `singletons` | `distributive` (0) | example T2: non-negative drive Σ₊/(1+Σ₋), saturating P/(1+ρP) and E·X/(1+σX) |
| `models/examples/activator_repressor.toml` | `singletons` | `distributive` (0) | example T3: synth = A(1+ρ Σ_act)/(1+Σ_act+Σ_rep), no abs()/piecewise, n = 1, A computed at t0; declares `initial_condition_policy = "data"` |
| `models/examples/activator_repressor_n2.toml` | `singletons` | `distributive` (0) | example T3 with n = 2: Σ (w/deg)(x/Kd_tf)², one Kd per TF |
| `models/examples/activator_repressor_hill.toml` | `singletons` | `distributive` (0) | example T3 with the Hill exponent n set by the user (T2.4): Σ (w/deg)(x/Kd_tf)ⁿ, n = `n_tf` (default 2) |
| `models/examples/delayed_transcription.toml` | `singletons` | `distributive` (0) | example T2.3: the transcription reads the synthesis delayed by a chain of 3 stages, mean delay `tau_tx` (fitted) |
| `models/examples/constant_mrna.toml` | `singletons` | `constant_mrna` | example: the skeleton preset without transcription and mRNA decay (R constant) |

A protein may have any number of sites under `singletons` and `prefixes` (1 + n forms). `subsets` has 2ⁿ forms and
is refused at 63 sites by protein name; the combinatorial model stops much earlier, above 2¹⁶ forms per protein.

The three T examples are the brief's expressiveness targets, not defaults: each declares its own parameter groups
with priors (below) and its header says how it differs from the brief and how it reduces to the distributive model.

**`[forms]`** fixes the state layout: which sets of modified sites a protein can be in, so which species exist and how
the observables are read from them. A protein's total is the sum of its forms, and a site's signal is the sum of the
forms that carry the site. The file fixes the reactions between those species and their rate laws. The family label
is a name for the records (`model_code` in the run settings and the bundle, the SBML model id). No code branches on it.

## Skeleton presets (`skeleton`)

The mRNA → protein skeleton every shipped file declares (transcription of R at `{synth}`, mRNA decay `B·R`,
translation `C·R` into P, protein decay `D·P`, and the groups `A_i`, `B_i`, `C_i`, `D_i` with their bounds) is also a
named preset, `models/skeletons/mrna_protein.toml`. A file takes it with one line instead of writing it out:

```toml
format = "phoskintime-mechanism/2"
skeleton = "mrna_protein"
```

or, to leave reactions of the preset out:

```toml
[skeleton]
preset = "mrna_protein"
without = ["transcription", "mrna_decay"]   # reaction kinds of the preset
```

The preset's reactions and groups come first, in the preset's order, then the file's own. A reaction of the file with
the same kind and scope as a preset reaction takes that reaction's place (saturation's `C·R/(1+R)` translation), and a
`[[parameters]]` entry with the same id takes that group's place, so the θ order is the preset's. A file without
`skeleton` lists every reaction itself, as before.

The four shipped files take the preset: distributive and sequential use it as it is, saturation and combinatorial
redeclare `translation` and `C_i`, and combinatorial leaves out `protein_decay` (its decay is per form). Before
this change they held the skeleton written out; the switch changed no model. Each family compiles from its file and
from its written-out form to the same SBML math, state order, parameter table, right-hand side and Jacobian
(`tests/test_skeleton_equivalence.py`, on the synthetic example's network and a 12-protein invented one), and loads
to the same mechanism (`tests/test_skeleton.py`). The files' sha256 changed, so a run recorded with
`--mechanism models/<family>.toml` before the switch names a changed file (see the changelog). An error in one of
the file's own entries points at its line; one in a preset entry points at the `skeleton` line.

`phoskintime mechanism explain` names a file's preset and its sha256, and the run's bounds record
(`mechanism.skeleton`) does too. Error messages count `[[reactions]] #n` over the merged list, the preset's reactions
first. Example: `models/examples/constant_mrna.toml`, the distributive model without transcription and mRNA decay, so
each R stays at its initial amount and the stoichiometry has one conservation law per protein (`{R_<gene>: 1}`);
`B_i` is then read by nothing and `phoskintime mechanism check` warns about it.

## What the file does not declare

The network is the same for every mechanism. PhosKinTime builds it from the inputs
(`phoskintime.networkmodel.exchange.sbml.make_plan`): the edges (the KinOpt weights W of each site's kinases, the
TFOpt weights of each gene's TFs), the kinase drives K_k(t) = c_k · PCHIP(kinase fold changes) (or c_k times the
file's `[[inputs]]`), and the initial state of every species. A file adds species of its own with `[[species]]`
(below: Declared species).

What is computed from the network the file declares: the derived quantities (`[[assignments]]`: the inflow S of each
site, the TF input and the synthesis rate `synth`), the parameters (`[[parameters]]`) and what the data layers
measure (`[[observables]]`).

## Derived quantities (`[[assignments]]`)

An assignment is an SBML assignment rule, one per protein, site, kinase or the model (`per`). The shipped files write
v0.7.1's six; a file without the section gets the same:

```toml
[[assignments]]
id = "K"                   # Kt_<kinase>: the kinase's activity, read by S as {K}
per = "kinase"
formula = "{ck} * {drive}"

[[assignments]]
id = "S"                   # S_<gene>_<site>: the site's kinase inflow
per = "site"
formula = "sum(site_kinases, ({w}) * {K})"

[[assignments]]
id = "Ptotal"
per = "protein"
formula = "sum(forms, {state})"

[[assignments]]
id = "TFinput"
per = "protein"
formula = "(sum(regulators, ({w}) * {driver})) / ({deg})"

[[assignments]]
id = "q"
per = "protein"
formula = "{TFinput} / (1 + abs({TFinput}))"

[[assignments]]
id = "synth"               # read by the transcription reaction ({synth})
per = "protein"
formula = "piecewise({A} * (1 + {tf_scale} * {q} / (1 + {q} + 0.000001)), geq({q}, 0), {A} / (1 + {tf_scale} * abs({q})))"
```

The formula is SBML infix. `{name}` is a placeholder for the scope: the entity (`{gene}`, `{site}`, `{kinase}`), the
parameters by their SBML name (`{A}`, `{Dp}`, `{tf_scale}`), the assignments by id (`{TFinput}`), the species `{R}`
and `{P}` (or `{M0}` for `subsets`) and, per protein, `{deg}` (the sum of abs(w) over the gene's TFs). The rate laws
read the same names, so a new assignment is available to them as `{id}`.

`sum(<set>, <term>)` and `prod(<set>, <term>)` run over the network's edges; an empty sum is `0`, an empty product
`1`. A sign filter keeps the positive or negative weights: `sum(regulators[w > 0], ...)`.

| Set | Scope | Placeholders of the term |
|---|---|---|
| `site_kinases` | site | `{w}`, `{abs_w}`, `{K}` (the kinase's activity, the assignment K), `{kinase}` |
| `regulators` | protein | `{w}`, `{abs_w}`, `{driver}` (the TF's activity), `{source}`, `{tf.<id>}` (the TF's own parameters and assignments) |
| `forms` | protein (and site) | `{state}` |
| `site_forms` | site | `{state}`: the forms that carry the site |
| `sites` | protein | `{site}`, `{x}` (the site's occupancy), `{x0}` (its initial amount), the site's own parameters and assignments |

In `site_kinases`, `{kinase.<id>}` is the per-protein assignment `<id>` of the kinase's own protein when the kinase is
a protein of the model, else `1`. Per protein, `{R0}`, `{P0}` and `{Ptotal0}` are the initial amounts of the
mRNA, of the first form and of all forms, and per site `{x0}` that of the forms carrying the site. They are SBML
parameters with an initial assignment to the species, created only when a formula reads them, so they are the
model's own initial state under every `initial_condition_policy` (the data's, or the rest point's): a ratio such as
`{Ptotal} / {Ptotal0}` is 1 at t0.

An assignment per protein or site may take `where = "kinase"`: it exists only for the proteins that are kinases of
the network (and their sites), and `{protein.<id>}` / `{kinase.<id>}` read it there (example T1's `act`).
`where = "tf"` keeps the proteins that are TFs of the network instead.

In the terms of `sum(regulators, ...)`, `{tf.<sbml>}` is the regulator's own per-protein parameter (a group per
protein, or one with `where = "tf"`): example T3 n = 2 divides each TF's activity by its own Kd, `({driver} / {tf.Kd})^2`.
`{tf.<id>}` is also the regulator's own per-protein assignment `<id>` (as `{kinase.<id>}` in `site_kinases`), so a
TF's targets can read an activity the file computes from the TF's forms: `tf_site_weighted_activity.toml` (#87)
declares `tfact` with `where = "tf"` and writes TFinput as `sum(regulators, ({w}) * {tf.tfact}) / {deg}`. A parameter
and an assignment of the same id are refused. The kinase → TF-site edges that make such a TF a substrate come from
the network (#87 task 1).

K is the kinase's activity. Its scope holds the kinase's parameters (`{ck}`), `{drive}` (the `kinase_drive`
input: the PCHIP through the kinase's data, or the file's `[[inputs]]`), `{kinase}` and, when the kinase is a protein
of the model, `{protein.<id>}`: that protein's per-protein assignment `<id>`. `if_protein(a, b)` is `a` for a kinase
that is a protein of the model and `b` for the others, chosen when the model is compiled, so a modelled kinase can be
driven by its own forms and the others by their data:

```toml
[[assignments]]
id = "K"
per = "kinase"
formula = "{ck} * if_protein({protein.act}, {drive})"
```

K must keep `{ck}` as a factor (inhibit and knockout experiments scale it) and cannot read `{K}`. In the SBML model
the drive is the species `K_<kinase>` and the activity the rule `Kt_<kinase>`. The Python-side checks that read the
drive (the reversibility check of a signed drive, `var(kinase_drive)` in the bound rules, the zero-influence test)
still read `c_k` times the drive.

A file that declares one of the six ids replaces it; other ids add assignments. K, S and synth must exist. With the
weight-smoothing λ fitted (`weight_smoothing_estimate`), v0.7.1's S and TFinput are rewritten to the blend
`W(λ) = W0 + λ (W1 − W0)`; a file's own S or TFinput writes it itself. The edge sets then run over the edges of both
targets, each with `{w0}` and `{w1}` (`{w}` is the weight at the fitted λ), `{lambda_kin}` and `{lambda_tf}` are the
λ, and `{deg}` is TF(λ)'s degree (Σ |w0 + λ (w1 − w0)|, 1 below 1e-12). A file's own S or TFinput that does not read
its λ stops with an error (the λ would have no effect):

```toml
[[assignments]]
id = "S"
per = "site"
formula = "sum(site_kinases, ({w0} + {lambda_kin} * ({w1} - {w0})) * {K})"
```

The post-run tables read S and K from the SBML model, so they follow
the file's formulas: `S_rates_picked.csv` (S at the kinase knots) and the steady-state summary (`steady_state_S_all.csv`,
the `Kt` column of `steady_state_kinase_drive.csv`). The per-edge columns of the steady-state summary
(`phospho_drive_sum`, the dominant kinase per site) are W times the model's Kt, which is a site's inflow only for
v0.7.1's S. The insights read W as network structure only.

### Delays (`delay`)

An assignment may be its formula delayed in time (T2.3, #83): add `delay = { mean = "<formula, min>", stages = N }`.
The value u(t) of the formula then passes through N first-order stages (the linear chain trick),

    dz_1/dt = k (u - z_1),   dz_i/dt = k (z_(i-1) - z_i),   the assignment = z_N,   k = N / mean,

so the assignment is u delayed by a gamma-distributed lag of mean `mean` and variance mean²/N. Each stage starts at
u(t0), so a quantity at rest at t0 stays at rest. The stages are SBML rate rules on parameters `<id>_<entity>_d1` ..
`_d<N>`: the model stays a system of ODEs, which every engine and the PEtab export simulate. SBML's `delay()` is not
used, because libroadrunner refuses it ("Unable to support delay differential equations") and AMICI does not simulate
it either.

```toml
[[reactions]]
kind = "transcription"
per = "protein"
products = ["R"]
modifiers = "regulators"
rate = "{synthDelayed}"            # the mRNA is made at the synthesis rate of a moment ago

[[assignments]]
id = "synthDelayed"
per = "protein"
formula = "{synth}"
delay = { mean = "{tau_tx}", stages = 3 }
unit = "per_min"

[[parameters]]
id = "tau_tx"
per = "global"                      # one delay for every gene; per = "protein" gives one per gene
sbml = "tau_tx"
unit = "min"
bounds = { lower = "0.1", upper = "240" }
value = 10.0
prior = { family = "lognormal", center = 10.0, width = 1.5, source = "..." }
```

`stages` is a whole number from 1 to 50, fixed by the file: each stage is one more state per entity, and a larger N
gives a sharper lag (N → ∞: a fixed delay). `mean` is a formula (a group the fit estimates, as above, or a number
in min); the group's unit is `min`. K cannot be delayed (inhibit and knockout experiments scale it): delay an
assignment that reads it. `models/examples/delayed_transcription.toml` is the complete file.

## Using a file in a run

```toml
[networkmodel]
mechanism = "models/examples/acetylation_mm.toml"

[networkmodel.models]
default_model = "distributive"   # ignored when mechanism is set: the file is the model
```

- Empty `mechanism` (the default) uses `models/<default_model>.toml`.
- A relative path resolves against the config file's folder first, then the working directory, then the repository
  root (the other input paths of `config.toml` resolve against the config file's folder only;
  [Configuration reference](configuration.md#how-relative-paths-are-resolved)).
- A file named in `mechanism` is the model (v0.7.4): `default_model` only chooses PhosKinTime's own file when
  `mechanism` is empty. A file with a shipped family label sets the run's family (a `default_model` that names another
  one is ignored with a warning). A file with its own label (`family = "mine"`) is used as it is, and must declare
  its `[[parameters]]`, each with its bounds and start `value`.
- `--mechanism <file>` on the command line overrides the config's file; its shipped family label, if it has one, must
  be the config's family (the run's model code is fixed when the config is read).
- The command line takes `--mechanism <file>`.
- The library takes `api.problem(config, ["--mechanism", file])`, which builds the estimation problem without fitting.
- When `mechanism` is set, the run records the file and its sha256 in `model_spec/spec.json`, and a rebuild of the run
  (profiles, posterior, exports) fails if the file has changed since. A run with an empty `mechanism` records no file;
  the SBML model's notes name the built-in file and its sha256.

## Format `phoskintime-mechanism/2`

```toml
format = "phoskintime-mechanism/2"

[mechanism]
name = "distributive"
family = "distributive"     # a label (records, SBML model id); default: the name
doc = "mRNA -> protein -> one form per modified site (distributive)"
# initial_condition_policy = "data"   # optional: the start the formulas need (per_layer | data | steady_state_all);
#                                     # used when the run leaves initial_condition_policy at its default

[forms]
sets = "singletons"         # singletons | prefixes | subsets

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
| `per` | the scope the reaction is repeated over: `protein`, `site` (forms `singletons` and `prefixes`), or `state` and `state_site` (forms `subsets`); `form` and `move` for every table (generated forms: `protein`, `form`, `move` only; below); `global`: once per model, on the file's declared species (below: Declared species) |
| `move`, `ptm`, `from_state`, `to_state` | `per = "move"` only: which moves (`modify` or `demodify`, required), of which PTM type and between which states |
| `when` | `state_site` only, and required there: `bit_clear` (the site is unmodified in the pattern) or `bit_set` |
| `reactants`, `products` | lists of species symbols of the scope |
| `modifiers` | `"regulators"` (the protein's TF regulators), `"site_kinases"` (the site's kinases) or a list of species symbols |
| `rate` | an SBML Level 3 infix formula with `{symbol}` placeholders of the scope |
| `reversible_if_signed_drive` | `true`: the SBML reaction is marked reversible when the site's fitted drive S is negative somewhere |
| `sbo`, `go` | the reaction's SBO term and GO biological process (annotations in the SBML model) |

### Symbols per scope

| scope | symbols |
|---|---|
| `protein` | `gene`, `R`, `A`, `B`, `C`, `D`, `E`, `synth`, and `P` (`singletons`, `prefixes`) or `M0` (`subsets`: the unmodified pattern) |
| `site` | the protein symbols, `site`, `X` (the site's form), `S` (its inflow), `Dp`, `prev` (the form without this site: the previous form of the chain for `prefixes`, `P` for `singletons`) |
| `state` | the protein symbols, `m` (the pattern index), `M` (its form), `D_state` (D plus the Dp of the pattern's modified sites) |
| `state_site` | the state symbols, `site`, `S`, `Dp`, `M_to` (the pattern with the site's bit flipped) |

| `global` | the file's global parameter groups and global assignments, and its declared species |

The species symbols are `R`, `P`, `M0`, `X`, `prev`, `M` and `M_to`, and the ids of the file's `[[species]]` (every
scope); the others are parameters, assignments or labels.

### What the loader refuses

`phoskintime.networkmodel.model.mechanism.load` raises `MechanismError`, naming the file and the reaction, for:

- an unknown key, a `format` other than `phoskintime-mechanism/2` (a format-1 file: see the converter below), a
  family label that is not an identifier, or a missing or unknown `[forms] sets`;
- a missing or empty `[ptm]` entry;
- a scope that the forms do not have, or `when` missing or misplaced;
- a rate or assignment formula outside the formula language (below), with the column of the error;
- an unknown symbol in a rate;
- a species in a rate that the reaction does not list as reactant, product or modifier (a declared species is
  added as a modifier instead);
- a `global` reaction in a file without `[[species]]`, one that changes no declared species, or one that lists a
  protein's species or `"regulators"` / `"site_kinases"`;
- two reactions of the same kind in the same scope;
- a file with no reaction of the `[ptm]` modification kind whose modifiers are `"site_kinases"`. The kinases' inflow S
  must drive the modification.

### The formula language

Rate laws and `[[assignments]]` formulas are read by PhosKinTime's own parser
(`phoskintime.networkmodel.model.formula`), and so is every formula written into the SBML model.

- Operators: `+ - * / ^`, unary `-`, and the comparisons `< <= > >= == !=` (in set filters such as `[w > 0]`).
- Functions: `abs exp ln log10 sqrt pow min max piecewise lt leq gt geq eq neq and or not`, and the symbol `time`.
- In templates only: `{placeholders}`, `sum(set[filter], term)` / `prod(...)` over an edge set, and `if_protein(a, b)`.
- `log` is refused: SBML's `log(x)` is base 10 and the bound rules' `log` is natural, so a formula says `ln` or
  `log10`.
- Named functions: the built-in `hill(x, K, n)` = x^n / (K^n + x^n), `rep_hill(x, K, n)` = K^n / (K^n + x^n) and
  `mm(x, K)` = x / (K + x), and the file's own:

```toml
[[functions]]
id = "sat"
args = ["x", "K"]
formula = "x / (K + x)"            # reads only its arguments; may call the built-in functions and those above it
doc = "saturation"
```

A named function a formula calls is written into the SBML model as a `functionDefinition` (a `lambda`), together
with the functions it calls; the others are not written. A function may not read `time` or a model symbol, and it may
not call itself or a function defined below it (so there is no recursion). For analysis, SymPy expands each call.

An error gives the column and a caret under the formula:

```
models/my.toml: [[reactions]] #4 (protein_decay): rate: log(...) is not in the language: use ln (natural logarithm)
or log10: SBML's log(x) is base 10, the bound rules' log natural at column 1
    log({D}) * {P}
    ^
```

The parser builds an exact syntax tree. The SBML model is written from that tree's order-preserving text: every
operation keeps its operands, their order and its kind (`a - b` stays a subtraction, `a / b` a division, a number its
literal), so the MathML is the one the formula means and no emitted rate law is simplified. SymPy objects, built with
`evaluate=False`, come from the same tree for analysis only (`to_sympy`): SymPy has no subtraction or division node,
which is why the SBML text is not printed from SymPy. Randomised tests check that the printer and the parser are
inverse and that libsbml reads the printed text as the intended grouping.

`phoskintime.networkmodel.model.symbolic` analyses a compiled model (an export plan) in SymPy, for analysis only:
`rate_laws(plan)` (assignment rules substituted), `rhs(plan)`, `jacobian(plan, cse=...)` and `positivity(plan)`.
The Jacobian is opt-in because SymPy slows down beyond about 10⁴ rate-law terms: above `max_terms` it is refused. The
positivity report gives each reaction "proved", "negative" or "cannot prove" (`piecewise`, `abs`, signed weights)
for positive species and parameters. It is a report, not an error.

## Generated forms (`[[site_groups]]`)

Instead of `[forms] sets`, a file may let PhosKinTime **generate** a protein's forms from its PTM types and site
groups (`phoskintime.networkmodel.model.form_table`). The shipped files keep `sets`; their forms, ids, state order
(`state_order_sha256`), SBML and objective are unchanged. `sets` and `[[site_groups]]` exclude each other.

### PTM types (`[ptm.<type>]`)

A PTM type lists the states of a site, the first one unmodified:

```toml
[ptm.methyl]
states = ["me0", "me1", "me2", "me3"]
moves = "chain"     # me0 <-> me1 <-> me2 <-> me3; default "star": the unmodified state <-> each other state
```

A file without PTM types has binary sites (states `unmodified`, `modified`). `[ptm] name`, `modification` and
`demodification` keep their meaning: the reaction kinds of the up and down moves.

### Site groups and their orders

```toml
[[site_groups]]
id = "lysines"
ptm = "methyl"          # a PTM type of the file; default: binary
residues = ["K"]        # or sites = ["K_4", "K_9"]; neither: the sites no other group takes
order = "independent"   # exclusive | sequential | combinatorial | independent
initial = "single_site" # single_site | chain | independent_product; default by order (below), required for independent
```

Every site of a protein belongs to exactly one group (`proteins = [...]` limits a group to some proteins). The
order says which forms of the group's sites exist:

| order | forms of the group | shipped equivalent | default `initial` |
|---|---|---|---|
| `exclusive` | at most one site modified | `singletons` (distributive, saturation) | `single_site` |
| `sequential` | a site moves only when the sites before it are at their last state and the ones after it unmodified | `prefixes` (sequential) | `chain` |
| `combinatorial` | every combination; crosstalk may link the sites | `subsets` (combinatorial) | `single_site` |
| `independent` | every combination; no crosstalk rule reads two sites of the group (checked) | – | none: the group must state `initial` |

A protein's forms are the product of its groups' forms. Each form is a digit per site (the index of its state), and
its **code** is the mixed-radix number of the digits, the first site the least significant digit; for binary sites
the code is the bit mask of the modified sites. A protein's forms are in the order of their codes, after its mRNA.

**Ids.** A generated form is the species `F_<gene>_<code>` (`F_H3_9`: K_4 in me1 and K_9 in me2 for two four-state
lysines, 9 = 1 + 4·2). Its SBML name lists the modified sites (`K_4:me1 K_9:me2`; `unmodified` for code 0); `ExportPlan.form_states` holds
them. The shipped sets keep `P_<gene>`, `X_<gene>_<site>` and `M_<gene>_<mask>`. A model with generated forms writes
`forms.tsv` beside its `model.xml` (one row per form and site: id, code, position, name, site, PTM type, state, digit),
and its run bundle is written in contract 1.4, with that table as `forms` ([Run bundle](bundle.md)).

**Initial state.** The data give each site's modified fraction at t0 (the site's marginal). `single_site` puts a
site's mass on the form with that site alone in its first modified state (v0.7.1's rule of the singletons and
subsets families); `chain` is the sequential
family's rule (binary sites only); `independent_product` multiplies the sites' fractions (`combinatorial` and
`independent` only). Several groups on one protein: the product of the groups' fractions. An `independent` group has
no default rule: a file whose independent group does not state `initial` is refused, at the line of its `order`,
with the allowed values and the line to add (owner decision; the example files state it).

**Size.** At most `[forms] max_forms_per_protein` forms per protein (default 4096) and `max_states` states per model
(default 100000). The error names the protein, the group and an order that would shrink it.

### Reactions per form and per move

Two scopes repeat a reaction over a generated table (the shipped sets have them too, with the same reactions):

| scope | symbols |
|---|---|
| `form` | the protein symbols, `form` (the form), `code`, `D_form` (D plus the Dp of the form's modified sites) |
| `move` | the form symbols, `site`, `S`, `Dp` (the moving site's), `from`, `to` (the forms before and after the move) |

A `per = "move"` reaction needs `move = "modify"` or `"demodify"` and may select moves by `ptm`, `from_state` and
`to_state`:

```toml
[[reactions]]
kind = "methylation"
per = "move"
move = "modify"
ptm = "methyl"          # optional
reactants = ["from"]
products = ["to"]
modifiers = "site_kinases"
rate = "{S} * {from}"
```

The protein scope's `P` (and `M0`) is the first form, the unmodified one. A file written with `form` and `move` in
place of `site`, `state` and `state_site` gives the shipped families' right-hand sides (checked symbolically for
all four in `tests/test_form_generator.py`).

### Crosstalk (`[[crosstalk]]`)

A rule selects the moves of one site and changes them:

```toml
[[crosstalk]]
site = "S_2"
move = "modify"                  # modify | demodify; to_state = "..." narrows it
requires = { S_1 = "modified" }  # the move exists only in forms with S_1 modified
rate = "{k_prime} * {S} * {from}"  # optional: the move's own rate (the move scope's symbols)

[[crosstalk]]
site = "S_1"
move = "demodify"
forbid = { S_2 = "modified" }    # no move while S_2 is modified
```

A condition is a state name, `modified`, `unmodified`, or a list of them. A rule applies to the proteins with all
the sites it names (`proteins = [...]` narrows it). `rate` replaces the rate of the reaction of `kind` (default the
`[ptm]` modification or demodification kind) for the moves the rule selects. The forms are the ones reachable from
the unmodified form (breadth first): with the rules above, protein A with S_1 and S_2 has the forms unmodified, S_1
and S_1+S_2, not S_2 alone.

### Observing a state

The phospho layer's value `sum(forms where site == <state>)` is a site's signal in one state (`me3`: the forms with
the site trimethylated); `sum(forms_with_site)` is `sum(forms where site == modified)`, every modified state. The
state must be a state of the file's PTM types (checked when the file is loaded).

A row of the MS input may name a **State** (column `State`, next to `Psite`): `me2` (the row's site in me2), `K_4:me2`
(another site) or `S_15:modified+T_18:modified` (several sites at once). That row is fitted to the sum of the forms of
its pattern (its own series: scaled by its own first value and baseline, as every row); an empty State is the site's marginal, as before. The State rows are
in the objective and its residual table (series `<series>|<n>`, n the number of the row's pattern). `model_trajectories.csv`
has them after the marginal rows, with their pattern in the column `state_pattern` (`K_4:me2`; the objective's own
predictions), and the run bundle gives each its own state `<protein>_<psite>|<pattern>` (contract 1.4). The
residual figure, the Fréchet distances and the goodness of fit cover the marginal rows only, and the State rows do
not set the initial state.

#### A State with no mass at its reference (`[[observables.states]]`)

A State row is a fold change of its pattern over the phospho baseline time. When the data initial state gives the
pattern no mass there (`me2` under `initial = "single_site"`, which puts a site's initial mass on me1), the
denominator would be `fc_floor` and the row would predict about 10¹⁰ times the model value. Such rows are refused
when the problem is built (KNOWN_ISSUES V55, owner decision): the error lists every offending protein, site, State
and pattern with the reference time, and the fixes. There is no warning-only path and no default other reference.
The check reads the data initial state, so it applies when the phospho baseline is the first time (the default)
and under `initial_condition_policy = "data"`; under `steady_state_all` the start is the rest point of θ.

The fix the file can state: give the rows of that State another reference, under the phospho `[[observables]]`
entry:

```toml
[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
normalise = "fold_change"            # the marginal rows, and every State without an entry, as before

[[observables.states]]
state = "me2"                        # the State as the MS input writes it (me2, K_4:me2, S_15:modified+T_18:modified)
normalise = "relative"               # relative | absolute | none
reference = "sum(forms)"             # relative only: sum(forms) (the protein) or R (the mRNA), at the same time
```

An entry applies to the rows whose pattern it names: `me2` covers a row `me2` at any site and a row `K_4:me2` at
K_4. `relative` is the pattern over another layer's value at the same time (both floored, as a layer's `relative`);
`absolute` and `none` are the value itself (`absolute` needs unscaled data, as for a layer). The keys and checks are
the layer's `normalise` and `reference`; a reference time per State is not offered, because the data of a State are
scaled to their own first value (`scaling_method = "fc_start"`), so another time would contradict them (the rule of
a layer's `baseline`). Only a plain fold change leaves its baseline rows out of the likelihood, so these rows all
count. The objective, the residual table, the State series of `model_trajectories.csv` and the PEtab export read
the entry (`tests/test_state_reference.py`); the posterior ensemble's series are the marginal ones, as before, and
a model without data has no State rows. The other fixes: an initial rule that seeds the state
(`[[site_groups]] initial`), or removing the rows.

### What reads generated forms

The SBML and PEtab exports, the run bundle (contract 1.4), the SBGN maps (each site's state variable shows its
state, `me2`), the time-resolved export with its fluxes, the posterior ensemble, the steady-state summaries, design
files and the Explorer all read a generated table. The steady-state summary's `P_unphos_ss` is the
unmodified form and `P_phos_ss` every other form. The Explorer and the exported web app list each form by its SBML
name (`H3 K_4:me1 K_9:me2`, in the States group), and a site's curve (`Xsite_<gene>_<site>`) is the sum of the
forms that name the site, as in the fit.

### Examples

| file | what it shows |
|---|---|
| `models/examples/methylation_chain.toml` | `[ptm.methyl]` me0..me3 with `moves = "chain"`, one `independent` group: 4^n forms per protein |
| `models/examples/primed_site.toml` | binary `combinatorial` sites, S_2 primed by S_1 (`requires`, its own rate `k_prime`) and S_1 protected while S_2 is modified (`forbid`) |
| `models/examples/two_site_groups.toml` | two PTM types on one protein: lysines (`residues = ["K"]`, me0..me2, `independent`) and phosphosites (`sequential`, `initial = "chain"`) |

Each loads, builds, writes SBML and simulates in `tests/test_form_generator.py`; the methylation chain's right-hand
side is checked there against one written by hand.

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

[parameters.bounds]   # the same as bounds = { lower = ..., upper = ... }, which TOML keeps on one line
lower = "B_i.lower * R_lo / if_else(tf_edges > 0, 1.0 + tf_scale.upper / 2.0, 1.0)"
upper = "B_i.upper * R_hi / if_else(tf_edges > 0, 1.0 / (1.0 + tf_scale.upper), 1.0)"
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
group. These are the run's bounds; the run records the rules and their values in `model_spec/spec.json` (`bounds`).
The shipped files' rules equal v0.7.1's `calculate_bio_bounds` bit for bit; until v0.7.3 every run also compared them
with it, and since v0.7.4 that function is the tests' parity reference only (`tests/reference_bounds.py`).

## Per-parameter bounds (`[[bounds]]`)

The rules of `[[parameters]]` give one box per group. `[[bounds]]` entries change the box of single parameters, or hold
them at a value (`fix`). Every entry needs a `reason`:

```toml
[[bounds]]
symbol = "E"                                   # the group's SBML name, or its id (E_i)
lower = "1e-4"
upper = "5"
reason = "dephosphorylation faster than 5/min not plausible here"

[[bounds]]
symbol = "E"
select = { protein = ["TP53", "MDM2"] }        # keys are AND-ed; a list is OR-ed
upper = "2"                                    # one side only: the other is inherited
reason = "..."

[[bounds]]
symbol = "Dp"
select = { edge = { kinase = "AKT1" } }        # the sites AKT1 phosphorylates (an edge in the weight matrix)
upper = "0.2"
reason = "..."

[[bounds]]
id = "B_TP53"                                  # one parameter: its SBML id or its name (B_i[TP53])
fix = 0.05                                     # held at 0.05: not estimated, no prior term
reason = "..."
```

| selector | selects |
|---|---|
| `protein` | the parameters of these proteins (for a per-kinase group: the kinase) |
| `site` | site parameters of these sites (`S15`, or `TP53_S15`) |
| `kinase` | per-kinase parameters of these kinases |
| `id` | a glob on the SBML id (`Dp_TP53_*`) |
| `id_regex` | a regular expression on the SBML id (`^E_(TP53|MDM2)$`) |
| `tag` | the groups with these tags |
| `edge = { kinase = ... }` | site parameters whose site has an edge from these kinases |

Values are numbers, or expressions in the bound-rule vocabulary (above) and `<group>.lower` / `<group>.upper` (the
rule's box). For a large network the same can come from a table, `[networkmodel] bounds_table = "bounds.csv"`, with
the columns `id, lower, upper, fix, reason`. A row whose `id` is exact names one parameter. A glob (`*`, `?`, `[`) or
`re:<regex>` selects by SBML id.

Precedence, per side: an `id` entry (instance) over a `select` entry (selector) over a `symbol`-only entry (symbol)
over the rule. At equal level a table row wins over the file. A bound at a more specific level than a `fix` replaces
it, and the other way round.

These are errors:

- an entry or row that matches no parameter;
- two entries of the same level and source that give one parameter different values;
- lower ≥ upper after resolution;
- a fix that is not > 0 (θ is log / softplus);
- a fix and bounds for one parameter at the same level.

A start value outside a narrowed box is moved to its nearer edge (logged). The run records each entry and what it
matched, the table's path and sha256, and every changed parameter in `metadata.json` (`bounds_overrides`) and in the
problem's specification (`model_spec/spec.json`, `bounds.overrides`). A fixed parameter is listed in
`zero_influence.fixed_by_bounds`, not among the parameters without data influence.

`phoskintime bounds show <config> [--mechanism FILE] [--bounds-table FILE] [--changed] [--out bounds.csv]` prints
the resolved table without fitting: parameter, lower, upper, fixed, level, source and reason.

## The parameter table

The same `[[parameters]]` entries say what each group is. PhosKinTime reads them as the model's parameter table
(`phoskintime.networkmodel.model.parameter_table`). Code that names, groups or selects parameters asks the table
instead of listing groups itself:

| key | meaning |
|---|---|
| `per` | what one parameter of the group belongs to: `protein`, `kinase`, `site` (named `<protein>_<site>`) or `global` (one parameter) |
| `sbml` | the SBML id: a prefix (`A` gives `A_<gene>`, `Dp` gives `Dp_<gene>_<site>`), or the full id of a `global` group |
| `unit` | `per_min`, `dimensionless` or `min` (a time, such as a delay's mean) |
| `tags` | what the group is, e.g. `rate`, `decay`, `synthesis`, `kinase_gain`, `nonnegative` |
| `label` | a short name for tables and the app |
| `parameterisation` | optional: the group's own optimiser coordinate, `log`, `softplus` or `logit` (see below) |
| `interval` | with `parameterisation = "logit"`: `[a, b]`, 0 ≤ a < b |

The file's order is θ's order, and θ holds only the groups the file declares. The shipped files keep v0.7.x's order
(`A_i`, `B_i`, `C_i`, `D_i`, `E_i`, `c_k`, `tf_scale`, `Dp_i`), so their θ is v0.7.x's. A file may leave a preset
group out, as long as no rate, assignment or initial formula reads it. Otherwise the loader refuses the file and
names the line:

```text
my_model.toml:45: [[reactions]] #3 (translation): rate reads {C} (C_i), a parameter group the file does not
declare; add its [[parameters]] entry (copy it from models/skeletons/mrna_protein.toml) or change the rate
```

Parameters are named `<group>[<entity>]` (`A_i[EGFR]`, `Dp_i[EGFR_Y_1068]`), or by the group's id for a global
group. Old runs are read by these names (`model.theta_v07` has v0.7.x's layout and `remap`). These code paths read
the tags:

- an `inhibit` or `knockout` perturbation scales the group tagged `kinase_gain`;
- a `knockdown` scales the group tagged `synthesis`;
- a sensitivity analysis keeps the groups tagged `nonnegative` at or above zero;
- a `set:<group>@<entity>` perturbation may name any group per protein or per kinase.

The weight-smoothing strengths `lambda_kin` and `lambda_tf` are not mechanism parameters. The table adds them when a
run fits them.

### A group's own parameterisation

The optimiser works in a raw coordinate θ, and the model reads the physical value k. By default every group uses
the run's `[networkmodel] parameterisation`: `softplus` (k = ln(1 + e^θ)) or `log` (k = e^θ). A group can choose its
own:

```toml
[[parameters]]
id = "rho"
per = "protein"
sbml = "rho"
unit = "dimensionless"
parameterisation = "logit"      # k = a + (b - a) / (1 + exp(-θ))
interval = [0.0, 200.0]         # its bounds must lie strictly inside, so the raw bounds are finite
bounds = { lower = "1e-8", upper = "1e2" }
value = 1.0                     # the start of the fit (a file's own group needs one, and a prior)
prior = { family = "lognormal", center = 1.0, width = 2.0, source = "where the prior comes from" }
```

The coordinate changes only how the optimiser moves. The model, the bounds and the priors are in physical values,
so the objective at the same physical values is the same (`tests/test_named_parameters.py` checks this on the T2
example). Model parameters are positive, so a logit interval starts at 0 or above. The run records the coordinates
in `model_spec/spec.json` (`coordinates`), and profiles, posterior samples and plots read them from there. PEtab has
no logit scale: the PEtab export keeps each parameter's prior scale (log).

### A file's own parameter groups

After the eight, a file may declare groups of its own. Each needs bounds, a start `value` and a `prior` in the schema
of a priors file's `[group.<id>]` entry:

```toml
[[parameters]]
id = "rho"
per = "protein"
sbml = "rho"                       # rho_<gene>; the rate laws and assignments read it as {rho}
unit = "dimensionless"
tags = ["saturation"]
label = "saturation of the kinase inflow"
bounds = { lower = "1e-6", upper = "10" }
value = 0.1                        # the start of the fit
prior = { family = "lognormal", center = 0.1, width = 2.0, source = "where the prior comes from" }
```

Such a group joins θ after the eight (and after the weight-smoothing λ when a run fits it), so the shipped groups
keep their positions. The System carries it as an attribute like the eight (`sys.rho`), the SBML model has one
parameter per entity, the PEtab problem estimates it, and its prior is the file's: a priors file that names the
group as well is refused. The eight shipped groups take a `value` too (v0.7.4: the start of the fit, which was a
constant in Python before) but no `prior` (theirs comes from the run's priors file): a number > 0, `"design_geomean"`,
or for `c_k` (per kinase) `"kinopt_beta_or_one"`, KinOpt's kinase-level β of the kinase, 1.0 without one, at least
0.01. The shipped files write v0.7.3's starts (A_i 1, B_i 0.05, C_i 0.5, D_i 0.05, E_i 1, Dp_i 0.1, tf_scale 1,
c_k `"kinopt_beta_or_one"`); an entry without `value` takes its family's shipped file's, and a file with a family
label of its own gives every group one. `ck_prior_centre = "design"` still starts c_k at its design geomean. The per-protein summary tables of a run (`run.export`) list the eight; the parameter table, the θ
tables, the SBML model and the PEtab problem list every group. A model without data (`phoskintime build`) needs a
value for the group like for the eight.

Three more keys of a file's own group:

- `where = "kinase"` (per protein or site): the group has values only for the proteins that are kinases of the
  network and their sites. `where = "tf"`: only for the TFs of the network (the regulators of the TF edges).
  `where = "no_kinase"` (per site): only for the sites whose kinase weights are all zero, under
  `sites_without_kinase = "basal"` (KNOWN_ISSUES N32). A network without such a site has no parameter of the group
  (not in θ, no bounds, no prior entry).
- `value = "design_geomean"`: every entity starts at the geometric middle of the group's design bounds,
  sqrt(lower · upper), the centre of a `center = "design_geomean"` prior, so the start lies inside the bounds on every
  observation grid (the shipped `k_basal`, owner decision 2026-12-22).
- `value = "kinopt_beta"`: the values come from the run's KinOpt workbook ("Beta Values"): per protein or kinase the
  kinase-level row (empty Psite), per site the row of the kinase's own phosphosite (0 without one). The run needs the
  workbook.
- `value = "tfopt_beta"`: the same from the run's TFOpt workbook ("Beta Values", #87): per protein the TF-level row
  (empty PSite), per site the row of the TF's own phosphosite (0 without one). For groups with `where = "tf"`; the run
  needs the workbook. `tf_site_weighted_activity_tfopt_beta.toml` holds the TF-level β and fits the site β from
  TFOpt's.
- `estimate = false`: the group is a model constant, not a parameter of the fit (it is not in θ and takes no prior);
  the run log and `metadata.json` (`zero_influence.held_by_mechanism`) name it. Its values may be signed, as KinOpt's
  β are. A fitted group from `kinopt_beta` or `tfopt_beta` starts at max(|β|, 1e-12), its θ coordinate being positive. A held
  number needs `value_source`, its provenance label with the fields
  ([labels](#where-a-value-comes-from-provenance-labels)), e.g. `value_source = { label = "literature",
  reference = "doi:10.1000/xyz" }`: there is no default. `value = "kinopt_beta"` / `"tfopt_beta"` is `from_tool` and takes none.
- `initial = "<formula>"` (per protein): the group is computed at t0 by the formula, an SBML initial assignment per
  protein, instead of estimated. The formula reads the protein's scope (its parameters, assignments, `{R0}`, `{P0}`)
  and not the group itself. The group keeps its place in θ's layout and is held at its start value; the model's value
  is the initial assignment's. It is recomputed from the current parameters at every simulation start. The run log
  and `metadata.json` (`zero_influence.derived_by_mechanism`) name it. The group takes no `value`, `prior` or
  `estimate`. Example T3 computes A so that the mRNA is at rest at t0,
  `initial = "{B} * {R0} * (1 + {ACT} + {REP}) / (1 + {rho_tx} * {ACT})"`.

#### The basal rate of a site without kinase inflow (`k_basal`)

The four shipped files declare one group of their own after the eight (owner decision N32, 2026-12-21):

```toml
[[parameters]]
id = "k_basal"
per = "site"
where = "no_kinase"                # only the sites whose kinase weights are all zero
sbml = "kb"                        # kb_<gene>_<site>
unit = "per_min"
tags = ["rate", "basal_inflow", "nonnegative"]
label = "basal phosphorylation rate of an unknown kinase"
bounds = { lower = "k_min_phospho", upper = "k_max_phospho" }
value = 0.1
prior = { family = "lognormal", center = 0.1, width = 2.0, source = "..." }
```

The tag `basal_inflow` makes it the site's basal inflow: PhosKinTime adds it to the site's S
(S = (the file's S) + kb_<site>), so no formula of the file reads it, and it is not an unused group. The tag needs
`per = "site"` and `where = "no_kinase"`. Under `sites_without_kinase = "basal"` (the default) a run whose network
has a site without kinase weight refuses a mechanism file without such a group; a file of your own copies the entry.
Without such a site the group has no parameter, and the model, its θ and its records are those of a file without it.
[External tools](external_tools.md#sites-without-kinase-weight-sites_without_kinase) has the rule.

Example T1 (`models/examples/site_weighted_activity.toml`) holds KinOpt's β (`where = "kinase"`,
`value = "kinopt_beta"`, `estimate = false`); `site_weighted_activity_fit_beta.toml` fits the site weights with the
protein weight held, so the weights β / Σβ sum to one without a scale direction.

Example T3 comes in two files, n = 1 (`activator_repressor.toml`, one Ktf per target gene) and n = 2
(`activator_repressor_n2.toml`, one Kd per TF). Fit both on the same data with `observation_model =
"log_fc_gaussian"` and compare them with `phoskintime compare <run n=1> <run n=2>`: AIC, AICc, BIC, their Δ and the
Akaike weights, from each run's `model_spec/` ([Command line](cli.md)).

A group that no rate law and no assignment of the file reads (`{<sbml name>}`; `{D_state}` reads D and Dp) has no
effect on the model, and the fit holds it at its start value, as it does a parameter without influence on the data.
The run log names it and `metadata.json` lists it under `zero_influence.unused_by_mechanism`. In the shipped files
every group is read; in example T3 `tf_scale` is not, because its synth does not use v0.7.1's q.

Every run writes the table, one row per parameter, to `model_spec/parameter_table.tsv`. Its columns are the name, the
group, `per`, the protein, site and kinase, the SBML id, the unit, the tags, the physical bounds, the start, and
`estimate` (0 for a parameter fixed because it has no influence on the data). The fit also writes the run's PEtab
problem (`problem/petab_v1`, `problem/petab_v2`), whose `parameters.tsv` uses the same SBML ids.

## Observables (`[[observables]]`)

What each data layer measures, one entry per layer it observes. The shipped files declare v0.7.1's three; a file
without `[[observables]]` gets the same.

```toml
[[observables]]
layer = "mrna"                   # per protein: its mRNA state
value = "R"
normalise = "fold_change"

[[observables]]
layer = "protein"                # per protein: the sum of its forms
value = "sum(forms)"

[[observables]]
layer = "phospho"                # per site: the sum of the forms that carry the site
value = "sum(forms_with_site)"
```

`normalise = "fold_change"` divides by the value at the layer's baseline time (floored as PhosKinTime's fold
change); the run's observation model then compares it with the data. This is the one definition: the objective,
the posterior ensemble, the experiment design, the PEtab observables and the models without data read the states to
sum from it (`phoskintime.networkmodel.model.observables`), and so does `model_trajectories.csv`
(`sim.trajectory.measure_trajectory`). The values are a closed set; each layer has the one shown.

### Which layers a model observes

PhosKinTime has three kinds of data layer: `mrna` and `protein` (one row per protein) and `phospho`, the site layer
(one row per site, or per site and `State`). The site layer is not only for phosphorylation: it is the layer of the
file's `[ptm]` type, so a methylation or acetylation model observes its sites there (`models/examples/
methylation_chain.toml`, `acetylation_mm.toml`); its name, `phospho`, is kept for the config keys (`lambda_phospho`,
`phospho_protein`) and the bundle tables (owner decision 2026-12-23). A new kind of layer (metabolites, a reporter)
is not a mechanism-file option.

Each layer is optional: a file whose `[[observables]]` has no entry for a layer does not observe it. Its data are
then not fitted (the run's data mode leaves the layer out), not in the PEtab problem and not in
`model_trajectories.csv`; the model itself (its states, parameters and SBML) is unchanged. A file without
`[[observables]]` observes all three. Example: `models/examples/no_mrna_layer.toml` (proteomics only; its protein
and phospho rows are the distributive preset's, bit for bit, `tests/test_optional_layers.py`). A model without the
mRNA *states* is the state generator's (phase 3).

### Normalisation, scale and offset (`normalise`, `baseline`, `reference`, `scale`, `offset`)

`normalise` says what the model value h of a layer is compared with:

| `normalise` | the observable | needs |
|---|---|---|
| `fold_change` (default) | h(t) / h(t_b), both floored at `fc_floor` | `baseline = <time>` (optional): the layer's t_b in place of the run's |
| `relative` | h(t) / r(t), both floored, r the `reference` value at the same time | `reference`: `sum(forms)` (mRNA, phospho), `R` (protein, phospho) |
| `absolute` | h(t), for data in the model's units | the data unscaled: `scaling_method = "none"` (checked) |
| `none` | h(t), unchecked | |

A site's occupancy fraction is `value = "sum(forms_with_site)"`, `normalise = "relative"`, `reference =
"sum(forms)"`. A `baseline` must be a time of the observation grids, and the first time of the layer's grid with
`scaling_method = "fc_start"` (the data are scaled to it); it becomes the layer's baseline time of the run
(`baseline_times` in the run's settings), so the PEtab export, the trajectories and a rebuild read it. A protein or
phospho baseline other than the first time does not export to PEtab (the export's existing rule); an mRNA one does
(the `R4_<gene>` event).

`scale` and `offset` name parameter groups of the file, per `global` or per the layer's entity (`protein`, and
`site` for phospho), declared in `[[parameters]]` with their bounds, start value and prior like any group of the
file; the observable is then `scale · h + offset`. They are fitted parameters: θ, the parameter table, the priors
and the PEtab parameter table have them, and the PEtab formula reads their SBML parameters
(`occ_scale_<gene>_<site> * (...) + occ_offset`). Example: `models/examples/observation_scale.toml` (a per-site
response factor and a global background on the occupancy fraction).

```toml
[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
normalise = "relative"
reference = "sum(forms)"
scale = "occ_scale"        # [[parameters]] id = "occ_scale", per = "site"
offset = "occ_offset"      # [[parameters]] id = "occ_offset", per = "global"
```

Only a plain fold change has its baseline rows (observed 1 at t_b) left out of the likelihood; every other
observable keeps them. The objective, the PEtab export (with its self-check), the residual table and
`model_trajectories.csv` follow the declaration. The posterior ensemble and the experiment design compute plain
fold changes and stop for a layer that declares anything else (the experiment design accepts the other
normalisations, not a scale or offset); `initial_condition_policy = "steady_state_all"` exports plain fold changes
only.

### Noise models (`noise`, `transformation`)

Under `[networkmodel] observation_model = "likelihood"` each layer's data have a PEtab noise model: `noise` is
the distribution (`normal` or `laplace`) and `transformation` the scale it is on (`lin`, `log` or `log10`). A
layer that sets neither takes the run's `noise_distribution` and `noise_transformation` (defaults `normal`,
`log`), so `likelihood` with the defaults is `log_fc_gaussian` bit for bit (`tests/test_noise_models.py`).

```toml
[[observables]]
layer = "mrna"
value = "R"
noise = "laplace"          # sigma_mrna is the Laplace scale b of ln FC
transformation = "log"

[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
transformation = "log10"   # normal (the run's), sd sigma_phospho of log10 FC
```

The data term per layer, with z = T(obs), ẑ = T(max(pred, `fc_floor`)) (lin: ẑ = pred) and a row's scale
σ_m / √w:

| `noise` | term |
|---|---|
| `normal` | Σ_r ln σ_r + ½ ln 2π + (z_r − ẑ_r)² / (2σ_r²) |
| `laplace` | Σ_r ln σ_r + ln 2 + \|z_r − ẑ_r\| / σ_r |

σ_m is estimated with its prior (`noise_sigma = "estimated"`) or fixed at δ_m, as under `log_fc_gaussian`. The
PEtab export writes the layer's `observableTransformation` and `noiseDistribution`; PEtab's −log likelihood is
this term plus the transformation's Jacobian, Σ ln obs (log) or Σ ln(obs ln 10) (log10), which
`phoskintime_reference.json` records as `constant_offset`. PEtab v2 and sbmlsim have `normal`, `log-normal`,
`laplace` and `log-laplace`; a log10 layer is `log-<distribution>` with σ·ln 10, exactly. Each model is tested
against petab's `calculate_single_llh` and sbmlsim's `log_density`, and the export's sbmlsim cost against the
objective (relative 5e-9 on the synthetic network, the two solvers' difference).

A noise model other than normal on log needs `observation_model = "likelihood"`; under the other two the file
is refused. The experiment design, the sensitivity matrix, the design report and the posterior ensemble's
predictive bands assume normal noise on ln FC and stop (or leave the band out) for another one. Example:
`models/examples/observation_noise.toml`.

## Inputs (`[[inputs]]`)

An input is a prescribed function of time that drives the model. It is not an observation, and it has its own time
grid. The kinase drive is the input of every model: K_k(t) = c_k · u_k(t), which enters the site inflow S = W · K as
before. A file may add global inputs (below).

```toml
[[inputs]]
id = "kinase_drive"
kind = "expr"                       # data | expr | table | pchip | kinopt_activity | smoothing_spline | ptmcurve
value = "1 + 2 * exp(-0.1 * t)"     # expr: an expression in t (minutes)
grid = [0, 5, 10, 30, 60]           # expr: the times at which it is recorded
source = "user"
```

| `kind` | u_k(t) | keys |
|---|---|---|
| `data` (no entry) | PCHIP through the kinase's protein fold changes at the run's protein times (v0.7.1) | – |
| `expr` | the expression; the SBML model gets the expression itself | `value`, `grid` |
| `table` | linear between the knots, the end values held outside | `knots`, `values` |
| `pchip` | the PCHIP cubic through the knots (as `data`) | `knots`, `values`, `extrapolate` (`hold`, `baseline`) |
| `kinopt_activity` | PCHIP as `data`, the knots being KinOpt's β-weighted mean (β0·P(t) + Σ_s β_s·x_s(t)) / (β0 + Σ_s β_s) of the kinase's protein and own-site fold changes | `kinases` (optional) |
| `smoothing_spline` | PCHIP as `data`, the knots being a cubic smoothing spline through the kinase's protein fold changes, evaluated at the protein time points | `kinases`, `lam` (both optional) |
| `ptmcurve` | PCHIP through a ptmcurve bundle's smooth curve of each kinase (the mean curve, or one posterior sample), as fold changes | `bundle`, `series`, `condition`, `draw` (both optional), `extrapolate` |

`kinopt_activity` is the input of T1's root kinases. It reads the KinOpt workbook (kinase-level and own-site rows of
"Beta Values") and the run's phospho data before the site filters; a site series is PCHIP-interpolated onto the
protein grid. Without `kinases` it covers the kinases that are not proteins of the model (a modelled kinase reads
its own states through K = c_k·act). The sums run over the series that have data. A covered kinase without site β
reads its protein data (with a warning); one with β but no usable series, or with β that sum to 0 over its series,
is an error; a run without a KinOpt workbook is refused. Knots below 1e-6 (signed β) are clamped at 1e-6 like the data
drive, with a warning. Each condition builds the knots from its own rows.

`smoothing_spline` (opt-in) smooths the noisy drive instead of passing the PCHIP through every measured point. The
spline minimises Σ (y_i − f(t_i))² + λ ∫ f''(t)² dt (`scipy.interpolate.make_smoothing_spline`, scipy 1.18). λ is
chosen per kinase by generalised cross-validation, the criterion scipy uses, or fixed by `lam` (units time³, minutes³).
The run log and `metadata.json` (`kinase_drive_smoothing`) give each kinase's λ, how it was chosen, the effective
degrees of freedom and the number of points. A kinase needs at least 5 time points; below 10, GCV is unreliable and
the run warns (give `lam`). Without `kinases` it covers every kinase with protein data. Repeated times are averaged
first.

`ptmcurve` (T2.2, #83) drives each kinase by the smooth curve ptmcurve fitted to its series: a Gaussian-process
posterior, so a drive with its uncertainty. It reads the bundle's curves, never its data: a curve is a model of the
data, and the run's fit still reads the raw observations only (CONTRACTS.md §3).

```toml
[[inputs]]
id = "kinase_drive"
kind = "ptmcurve"
bundle = "ptmcurve/kinases"          # the bundle folder, relative to the mechanism file (format 3, ptmcurve >= 0.5.0)
series = { MAPK1 = "P28482", SMAD3 = "P84022" }   # kinase -> its series' site_id in the bundle
condition = "control"                # needed when the bundle has several conditions
# draw = 12                          # that posterior sample (samples.csv; ptmcurve smooth --samples N) instead of the mean
source = "ptmcurve"
```

The knots are the curve's grid (minutes, from `dataset.time_unit`). The values become fold changes by the bundle's
`dataset.value_type`: a log2 value by 2^v, an intensity over its value at the observations' reference time
(`contrasts.csv`, else `statistics.ref_time`, as the study reads it; else the curve's first time; a sample over its
own value there). A curve that is not positive as a fold change, a kinase whose curve has another grid, or a
missing file, series, condition or sample is refused. The kinases of `series` are driven; the others read their
protein data. The run records the input in `metadata.json` `kinase_drive_input`, with `origin`: the bundle, its
package version and format, each file's sha256, the series, the condition, `curve` (`mean` or `sample <n>`), and
`band`, the 95 % band of the mean curve (mean ± 1.96 sd, where sd is the posterior SD of f(t), not measurement
noise; `noise_mode` names ptmcurve's noise option, `per_series` when its sd includes a per-series factor) per kinase as fold changes. To see what the drive's uncertainty does to a fit, run it once per `draw`.

`values` is one list for every kinase or a table `{K1 = [...], K2 = [...]}`. `kinases = ["K2", ...]` limits the
input to those kinases; the others read their protein data. Without `kinases`, a table input drives the kinases of
its table and any other input drives every kinase.

A kinase without protein data must be driven by an input: a run whose network has such a kinase is refused, with an
error that names it (PhosKinTime 0.7.1 set its drive to 1 with a warning). A kinase without values, a missing or
non-finite value, knots that do not increase, or an expression that is not finite on its grid is an error. An input
is never filled with 1. The functions of an expression are those of the bound rules (`exp`, `log`, `sqrt`, `abs`,
`min`, `max`, `clip`, `if_else`). It may read only `t`.

### The kinase drive's gain

The gain belongs to the drive's declaration: `[[inputs]] kinase_drive` takes `gain = "<group>"` (a per-kinase group
of the file) or `gain = "none"`. Without the key, the gain is the group tagged `kinase_gain` (`c_k` in the shipped
files), as before. With `gain = "none"`, K is the drive itself: the file has no `c_k`, its `K` reads `{drive}`
(a `K` without the gain is refused unless the input says `gain = "none"`), and the SBML model's `Kt_<kinase>` equals
`K_<kinase>`. Inhibit and knockout experiments scale the gain, so a model without one cannot run them.
Example: `models/examples/drive_without_gain.toml`.

### The TF drive (`tf_drive`)

A TF without data of the chosen measurement (`tf_data_drive_measurement`) has no curve to drive it, so by default it
loses its edges (`data_drive_fallback = "drop"`). `[[inputs]] tf_drive` gives such TFs a declared curve. The TF keeps
its edges, and its activity in the TF input is the curve: the SBML species `TFD_<tf>`, as for a data-driven TF, with
the input's own formula (TFOpt#31; owner decision 2026-12-24).

```toml
[[inputs]]
id = "tf_drive"                     # per = "tf"
kind = "expr"                       # expr | table | pchip | ptmcurve, evaluated as for the kinase drive
value = "1 + 0.8 * (1 - exp(-t / 30))"
grid = [0, 30, 60, 120, 240]
tfs = ["SMAD4"]                     # optional: else a table's keys, else every TF without data
source = "user"
```

- **Scope.** `tfs` names the TFs it drives. Without `tfs`, a `values` or `series` table drives the TFs of its
  table. Any other input drives every TF without data. A TF with data keeps its data drive.
- **Scale.** There is no gain: the curve is a fold change, like a data drive. The run divides it by its own value at
  the reference time, so that it is 1 there, as TFOpt scales it. The reference time is `stimulus_time` when set,
  else the first time of the run's grids. A curve at or below 0 there, or at a knot (for `expr`, on its grid), is
  an error.
- **Refusals.** A named TF must be a TF of the network that has no data of the chosen measurement. A TF with that
  data is refused: it follows its data or a declared drive, not both. So is a protein with phosphosites in the
  kinase network (a modelled protein, whose activity is its simulated protein), and so is a name outside the network.
- **Conditions.** Every experimental condition reads the same curve.
- **Data and record.** The TF's observations of other layers stay in the loss as observations of its own states,
  which influence nothing else. The run records the input in `metadata.json` `regulators.declared_drive`: the TFs,
  the reference time and each TF's value there (`value_at_reference`), and the input as the file declares it. A
  bundle marks the TF's protein rows `prescribed`.

### Global inputs

An input with `per = "global"` is one series for the whole model, not a kinase's drive: a ligand, a stimulus, a
drug concentration. Its `id` is any identifier, its `kind` is `expr`, `table` or `pchip` (one list of values, no
`kinases`), and it becomes the SBML boundary species `U_<id>`, set by its formula. Formulas of any scope read it as
`{input.<id>}`, and it can be the source of an edge set (next section).

```toml
[[inputs]]
id = "EGF"
per = "global"
kind = "expr"
value = "exp(-t / 20)"
grid = [0, 5, 10, 30, 60]
source = "user"
```

## Edge sets (`[[edges]]`)

An edge set is a named list of weighted edges from sources to targets. Every model has the two networks of v0.7.x
as built-in sets, without declaring them:

| set | source → target | weights |
|---|---|---|
| `site_kinases` | kinase → site | the kinase network W (the external tool's α; see [External tools](external_tools.md)) |
| `regulators` | TF → protein | the TF network (α, scaled by the TF's β) |

The shipped files declare no `[[edges]]`; their networks, parameter tables and golden records are those of v0.7.x.
A file declares its own sets, and formulas of the target's scope read them with `sum(<id>, <term>)`, where the term
has `{w}` (the edge weight), `{abs_w}` and `{source}` (the source's symbol: an input's species `U_<id>`, a kinase's
activity, a protein's total):

```toml
[[edges]]
id = "ligand_receptor"
source = "input"            # input | kinase | protein
target = "kinase"           # kinase | protein | site
edges = [{ source = "EGF", target = "K1", weight = 2.0 }]
doc = "EGF activates the receptor kinase K1"

[[assignments]]
id = "K"
per = "kinase"
formula = "{ck} * {drive} * (1 + sum(ligand_receptor, ({w}) * {source}))"
```

A site target is written with `protein` and `site` instead of `target`. Instead of `edges`, `file = "edges.csv"`
reads a CSV (columns `source`, `target`, `weight`, or `source`, `protein`, `site`, `weight`; relative to the
mechanism file). An edge whose source or target is not in the model is skipped, and the SBML model's notes count
them. A target without edges has an empty sum (0). Refused: a source `input` that is not a global input, a kinase
set that targets kinases (the activities would read each other), a set read in the wrong scope, an id that clashes
with a built-in set name, a weight that is not a finite number.
Example: `models/examples/ligand_receptor.toml`.

### Where the built-in weights come from

`phoskintime.networkmodel.data.weight_adapter` is the one place between the external tools' result files and the
model. For each built-in set it gives the source-level β (the start and prior centre of the drive's gain, the sign
and scale of a TF edge), the site-level β (`kinopt_activity`, `value = "kinopt_beta"`; TFOpt's for `value =
"tfopt_beta"`) and their provenance. The
tool names come from the file contract (`phoskintime/common/external_results.py`). The config keys stay as they
were (`kinopt`, `tfopt`, `weight_smoothing_*`, `lambda_kin`, `lambda_tf`).

### Fitted weights on a simplex (λ option 4)

Opt-in. Redeclaring `site_kinases` with `weights = "dirichlet"` fits the shares of each site's kinases.
Redeclaring `regulators` fits the TF shares of each gene (next section). The Dirichlet prior is centred on the
given weights, and its concentration κ is fitted:

```toml
[[edges]]
id = "site_kinases"
weights = "dirichlet"
weight_bounds = [0.0001, 10.0]
floor = 0.001

[edges.kappa]   # kappa = { start = ..., ... } on one line is the same
start = 20.0
lower = 1.0
upper = 1000.0
prior = { family = "lognormal", center = 20.0, width = 1.5, source = "..." }
```

For a site with two or more kinases, each edge gets a positive parameter v (θ group `v_site_kinases`, named
`v_site_kinases[<protein>_<site>|<kinase>]`), and its weight is W = s · v / Σ_site v. Here s is the site's total given
weight and the edge keeps its sign, so the site's total inflow scale stays as given and only the shares move. A site
with one kinase keeps its weight. The centre shares w0 are the given shares, floored at `floor` and renormalised.
The prior on ℓ = ln v is the Gamma form of the Dirichlet: v_e ~ Gamma(κ·w0_e, rate κ), independent. Then
w = v/Σv ~ Dirichlet(κ·w0) exactly, and the scale Σv ~ Gamma(κ, rate κ) (mean 1) is independent of w and is not
read by the data. κ (θ group `kappa_site_kinases`) has the prior the file gives it. A large κ pins the shares to the
given ones. `fit.dirichlet` has the formulas, and `tests/test_dirichlet_weights.py` checks them against
`scipy.stats.dirichlet`.

Where it runs: the numpy objective with a priors file in mode `"likelihood"` and strength 1
(`configs/priors_likelihood.toml`), with `observation_model = "log_fc_gaussian"`. That is the MCMC
(`posterior_zeus`) and a MAP of the same objective. PEtab has no Dirichlet prior, so the sbmlsim and pyPESTO fits and
the PEtab export refuse such a model, and their message names the fitted sets. So do weight_smoothing_estimate
(λ option 1, which fits the same weights another way), a model without data, and `weights = "dirichlet"` on a
file's own set. Under MAP, the scale Σv is profiled, not integrated out, and this affects κ's MAP; under MCMC it is
integrated out. κ's prior and box, the box of v and the floor are the user's choice. The example's numbers are an
illustration.
Example: `models/examples/dirichlet_weights.toml`.

### Fitted weights on the TF network

Opt-in, like the kinase network. Redeclaring `regulators` with `weights = "dirichlet"` (the same keys) fits the TF
shares of each gene the same way, with its own κ (θ group `kappa_regulators`):

```toml
[[edges]]
id = "regulators"
weights = "dirichlet"
kappa = { start = 20.0, lower = 1.0, upper = 1000.0, prior = { family = "lognormal", center = 20.0, width = 1.5, source = "..." } }
weight_bounds = [0.0001, 10.0]
floor = 0.001
```

TF weights are signed (the TF tool's α times the TF's β, which can be negative, or the network's mode of
regulation), so the simplex is over their magnitudes. For a gene with two or more TFs, each edge gets a positive v
(θ group `v_regulators`, named `v_regulators[<gene>|<TF>]`), and its weight is W = s · sign · v / Σ_gene v:

- s is the gene's total |given weight|, which is its TF degree. The degree normalisation of the TF input is
  therefore unchanged, and only the shares move;
- sign is the sign of the edge's given weight. v > 0, so a sign never flips: an activator stays an activator, a
  repressor stays a repressor, and `sum(regulators[w > 0], ...)` and `sum(regulators[w < 0], ...)` keep their edges;
- the centre shares are w0 = |W0| / s, floored at `floor` and renormalised, and the prior is Dirichlet(κ·w0) in the
  same Gamma form on ln v.

Choices (the same for both sets):

- an edge whose given weight is 0 is not fitted: it has no sign and no share, and keeps its 0;
- a gene with one TF of non-zero weight keeps its weight (its share is 1);
- the row's scale s is the given one; it is not fitted.

The two sets can be fitted together; each has its own κ and its own Dirichlet term. PEtab, a model without data and
weight_smoothing_estimate refuse the TF case as they refuse the kinase case.
Example: `models/examples/dirichlet_tf_weights.toml`.

## Species templates: compartments, transport and complexes

Four opt-in tables add states that are not a protein's forms: copies of forms in a second compartment, free
kinases, kinase–substrate complexes and species the file declares. A file without them compiles exactly as before; the four shipped files have
none.

### The extra block of the state vector

The new states go in one block after every protein's block: `Index.offset_c` is its first position,
`Index.extras` lists its states in order (`model.templates.Extra`), and `state_dim = offset_c + len(extras)`. The
protein blocks, `offset_y` and every per-protein position stay as they are. The order of the block: per protein,
per `[[transport]]` entry and per copied form, the copies; then the free kinases (sorted); then, per protein and
per modification move, one complex per kinase of the move's site; then the declared species in file order. The
copies and the complexes start at 0, a free kinase at `enzyme_initial`, a declared species at its `initial`. The
dense diagnostics name them `<protein>:state<k>@<compartment>`, `<kinase>:free`, `<protein>:state<k>.<site>@<kinase>`
and the declared species' id.

Each SBML floating species must have a state index: the simulator refuses a model whose species and state vector
differ (`sim.simulate_sbml`), instead of integrating a species with no initial value.

### Compartments and transport (`[[compartments]]`, `[[transport]]`)

```toml
[[compartments]]
id = "cyt"                       # the first compartment is home: mRNA, the forms, the kinase drives
size = 1.0

[[compartments]]
id = "nuc"
size = 0.25

[[transport]]
id = "nuclear"
to = "nuc"                       # a declared compartment other than home
forms = "all"                    # all | unmodified | modified
# proteins = ["A", "B"]          # default: every protein
import = "{k_import} * {form}"   # home form -> copy
export = "{k_export} * {copy}"   # copy -> home form
reactions = ["dephosphorylation"]  # the file's reactions that also run on the copies
go = "GO:0006606"
```

A transport copies the chosen forms of each protein into `to` (species `<form>_in_<compartment>`, in that SBML
compartment) with an import and an export reaction per form (`rx_<id>_import_<form>`, `rx_<id>_export_<form>`).
The rates are amounts per minute; they read `{form}`, `{copy}`, the compartment sizes `{V}` (of `to`) and `{V_home}`,
and the parameter groups of the file (here `k_import` and `k_export`, declared in `[[parameters]]` with bounds and a
prior like any group). `reactions` lists the reaction kinds of form or site scope that also act on the copies; a
reaction whose ends are not both copied is left out. Nothing else happens in the second compartment: no synthesis,
no decay, no kinase drive unless listed.

**The protein total (`[protein_total]`, required with `[[compartments]]`).** A file with compartments states which
of them a protein's total reads: `Ptotal`, every per-protein or per-site `sum(forms, ...)` of an `[[assignments]]`
entry, and so the TF activity of a TF (its `Ptotal`). There is no default (owner decision); a file without the table
is refused at its first `[[compartments]]` entry, with the table to add and the allowed values:

```toml
[protein_total]
compartment = "cyt"     # the home compartment's forms only (the protein blocks, as before this key)
# compartment = "all"   # each form summed over every compartment: the forms and their copies
# compartment = "nuc"   # the copies in that compartment only (a TF active in the nucleus)
```

The values are those of `[[observables]] compartment`, with `all` written out for the sum over every compartment
(the observables' default `""`), since this key has no default. With the home compartment the SBML model is the one
before the key (tested on the example); with `all` or another compartment the sums, `Ptotal0` and the
transcription's modifiers name the copies (`tests/test_templates.py`). A file without `[[compartments]]` must not
have the table.

The SBML model has one compartment per entry with its size; every species is an amount
(`hasOnlySubstanceUnits`). Each observable layer sums a form over every compartment by default. An
`[[observables]]` entry may set `compartment`: the home compartment (the protein blocks and the complexes) or
another (only its copies; the other forms count 0):

```toml
[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
compartment = "nuc"              # the nuclear fraction only
```

The objective, the PEtab observables, the models without data and `model_trajectories.csv` read the same sum
(`model.templates.fold_view`, `fold_columns`, `layer_view`). With the transport rates at 0 the home compartment is
the model without the transport (tested: the cytoplasm of the example equals the distributive model).

Example: `models/examples/nuclear_transport.toml` (`tests/test_templates.py` compares its right-hand side with one
written by hand).

### Kinase–substrate complexes (`[[complexes]]`)

```toml
[[complexes]]
id = "ks"
edges = "site_kinases"           # or a file's own [[edges]] set from kinases to sites
bind = "{kon} * {w} * {enzyme} * {from}"
unbind = "{koff} * {complex}"
catalysis = "{kcat} * {complex}"
enzyme_initial = 1.0             # each free kinase's initial amount
sbo = "SBO:0000176"
```

For every site with an edge in the set, the file's kinase-driven modification of the site (the `[ptm]
modification` reaction with `modifiers = "site_kinases"`) is replaced, per kinase of the site and per modification
move `from -> to`, by mass action:

    Kfree_k + from  <->  Cx_k_<from>_<site>  ->  Kfree_k + to

with the reactions `rx_<id>_bind_<k>_<label>`, `rx_<id>_unbind_...` and `rx_<id>_catalysis_...`. The rates read
`{enzyme}` (the free kinase `Kfree_<k>`), `{complex}`, `{w}` (the edge's weight), `{from}` (bind only), `{K}` (the
kinase's drive, then a modifier of the reaction), `{kinase}`, and the groups of the file, `kon`, `koff` and `kcat`
declared per kinase in the example. A site without an edge in the set keeps its kinase-driven reaction. The
complexes hold the substrate's form, so they count towards the layers as that form (a site's signal is its modified
form; the complex at a site holds the form before the move).

The loader refuses: more than one entry, an edge set that is not kinase → site, fitted (`dirichlet`) weights,
other reactions with `modifiers = "site_kinases"`, a modification reaction restricted to some moves, a
`[[crosstalk]]` rate on a modification, a rate that reads a species its reaction does not change, and an
`enzyme_initial` that is not a positive number.

Without synthesis and decay, the total of each kinase (free and bound) and of each protein (its forms and its
complexes) is conserved; `model.conservation` finds these laws (tested). With little total kinase E_T against
Km + P, the example's phosphorylation follows Michaelis–Menten, kcat·E_T·P/(Km + P) with Km = (koff + kcat)/(kon·w):
the test asks for 1 % on the modified form and on the complex's quasi-steady state.

Example: `models/examples/kinase_complex.toml`. Its rates do not read the kinase drive `{K}`; write `{K}` into
`bind` for a drive that modulates binding.

### Declared species (`[[species]]`)

A species of the file's own: a drug, a ligand, a scaffold. Each is one state of the model (not one per protein), an
SBML species `sp_<id>` with the amount `initial` at the start (dimensionless, as every amount).

```toml
[[species]]
id = "I"                    # the symbol {I}; SBML species sp_I
initial = 1.0               # the amount at the start (>= 0)
name = "kinase inhibitor"   # optional: the SBML name (default: the id)
sbo = "SBO:0000020"         # optional: its SBO term (default SBO:0000240, material entity)
# compartment = "nuc"       # optional: a [[compartments]] id (default: the home compartment)

[[reactions]]
kind = "drug_clearance"
per = "global"              # once per model
reactants = ["I"]
rate = "{k_clear} * {I}"

[[reactions]]
kind = "drug_induced_decay"
per = "protein"             # per protein, as any reaction of the scope
reactants = ["P"]
rate = "{k_tox} * {I} * {P}"   # reads I without listing it: I becomes a modifier

[[assignments]]
id = "K"
per = "kinase"
formula = "{ck} * {drive} / (1 + {I} / {K_I})"
```

- The id is a symbol of every scope and of the assignments. It cannot be a scope's symbol, a parameter group or an
  assignment of the file.
- A reaction of any scope lists declared species among its `reactants`, `products` and `modifiers`. A per-protein
  reaction can consume or release one: `reactants = ["P"]`, `products = ["P", "L"]` releases L at the rate of
  each protein.
- A rate that reads a declared species without listing it gets it as a modifier. A network species (`P`, `X`, ...)
  read by a rate must still be listed.
- `per = "global"` runs a reaction once per model. Its rate reads the file's global parameter groups and global
  assignments and its declared species. It must change a declared species and cannot list a protein's species.
- The parameters of these rates are the file's own groups (`[[parameters]]`, `per = "global"` with a value and a
  prior), fitted like any other.
- A declared species is not observed: no data layer reads it. Its trajectory is in the SBML simulation and the
  Explorer (group "Declared species").

Example: `models/examples/drug_inhibitor.toml`, a kinase inhibitor cleared at `k_clear` (I(t) = exp(−k_clear·t)) that
divides every kinase's activity by 1 + I/K_I and speeds the decay of the unmodified form. With `initial = 0` the
model equals the shipped distributive model (`tests/test_declared_species.py`).

### What reads the templates

- **SBML** (`exchange.sbml`, `sbml_model`): the compartments, the species in them (SBO complex `SBO:0000253` for a
  complex; a declared species its own `sbo` or material entity `SBO:0000240`), the transport, complex and declared
  species' reactions. libsbml finds no errors in either example (tested).
- **PEtab** (`exchange.petab`): the observable formulas sum the copies and complexes as the objective does; the
  export's self-checks (the written SBML against the System's right-hand side, the formulas against PhosKinTime's
  predictions) pass for both examples.
- **The bundle**: `trajectories` and `state_index` carry the model's observable series, so the copies and the
  complexes are in them only through the series they count towards; `model/model.xml` carries every species. The
  bundle is contract 1.3, as before: the templates add no table or column.
- **SBGN** (`exchange.sbgn`): a compartment glyph per compartment around its species, a complex glyph (the kinase
  and the substrate's form) per complex, a macromolecule "ct:free kinase" per free kinase, a simple chemical per
  declared species. A kinase drive that no
  reaction reads is left out of the PD map (SBGN refuses an orphaned entity pool node).
- **Explorer** (`app.explorer`): free kinases and complexes in their own groups, labelled "K1 free kinase" and by
  their SBML names; a copy as its form's label with "in <compartment>"; a site's occupancy sums its form over the
  compartments, as the fit does.

Not covered yet: copies of the mRNA, copies that start at a value other than 0, a transport of complexes, and a free
kinase total as a fitted parameter. The TF activity and `Ptotal` read the compartments `[protein_total]` names; the
Explorer's panels still sum the home forms for their `Ptotal`.

## Conservation laws and steady states

When the model is compiled, PhosKinTime computes its conservation laws: the left null space of the stoichiometry
matrix (`phoskintime.networkmodel.model.conservation`), exact for up to 400 species. The run records them in
`metadata.json` (`model.conservation_laws`, one `{species: coefficient}` per law, and
`model.steady_state_method`), and the bundle manifest carries the same two fields (schema 1.3). The steady state
(`initial_condition_policy = "steady_state_all"`, pre-equilibration, a model without data that starts at rest)
follows them with every method ([How a steady state is computed](global/README.md#how-a-steady-state-is-computed)):

- **No conservation laws** (every shipped file, where each species is made and degraded): the simulation, the Newton
  polish and the stability check work on the full system.
- **Conservation laws** (for example a file without translation and protein decay, where each protein's forms are a
  pool): the simulation to rest (the default method) keeps the conserved totals of the initial state, the data's,
  not those of the SBML file. The Newton polish and the stability check work on the conservation-reduced system:
  the directions orthogonal to the laws, an orthonormal basis of the null space of the conservation matrix. A
  Newton step on the full system would be singular there (one zero eigenvalue per law). v0.7.x's method
  (`steady_state_method = "newton"`, which only the rebuild of a run made before the option uses) solves on
  roadrunner's moiety-reduced system, each conserved total set
  explicitly from the actual initial state after the reduced model is built.

roadrunner's own `auto_moiety_analysis` in the steady-state solver is never used. It rebuilds the model and resets
the initial amounts and initial assignments to the file's values, so the totals would be the file's
(`tests/test_conservation.py` reproduces this). A refused steady state is a warning in the run log with its method
and the reason; the step returns no steady state, and no other method is tried.

## A model without data

Data are never required to compile or simulate a model. `phoskintime build` makes the SBML model from a mechanism file
with a prescribed kinase drive, the network with its weights, and a value for every parameter:

```bash
phoskintime build --mechanism m.toml --kinase-edges kin.csv --tf-edges tf.csv --parameters p.toml --out model/
```

- `kin.csv`: `protein, psite, kinase, alpha`; `tf.csv`: `tf, target, alpha` (optional `sign`). `alpha` is the edge
  weight. A missing weight is an error. `--kinase-source` and `--tf-source` record where the weights come from
  (`literature`, `uniform`, `user`).
- `p.toml`: `[values]` gives each group of the parameter table as a number (the whole group), a list in entity order,
  or a table by entity. `[provenance]` gives each group's label with its fields (below) as one label or table for
  the group, a list in entity order or a table by entity, or one `provenance = "estimate"` covers every group. A
  missing group, entity or label is an error: there is no default label.
- `--draw-from-prior --seed N [--priors FILE]`: every group `p.toml` gives no value is drawn from its prior (the
  priors file's entry, default `configs/priors_lognormal.toml`, or the mechanism file's own prior), resolved as the
  fit resolves it against the group's bounds without data, and truncated to those bounds. The label of a drawn value
  is `prior_draw`, which a file cannot give. The manifest records the seed, the priors file, its sha256 and each
  group's family, centre, width and bounds. `--seed` is required with it.
- `--initial-state`: `model_defaults` (mRNA and the unmodified form 1, every other form 0.01) or `steady_state` (the rest
  point under the input's value at its first time).

The folder gets `model.xml` (validated SBML), `parameters.tsv` (name, group, entity, SBML id, unit, value, provenance),
`parameter_provenance.csv` (one row per parameter: the label and its fields) and `manifest.json` (`fitted: false`,
`observations: 0`, the inputs marked as inputs, the edge sources, the counts per label).

### Where a value comes from (provenance labels)

Every parameter of every run and of every model without data has one label (`phoskintime.networkmodel.model.provenance`):

| label | meaning | required fields |
|---|---|---|
| `fitted` | estimated in this run | |
| `from_tool` | KinOpt's or TFOpt's result workbook | `tool`, `sha256` (of the workbook), `sheet` |
| `from_run` | taken from another fitted run | `source_run`, `source_bundle_sha256`, `source_parameter` (`"same"`: the parameter's own name) |
| `literature` | from a publication | `reference` (`doi:10.NNNN/...` or a PMID); `note` when the value was converted |
| `estimate` | a considered judgement of the model's author | (`reason` optional) |
| `placeholder` | a stand-in with no meaning; viewers and registries flag it | |
| `prior_draw` | drawn from the declared prior (`--draw-from-prior` only) | `seed`, `prior`, `draw_index` |
| `derived` | computed by a rule (`initial = "..."` at t0) | `rule` |

A label with fields is a table, `{ label = "literature", reference = "doi:10.1000/xyz", note = "converted from 1/s" }`.
There is no default label, and `user` is not one (say `estimate` or `placeholder`). A file gives `from_tool`,
`from_run`, `literature`, `estimate` or `placeholder`; PhosKinTime sets `fitted`, `prior_draw` and `derived`. A
reference is checked for its syntax only, never looked up.

A fitted run writes `parameter_provenance.csv` and the counts per label (`metadata.json` `value_provenance`), and
`model_spec/parameter_table.tsv` has a `provenance` column. A parameter it does not estimate is labelled by why: held
at its start value (no influence on the data, read by no formula) is `placeholder`, a `[[bounds]]` fix or the bounds
table is `estimate` with the entry's reason, a group computed at t0 is `derived` with its rule, and a held group of
the mechanism file is `from_tool` (KinOpt's β, with the workbook's sha256) or its `value_source`. The run bundle
carries the rows as its table `parameter_provenance` and the counts as the manifest's `value_provenance`.
The model is simulated like any other (`phoskintime.networkmodel.sim.load` / `simulate`, `phoskintime simulate run`),
including steady states and the Morris sensitivity per observable (`sim.sensitivity.by_observable`). The library
interface is `phoskintime.networkmodel.model.unfitted.build`.

`phoskintime bundle create model/` makes its [run bundle](bundle.md) (schema 1.3: `fitted: false`, no observations,
the inputs and the value provenance in the manifest, a PEtab problem without measurements under `petab/v1/`).

The fit, profiles, the posterior, empirical Bayes, identifiability labels and goodness of fit need data. A problem
without observations is refused (`fit.problem.NoDataError`), with an error that names them.

## Experiment design from a design file

A design file declares a measurement plan, which observables to measure, when, how often and with what noise, and
`phoskintime.networkmodel.uncertainty.design_file.score` gives its Fisher information F at one parameter set: a
local design, labelled "local at θ = ...". It scores a fitted run (`phoskintime analyze design --runs RUN --design
design.toml`, at θ̂, with the run's prior precision) or a model without data (`score(file, phoskintime_model)`, at its
values). Without a design file it stops; nothing is inferred.

```toml
format = "phoskintime-design/1"
observation_model = "log_fc_gaussian"   # the likelihood of the later fit; a run's must match
measurements = "measurements.tsv"
observables = "observables.tsv"
interest = ["c_k"]                      # optional: Ds-optimality on these groups or parameters
fixed = ["E_i"]                         # optional: not differentiated
baseline_noise = false                  # optional: also score with a shared baseline error
conditions = "conditions.tsv"           # optional: several conditions (below)
```

- `measurements.tsv` is a PEtab measurement table without the `measurement` column (petab's lint refuses empty
  measurements): `observableId`, `simulationConditionId` (one, or those of the conditions table), `time`, `noiseParameters = "a;b"` and optionally
  `replicates` (the row counts n times).
- `observables.tsv` gives each observable `observableTransformation` (`log` under log_fc_gaussian, `lin` under
  linear_fc_mse) and `noiseFormula = noiseParameter1_<id> + noiseParameter2_<id> * abs(<id>)`: σ = a + b·|y|, a > 0
  and b ≥ 0 both required, on the observation model's scale (y is ln of the fold change under log_fc_gaussian). The
  ids are those of the PEtab export: `obs_mrna_<gene>`, `obs_protein_<gene>`, `obs_phospho_<gene>_<site>`.
- Rows are independent and reference values have no error, as in the fit. `baseline_noise = true` adds a second
  score in which the rows of one observable share the error of its reference value (delta method), for comparison.
- Fixed and derived (`initial = "..."`) parameters are not differentiated. `interest` gives the Ds criterion, log det
  of the Schur complement F_ii − F_in F_nn⁻¹ F_ni.
- The result has `log_det_F`, the rank, the singular values, the near-null directions and the per-parameter sd of ln θ
  (`fisher_summary`), and `ds_log_det` / `baseline_noise_log_det` when asked for.

### Several conditions in a design

`conditions = "conditions.tsv"` lets a design measure in several conditions. The measurements name them in
`simulationConditionId`, and the table has one row per condition:

| column | |
|---|---|
| `conditionId` | required; the measurements' `simulationConditionId` |
| `conditionName` | optional, free text |
| `baseCondition` | optional: the run's condition whose drive, initial state and declared perturbations it takes; default the run's condition of the same id, else the run's only condition |
| `perturbation` | optional: further known changes, in the vocabulary of the input set's conditions table (`inhibit:K1@0.5`, `knockdown:B@0.5`, `set:D_i@A=0.3`, `K1->A_S_1`, `tf:A->B`, `pulse:K1@30/60`, or JSON) |

```text
conditionId  conditionName                       baseCondition  perturbation
ctrl         control
inh          K2 inhibited (the run's own)
ctrl_K1      control with K1 inhibited to 50 %   ctrl           inhibit:K1@0.5
```

Each condition is solved as the fit solves one (`data.conditions`: the same overrides after every parameter update,
the same structural changes), on its own row times, the reference times and its base condition's time axis. The
parameters are shared, so the rows of every condition go into one Fisher information, and `baseline_noise` groups
the rows by condition and observable. The score gains `conditions`: per condition its base, its number of
perturbations and overrides, and its rows. A model without data has one base condition, its own, and takes
perturbations only. Without a table a design has one condition, scored exactly as before (a one-row table without a
perturbation gives the same numbers, `tests/test_design_conditions.py`). The example
`tests/fixtures/conditions_example/design/` scores three conditions of the synthetic two-condition network.

A design file holding the run's loss rows (a = σ/√w, b = 0) reproduces the built-in report's log det F, and
with D2's rows added its Δ log det, to 1e-10 relative (`tests/test_design_file.py`). Not yet: the robust criterion
averaged over prior draws, and greedy selection from a candidate grid within a budget.

## Checking and explaining a file

```bash
phoskintime mechanism check my_model.toml      # errors as file:line: what, with a fix; warnings a run would log
phoskintime mechanism explain my_model.toml    # species, reactions, parameters, layers, inputs, conditions
```

Every error of a mechanism file starts with the file and the line of the entry it names: the key (`rate` of
`[[reactions]] #3`, `modification` of `[ptm]`), else the entry's header, and for a TOML syntax error the line the
reader stopped at. The lines are found with tomlkit, which keeps the file's text item by item
(`phoskintime.networkmodel.model.toml_lines`). `check` adds what a run would only log later: a parameter group that no
rate law and no assignment reads (the fit holds it at its start value), and the groups the file derives at t0 or holds
at a value (`estimate = false`). `explain` gives one table of the parameters: per what, SBML name, unit, the bound
rules, where the value comes from and whether it is in θ.

## Converting a format-1 file

The library reads only format 2. A file written for v0.7.1 (`phoskintime-mechanism/1`) is converted with

```bash
phoskintime mechanism convert old.toml -o new.toml      # or --overwrite to convert in place
```

The converter (`phoskintime.networkmodel.model.mechanism.convert`) changes the format line, adds `[forms]` from the
file's family (distributive and saturation become `singletons`, sequential becomes `prefixes`, combinatorial becomes
`subsets`) and, when the file has no `[[parameters]]`, appends those of its family's shipped file. It keeps the
comments, and it loads the result before writing it. A family that is not one of the four is refused.

## Writing your own file

1. Copy the shipped file of the family you want, e.g. `models/distributive.toml`. It takes the mRNA → protein
   reactions and `A_i`..`D_i` from the skeleton preset (`skeleton = "mrna_protein"`); to change one of them, add your
   own entry of the same kind and scope, or the same id, which takes the preset's place (see Skeleton presets).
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
