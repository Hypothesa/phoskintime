# The interactive web app of a run

A finished network-model run can be turned into an **interactive app**: one page per gene, a panel for its mRNA,
its total protein and each of its phosphosites, with the observed points beside the simulated curves, and knobs
that re-simulate the model in the browser as you move them.

The app is built from [sbmlsim-web](https://github.com/matthiaskoenig/sbmlsim-web) (MIT, © Matthias König). The
model is compiled to WebAssembly and the solver runs in Web Workers, so **every simulation happens in the page that
is open**. Nothing is uploaded and nothing is fetched from the network.

There are two ways to open it, and they produce the same app.

## From the app

The app is the Explorer and this web app of one run ([The PhosKinTime app](app.md)). Start it on the run, or on its
bundle, and press **Web app ↗** in the Explorer's bar; the web app opens in a new browser tab:

```bash
phoskintime app results_my_run            # a finished run folder
phoskintime app my_run.pkt.zip            # or its bundle (phoskintime bundle create results_my_run --zip)
```

The button needs no simulation: the app exports the run itself. The **Save** menu has a second entry, *Web app of
the plotted genes*, which gives a page only to the genes currently plotted — useful on a large model, where a page
per gene is a page too many.

The first build of a run takes about a minute (the model is compiled). Builds are cached per run, gene selection
and point count, and the cache is keyed by the version of the code that writes a bundle, so a PhosKinTime upgrade
rebuilds rather than serving a stale app.

## As a portable folder

```bash
phoskintime export webapp --run results_my_run --out my_app
```

This writes the whole app into `my_app/model/`: the compiled model, the solver, the panel declarations, the page
and its stylesheet. The folder needs **no PhosKinTime, no Python and no network** — copy it to a colleague's
machine, a shared drive or a static web host and it runs there.

A run over several experimental conditions has one model per condition, so it has one app per condition:
`phoskintime export webapp --run results_my_run --condition inh` writes the app of condition `inh` (default folder
`results_my_run/conditions/inh/webapp`). Without `--condition` such a run is refused, naming its conditions.

Options: `--genes EGFR,MAPK1` to choose the pages, `--points` for the resolution of a curve, `--no-data` to leave
the observed points out.

### Opening the folder

Serve it over HTTP and open the address that is printed:

```bash
cd my_app/model
python -m http.server
```

Then open <http://localhost:8000/>. Any static web server will do.

!!! warning "Opening `index.html` from disk does not work"

    A page loaded over `file://` may not load ES modules, instantiate WebAssembly or start Web Workers, and the
    solver needs all three; browsers refuse them from that origin. This is a browser rule and not a limitation of
    the export. The page detects it and says so, and `README.md` beside it repeats the instruction.

Any current browser can run it. sbmlsim-web states Chrome/Edge 123, Firefox 120 and Safari 17.5 or later.

### What the folder holds

| path | what it is |
|---|---|
| `index.html` | the page; `sbmlsim-theme.css` holds its colours |
| `bundle.json` | the panels, and the recipe of each simulation |
| `models/default/` | the compiled model and solver (`model.wasm`, `engine.wasm`, `mathlib.wasm`, `plot.wasm`) |
| `models/default/model.xml` | the SBML the panels read |
| `sbml/` | the model and the observed data as exported |
| `web/` | the sbmlsim-web custom elements, with their licence and notices |

## Finding your way in the page

Three lists above the panels choose what is shown:

| list | what it chooses |
|---|---|
| **View** | *Model* (the fitted network), *Gene*, *Drives* (one panel per kinase and factor input) or *Experiment* |
| **Gene** | the gene, for the Gene and Experiment views; *Choose…* until one is chosen |
| **Experiment** | *Inhibit*, *Knockout*, *Knockdown*, *Dose response* or *D5*, for the Experiment view |

The gene is **one choice for every view**. Clicking a gene or one of its phosphosites in the diagram chooses it, as
does the Gene list, and the Experiment view then runs the experiment on that gene. The Model and Experiment views
both draw the diagram, so a click there changes the gene without leaving the view. The view and the gene ride in
the URL (`?page=…&gene=…`), so a reload or a shared link opens on the same gene.

An experiment draws the chosen gene's phosphosites, so only a gene with phosphosites has one; for a gene without,
the Experiment view says so and offers the genes that do. The export builds the experiments of every gene it gives
a page, and when no genes are named it takes those with phosphosites first. On the TNBC run, twelve genes with phosphosites made 60 experiment panels, 0.5 MB of the bundle's 10 MB, and
the export took no longer.

## What the panels show

Curves and observed points are both **fold changes** against the run's first measured time, because that is the
ratio the fit compares (`baselines.model_fold_change`). A curve is divided by the value it starts at, so a panel
never puts amounts beside fold changes.

A phosphosite panel draws the site's **occupancy**, which is what the fit uses, not a raw chain state:

- in the **sequential** and **combinatorial** families a site is carried by several states, so the exported copy of
  the model gains a reporting rule `Xsite_<gene>_<site>` that sums them;
- in the **distributive** and **saturation** families a site is carried only by its own state, so the panel names
  that state, `X_<gene>_<site>`, and no rule is added.

The rules only report — no rate law reads them — so the simulation is the model's own in every family. The run's
own `model/model.xml` is never modified; the app reads a copy.

## The parameter table

Under the panels of a page sits a table of what each curve **does**. It is a second reader of the same curves: a
panel announces with `sbmlsim-shown` that what it draws has changed, and hands the figure out with `drawn()`, one
curve per id at the position of the knobs. Nothing is simulated for the table — it is one pass over the curve that
was already drawn, so it follows every knob for free.

The quantities are PhosKinTime's own, and deliberately not a non-compartmental analysis:

| quantity | what it is |
|---|---|
| peak fold change | the value furthest from the baseline, so a fall counts as well as a rise |
| time to peak | the time of that extreme |
| time to half the response | when the curve first reaches half way from its baseline to its extreme, interpolated between the two points that straddle it; no fit |
| response area | the area between the curve and **its own baseline** |
| plateau | the value the curve ends on |
| settling time | from when the curve stays within 5 % of the distance from its extreme to where it ends |

Why not Cmax, AUC and a terminal half-life: these curves are **fold changes** that settle on a *new* plateau, not
concentrations decaying to zero. An area over the whole window would be dominated by the baseline — a curve that
starts and ends near 1 encloses the window under it — so the area is taken against the baseline. And a terminal
half-life has nothing to fit: a log-linear regression after the peak either refuses (no negative slope) or reports
the approach to the plateau as though it were elimination. The settling time answers the same question honestly.

Each quantity carries its unit. Times are in the panel's x unit (minutes), fold changes are dimensionless, and the
response area is `fold change · min`.

## The uncertainty of the fit

Each curve of a panel **without knobs** is drawn with a shaded band around it, by the panel's own figure. The band
is the **spread of the ensemble of the fit**: the model simulated once per member, with the percentiles taken at
each time.

### Where the ensemble comes from

The only uncertainty a run stores is its multistart: `optimization/multistart_parameters.csv` holds the final
parameter vector of every start. There is no Hessian, no Fisher information, no profile and no posterior sample in
a run folder. The members are read from that file, restricted to the starts the optimiser reported as converged,
and turned from the raw optimiser coordinate into model units with the run's own parameterisation
(`phoskintime.networkmodel.model.parameterisation`, a softplus for these runs, not a logarithm). The export writes those
members into the bundle as the vectors to run (`sim.panels_bundle.seed_ensemble_draws`), so the band the reader
sees is the ensemble's own.

!!! warning "A band of optimiser endpoints is not a credible interval"

    These are the vectors the optimiser stopped at, not draws from a posterior. The band says *how far the good
    fits that were found disagree*, which is a lower bound on the uncertainty and not a probability statement. See
    most parameters of this model are not identifiable from these data.

    The proper version is the Laplace posterior of the fit, which
    `phoskintime.networkmodel.uncertainty.posterior_sbmlsim.run_posterior` writes --- but it needs the fit's
    `observation_model` to be `log_fc_gaussian`, and the TNBC runs used the legacy `linear_fc_mse` data term,
    which is no likelihood and so has no curvature to take.

!!! note "The band can be narrower than the line"

    On the gene panels of the TNBC runs it is about 0.007 wide on a curve that spans about 0.5, which is a few
    pixels: the converged starts of that multistart agree to under one per cent on those curves. A band you can
    barely see is a result, not a fault.

### Why a panel with knobs has none

The draws of a bundle are run once, at the knob defaults, and the band never moves again. At `inhibit_fraction` 0
the curve lies inside its band at 301 of 301 points; at 0.5 the band stays put while the curve walks away, so it
lies inside at 1 of 301. A reader would see a curve wholly outside its own uncertainty, which is worse than seeing
none, so those panels declare no band. Recorded as `KNOWN_ISSUES.md` V48, with the measurements; the fix belongs
upstream.

### The table's spread columns

Each cell of the parameter table has room for the **standard deviation** of the draws, their **coefficient of
variation** and a small **box** of their spread. They are empty, and stay empty while the band is the library's
own: `drawn()` hands over the band it drew but not the curves behind it, and a band is a percentile at each time
--- the parameters of a percentile curve are the parameters of no draw, so no spread can be recovered from one.

## Structural experiments

Inhibition, knockout and knockdown are **values**: a knob scales a parameter and the engine re-simulates. The
stimulus withdrawal (`pulse`) and a removed edge (`remove_edge`) are not. They rewrite the model's assignment
rules — a removed edge replaces a driver with `0 * driver`, and a withdrawal simulates to `t_off`, reads the
kinase drive there, and rewrites `K_<kinase>` to a piecewise that relaxes back to a fold change of 1 with time
constant tau. No knob can say "the model is now a different model".

So they arrive as **variants of the model**, which a reader switches between in the app
(`sbmlsim.panel.AppVariant`). The rewrite is `phoskintime.networkmodel.sim.experiments.apply_structure`, the same
one the Explorer applies, so a variant behaves as the Explorer's own preset does.

!!! note "A variant is a whole model"

    Each one carries its own SBML and its own compiled model: about 6.6 MB of SBML on a 206-gene run, against a
    26.2 MB bundle with one model. The set is therefore named rather than enumerated — a withdrawal for each of
    27 kinases would be hundreds of megabytes — and none is shipped unless asked for
    (`sim.panels_bundle.STRUCTURAL`).

### Naming the variants an export carries

Nothing has to be edited to ship one. Name them on the command line:

```bash
pixi run phoskintime export webapp --run results_... \
    --remove-edge 'MAPK1->EGFR_T_693' --remove-edge 'tf:MYC->ABL2' --pulse 'EGFR@30'
```

| form | what it removes |
|---|---|
| `<kinase>-><gene>_<site>` | that kinase's term in the site's kinase inflow |
| `tf:<tf>-><gene>` | that factor's term in the gene's TF input |
| `pulse:<kinase>@<t_off>[/<tau>]` | the stimulus of that kinase from `t_off` on (minutes, tau 60) |

The app builds its bundle in process and takes no such argument, so the variants of **that** build are named in
the environment, in the same syntax, comma separated:

```bash
PHOSKINTIME_WEBAPP_VARIANTS='MAPK1->EGFR_T_693' pixi run app results_...
```

Text the syntax cannot read costs the variant and never the bundle: it is reported and the export goes on
(`sim.panels_bundle.structural_spec`, `structural_default`).

### Choosing one in the page

An export that carries variants shows a **Structure** picker above the panels, in the row below the View, Gene and Experiment lists:
*all interactions*, or one of the removed ones. Picking one re-simulates the panels of the page on that model —
the page asks the bundle for the declaration and the simulation of that variant, and the bundle answers from the
model compiled for it. The choice holds across pages and rides in the URL (`?variant=`), so a reload opens on the
same structure. Which interactions are *offered* is fixed when the folder is exported: a static page cannot zero
an edge the export did not build, because the exported SBML has no per-edge parameter to turn.

## The model it simulates

The exported copy also carries one parameter per knob of the Experiment page, with the rules that apply it, so a
knob moves a parameter and the compiled engine does the rest. Nothing is computed in JavaScript.

The app is a view of a **fitted** run. It re-simulates the model under the settings you choose; it does not refit
anything, and moving a knob does not change the run on disk.
