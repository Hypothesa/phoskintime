# The PhosKinTime app

The PhosKinTime app shows one finished network-model run in your browser, in two views:

- the **Experiment Explorer**: experiments on the run's fitted SBML model, simulated on a dense grid, with plots of
  any variable of the model, changepoints, SBGN maps and formulas, and the data and figures to save;
- the **web app**: the run as an interactive [sbmlsim-web](webapp.md) app of panels, simulated in the page, in a
  window of its own (**Web app ↗** in the Explorer's bar).

It is the second way to use PhosKinTime next to the [command line](cli.md) and the [library](library.md), and runs
the same code on the same files.

```bash
pixi run app RUN_FOLDER                        # = pixi run phoskintime app RUN_FOLDER: a finished run
pixi run phoskintime app RUN.pkt.zip           # a run bundle (phoskintime bundle create RUN_FOLDER --zip)
pixi run phoskintime app [--workspace DIR] [--port 8765] [--no-browser]   # no run yet: open a bundle in the page
python -m phoskintime.networkmodel.app RUN_FOLDER   # the same, without the command line
```

A finished run is a run folder that holds `model/model.xml` and `scalar_objective.csv`, as `phoskintime run`
writes it. The app prints a link with a session token and opens it in your browser. It serves `127.0.0.1` only. It
reads the run and never writes into it; what it derives (opened bundles, built web apps) goes into the workspace
(`--workspace`, default: the current folder). Stop it with Ctrl+C.

Started without a run, the page says how to open one: start the app again on a run folder or a bundle, or drop a
bundle on the page.

## Everything else is on the command line

Up to v0.7.1 the app was a guided page that also set up and ran projects. Those panels were removed; every one of
them has a command, and the app's page lists them too:

| Removed panel | What it did | Command |
|---|---|---|
| Project | a project from the synthetic example, or an empty one for your files | `phoskintime example FOLDER`; your own data: edit `config.toml` ([Configuration](configuration.md)) |
| Data and settings | upload the inputs, edit the main settings | edit `config.toml`; `phoskintime validate --conf CONFIG -v` shows what is read |
| Check the data | everything a run would read, checked without fitting | `phoskintime validate --conf CONFIG` |
| Run the model | start a run, follow its log, stop it | `phoskintime run --conf CONFIG` (the log on the console; Ctrl+C stops it) |
| Results and bundle | objective, multistart, parameters with labels; the run bundle | the run folder's tables ([Result directory contract](../result_directory_contract.md)); `phoskintime bundle create RUN_FOLDER --zip`, `bundle verify`, `bundle inspect` |
| Analyses and exports | `summary`, `profiles`, `design`, `insights`, `temporal`, `accumulators`, `sbml`, `petab` on a run | `phoskintime analyze NAME ...` (`--list`, `NAME --help`); `phoskintime export sbml\|petab\|standards\|webapp ...` |
| Experiments | knockout, inhibition, knockdown, pulse, dose response, design D5, with an experiment bundle | `phoskintime simulate run --model RUN_FOLDER --preset knockout --target KINASE --out OUT` ([Experiments](experiments.md)) |

The Explorer runs the same presets on the run, in the page, without writing an experiment bundle. Plots of a whole
run, from its bundle, are in [PhosKinTime-Vis](https://biovisforge.github.io/phoskintime-vis/).

The Experiment Explorer and the web app are the same as in v0.7.1: every control, plot and export of them below is
still there. What went with the panels:

| Removed | What replaces it |
|---|---|
| the steps bar (1–6) and its ☰ toggle, the project and run chips, the workspace shown in the side bar | one page: "Open a run" until a run is open, then the Explorer; the chip `run: <name>` or `bundle: <name>` |
| the runs of a project, to choose the one the Explorer opens | `phoskintime app RUN_FOLDER` for one run; any number of bundles dropped on the page, each replacing the last |
| the buttons Create the example project, Create an empty project, the uploads, Save the settings, Undo changes, the read-only `config.toml` | `phoskintime example`, editing `config.toml` |
| Check the data, Start the run, Stop the run, See the results, the live log | `phoskintime validate`, `phoskintime run` (its log on the console, Ctrl+C) |
| the summary, the Parameters / Multistart / Not in this run tables, Create and check the bundle, Download | the run folder's tables; `phoskintime bundle create\|verify\|inspect` |
| Run, Progress, Stop of each analysis, its log | `phoskintime analyze NAME` |
| the experiment routes (the Experiments card itself had left the page in v0.7.1) | `phoskintime simulate run` |
| `python -m phoskintime.networkmodel.app --max-upload-mb`; `Session(max_upload_bytes=)`, `serve(max_upload_bytes=)` | dropped: the only upload is a run bundle, at most 1 GB |
| `--workspace` as the folder of projects and runs | `--workspace` holds only what the app derives (opened bundles, built web apps) |

The routes of the panels (`/api/project`, `/api/project/input`, `/api/upload`, `/api/settings`, `/api/config`,
`/api/validate`, `/api/run`, `/api/stop`, `/api/runs`, `/api/job`, `/api/results`, `/api/bundle`, `/api/analysis`,
`/api/experiment`, `/api/experiments`, `/api/experiment-bundle`) answer 404; `/api/state` reports only the version,
the workspace and the opened run. The Explorer's own routes (`/api/explorer/...`) and `/webapp` are unchanged, except
that they take a run name or a bundle id and no project.

## Video tutorial

The app on a run of the synthetic example (`phoskintime example`), about 2½ minutes, no sound (the captions are part of the
recording; waits are cut):

1. `phoskintime app` started without a run, and the page that says how to open one;
2. a run bundle dragged onto the page, which opens it in the Explorer;
3. the time course with uncertain drives after the data (the Gaussian-process band), the variables of one gene,
   the changepoints, the observed points, a formula in LaTeX, a plot covering the window;
4. the SBGN map of the scenario, a PDF figure, a kinase knockout and its impact panels;
5. **Web app ↗**: the run as an sbmlsim-web app, simulated in the page.

It was recorded with the reduced app (`tools/record_app_video.cjs`, which says how). The drag from the desktop is
drawn by the recording script; the drop it then makes is the page's own drag-and-drop. The web app is shown in the
same window, where the app opens a window of its own. The example's values are invented curves, so neither the fit
nor any prediction means anything. The library and the command line have their own pages ([Library](library.md),
[Command line](cli.md)); the earlier video, which also showed them, showed the removed panels.

<video controls preload="metadata" width="100%">
  <source src="../assets/video/phoskintime-app.webm" type="video/webm">
  <source src="../assets/video/phoskintime-app.mp4" type="video/mp4">
  Your browser cannot play this video: <a href="../assets/video/phoskintime-app.mp4">download it (MP4)</a>.
</video>

## Experiment Explorer

The **Explorer** simulates experiments on the run's fitted SBML model (sbmlsim, the tolerances of
`phoskintime.networkmodel.sim`) and plots any variable of the model. Nothing is written into the run folder.

In the sequential and combinatorial models a phosphosite is the sum of the states that carry it, as in the fit
([Model equations: States and observed phosphosites](equations/index.md#states-and-observed-phosphosites)). The
Explorer adds these sums as the variables `Xsite_<gene>_<site>` and lists them, with the observed points, under
Phosphosites; its fold change uses the run's phospho baseline time. The single states stay under States (in the
sequential model "chain state"). Their own fold change can be very large, because the later states of a chain start
near 0.

**Select** (in the bar with the view options) opens one wide panel with two tabs, **Experiment** and **Variables**
(Ctrl+K opens the Variables tab with its search). At its foot, on both tabs, **Start** turns green when the
experiment is complete (a preset with its target, or a custom experiment with at least one change; otherwise the
panel says what is missing), and **Stop** (red) ends a running simulation. While the panel is closed, Stop is in the
bar.

**Experiment.** A preset (the time course as fitted, kinase inhibition or knockout, dose response, pulse, gene
knockdown, design D5) or a custom set of
perturbations: scale fitted parameters, optionally within a time window, or remove a kinase → site or TF → gene
interaction. The baseline (the fitted model, unperturbed) is always simulated with it.

**Time grid.** End time and number of points, log or linear spacing; up to 1,000,000 points. Above 2,000 points
the plotted variables get every point and all others 2,000 (for the impact panels and tables).

**After the last data point.** The input drives (the kinase drives and the drives of TFs without sites) follow the
measured time course; after its last time point their curve is an assumption:

| option | the drive after its last data point |
|---|---|
| hold | keeps its last value (a sustained stimulus, as the fit assumes) |
| return to baseline | decays to fold change 1 with time constant τ |
| follow the trend (slope-matched) | continues to baseline at the rate of its end slope, if it is already heading there; else held |
| follow the trend (fitted to the last points) | the same, with the rate fitted to the last four measured values |
| uncertain (Gaussian process) | a Gaussian process per drive, fitted to its log fold change over log time (Matérn ν = 5/2, mean 0: the unstimulated level); the line follows the mean, a band shows 2.5–97.5 % over the draws (a first band from 20 draws, then from all) |
| uncertain, shared GP for TF drives (experimental) | the same, but the TF drives share one length scale and noise level, fitted jointly (empirical Bayes) |

Only the drives that can affect a plotted variable are varied for the band. The fitted parameters stay fixed: the band
is the uncertainty of the input after the data, not of the fit. The continuation is one smooth formula per drive
(`phoskintime/networkmodel/app/extrapolation.py`), so the model compiles once and the draws run as one parallel scan.

**Variables.** Every state (mRNA, protein forms, total protein) and the assignment rules of the drives and rates
(phosphorylation drive of a site, kinase drive, kinase activity, TF input, mRNA synthesis), with their definitions
and linked symbols. A variable's definition (under its plot) is typeset in LaTeX: the assignment rule, or for a
state its rate of change as the sum of its reactions' rates, each marked with its reaction (see
[Formulas in LaTeX](#formulas-in-latex)); every plottable symbol in it is a link that adds its plot. Up to 24 plots; each loads when it comes into view, decimated to the screen (M4: first, last,
minimum and maximum per pixel column, so peaks survive), and at full resolution when you zoom. **⛶** makes a plot's card
cover the window, with everything it has (title, notes, definition): the same plot is resized to the window, with its
data and view (no new request, nothing drawn twice); Esc or ⛶ returns. With **observed**,
the run's measured fold changes are drawn on their curves.

**Changepoints.** With **changepoints** (toolbar, on by default) each plot marks where a curve changes its level,
for the prediction, each drawn scenario and the observed points alike: a thin dashed line per change in the curve's
colour, every second interval between the prediction's changes lightly shaded, and a small "t = …" label along each
line where it touches no other. Above the plots, a table lists which variable changed at what time, in time order:
the time, the time points it lies between (or the span of a gradual change), the curve, the level before and after,
and the direction and size of the change; a click on a row shows its plot. **Save CSV** writes every row of it
(with the run, the experiment and the quantity) as `<run>_<experiment>_changepoints_<quantity>.csv`. The PDF figures
draw the same changes.

They are the exact optimum of a Gaussian change-in-mean model, computed in the page by `cpdust.wasm` (Rust, source
in `rust/cpdust/`):

- the series is scaled by its noise, estimated from its differences (σ̂ = MAD(Δy) / (√2 · 0.6745)), and at least
  10 % of its range, so a smooth simulated curve is cut only where its level moves visibly;
- the penalty is MBIC ([Zhang and Siegmund 2007](https://doi.org/10.1111/j.1541-0420.2006.00662.x)), as in R's
  changepoint package: 3 ln n per change and ln(length) per segment;
- the optimum over all segmentations is found by optimal partitioning
  ([Jackson et al. 2005](https://doi.org/10.1109/LSP.2001.838216)) with the pruning of DUST
  ([Runge et al. 2025](https://doi.org/10.48550/arXiv.2507.02467)) in its closed one-parameter form; pruning makes it
  fast and does not change the result (the tests compare it with unpruned optimal partitioning and with PELT,
  [Killick et al. 2012](https://doi.org/10.1080/01621459.2012.737745));
- a gradual change, which this model fits as several steps the same way with no plateau between, is reported as one
  change, at the first time point past its half-way level.

t is the first time point after a step. The changes are found on the curves as first drawn (the whole time range), so
zooming does not move them. On a benchmark with known changes (piecewise-constant noisy series of 14 to 10,000
points, smooth simulation-like curves, noise only), this detector was more accurate than Bayesian online changepoint
detection ([Adams and MacKay 2007](https://doi.org/10.48550/arXiv.0710.3742)) as in augurs 0.10.3 and 6 to 240 times
faster in WebAssembly; a redraw of 12 plots of 2,000 points takes about 30 ms.

**Impact.** For a perturbed scenario: the change of every gene over time (perturbed − baseline; the 15 strongest
coloured) and each gene's log₂ ratio at the end time against the area of its change.

**Save.** The data (CSV, Parquet, NumPy with the full resolution), the SBML of each scenario as simulated (the
structural changes, parameter values and timed changes as events, checked with libSBML), and the figures as PDF
(vector, embedded fonts) in the CBC 2026 style, per plot or all plots, with the view of the page (scales, ranges)
and the changepoints. A figure's file name is the run and model family followed by the figure's title and the
experiment: `<run>_<family>_<title>_<experiment>.pdf`, for example `tnbc-m0-best_combinatorial_EGFR-mRNA_KO-EGFR.pdf`,
`..._6-plots_KO-EGFR.pdf` or `..._change-over-time-mRNA_KO-EGFR.pdf`.

### SBGN maps of an experiment

**Save → SBGN of that scenario** (the scenario chosen for the SBML) gives the scenario's model, as the Explorer simulated
it, as two SBGN-ML maps: **Process Description** (SBGN PD L1V2.1: mRNA and protein forms with their phosphosites as
state variables, one process per reaction, sources and sinks for synthesis and decay, kinase catalysis, TF stimulation
or inhibition by the sign of the fitted weight) and **Activity Flow** (SBGN AF L1V1.2: kinase → site and TF → gene
influences, positive or negative by the fitted weight). **View** draws the map in the page (drag to pan, wheel to zoom,
type a gene or kinase and Enter to find it, click a node to mark its arcs and neighbours; Esc closes); **Save .sbgn**
and the two buttons save the files, which open in SBGN viewers such as [Newt](https://newteditor.org).

The maps are made by PhosKinTime's own SBGN writer, the one of `phoskintime export standards`, from the scenario's SBML:
a removed interaction or a knockout is in the map; timed changes (pulses, washouts) are SBML events, which SBGN cannot
draw. Kinase → site weights include the kinase scale (`Kt = ck · K`). A TF with a fitted weight of exactly 0 is drawn
as modulation (sign unknown). The layout is the writer's grid (one row per gene); a viewer can lay the map out again.
Each map is checked against the SBGN-ML schema and the specification rules (libsbgnpy); the slower schematron rules
are checked by `phoskintime export standards`. Every map names libsbgnpy and its notice in its notes. Nothing is
sent outside the computer.

### The run as a web app (sbmlsim-web)

**Web app ↗** in the bar builds the run into a small interactive app of panels and opens it in a window of its
own: the model of the run, simulated in the browser. **Save → Web app of the plotted genes** builds it for the genes
currently plotted instead of the first few. [The interactive web app of a run](webapp.md) describes the page.

Each gene gets a page of three panels — mRNA `R_<gene>`, total protein `Ptotal_<gene>` and its phosphosites — with
the run's observed points under the curves, and one page shows the kinase and TF drives. A phosphosite is the site
occupancy the fit uses (`Xsite_<gene>_<site>`), never a single chain state or pattern, as in the Explorer itself
([States and observed phosphosites](equations/index.md#states-and-observed-phosphosites)).

The **Experiment** page carries knobs: which kinase is inhibited and by how much, and which gene's transcription is
reduced. A knob sets no value directly; it drives a formula the model computes (`ck_<kinase>` or `A_<gene>` scaled by
`1 - fraction`), which is the arithmetic of the Explorer's `inhibit`, `knockout` (fraction 1) and `knockdown`
presets, so the app and the Explorer give the same numbers. Nothing is evaluated in JavaScript: the formula is an
initial assignment in the model the app simulates.

The app is built once per run and gene selection under `<workspace>/.explorer_webapps/`, and holds everything it
needs: the declaration (`bundle.json`, contract `panelbundle/8`), the SBML, the model compiled to WebAssembly, the
engine, and the custom elements of [sbmlsim-web](https://github.com/matthiaskoenig/sbmlsim-web), which the installed
sbmlsim ships. Nothing is fetched from the network — the app's content security policy allows its own origin only —
and nothing is sent anywhere. The run folder is not changed: the extra rules and the knob parameters go into a copy,
and the run's own `model/model.xml` is checked to be byte-identical afterwards.

On a network model of a few hundred genes the build takes about a minute and the result is some 15 MB, most of it the
model itself.

### A run bundle in the Explorer

A run bundle (`phoskintime bundle create RUN_FOLDER --zip`, the `.pkt.zip` phoskintime-vis reads) opens in the
Explorer like a run folder: give it on the command line (`phoskintime app RUN.pkt.zip`), or drop it anywhere on the
app's page, or choose it with **choose a file**. The top bar then shows `bundle: <run>`; another bundle dropped
replaces it.

The app checks the bundle against its contract (schema and every file's sha256; contracts 1.0 and 1.1) and unpacks
what the Explorer reads into `<workspace>/.explorer_bundles/<12 characters of the zip's sha256>/<run>/`, as the run
folder has it: the model (`provenance/model/model.xml`, byte for byte), `metadata.json` (model family and baseline
times), the observed fold changes (from `tables/trajectories`) and, when the bundle has them, the Laplace posterior
draws (`arrays/posterior_draws`). Plots, observed points, bands, changepoints, definitions and the file names of figures
and data are the same as for the run folder itself. A bundle dropped again is not unpacked again. Bundles
are made only from runs that finished (`model_trajectories.csv`); a bundle larger than 1 GB is refused.

### Formulas in LaTeX

The definitions are typeset from [SBML2LaTeX](https://github.com/draeger-lab/SBML2LaTeX)
([Dräger et al. 2009](https://doi.org/10.1093/bioinformatics/btp170)), which writes a LaTeX report of an SBML model,
with [KaTeX](https://katex.org/) in the page. SBML2LaTeX is a Java program under the GPL-3.0, so it is an external
tool, like KinOpt and TFOpt: not part of PhosKinTime and not distributed with it. Build it once into your cache
(needs git, a JDK 8 or later and Apache Ant):

```bash
pixi run install-sbml2latex      # -> ~/.cache/phoskintime/sbml2latex/SBML2LaTeX-1.0-with-dependencies.jar
```

or point `PHOSKINTIME_SBML2LATEX` at a build of its jar. The script fetches SBML2LaTeX at a fixed commit and builds
it for Java 8 (its source asks for Java 6, which current compilers refuse). When the Explorer opens a run, its model
is converted once in the background (at low priority, at most two cores; about two minutes and up to 2.5 GB of memory
for a model with 450 species and 1,000 rules, seconds for a small one) and the equations are kept by the model's
sha256 in `~/.cache/phoskintime/sbml2latex/`. Until then, and without SBML2LaTeX, the definitions are shown as plain
formulas.

## Security

A random token per session (in the link; every request needs it), loopback binding and a loopback-only Host header,
and the response headers of KinOpt's and TFOpt's apps (strict Content-Security-Policy, no referrer, no framing, no
caching). The browser never sends a path or a command line: the run folder is opened from the command line only, and
the page names it by its run name. The only upload is a run bundle (a `.zip` of at most 1 GB), checked against its
contract before anything of it is read; derived files are written inside the workspace only. The policy allows
scripts only from the app itself and the compilation of WebAssembly (`'wasm-unsafe-eval'`, for the Explorer's
`cpdust.wasm` and the web app's engine), not `eval` of JavaScript. KaTeX is bundled (`static/katex`); the server
hands out only its script, style sheet and fonts, from a fixed list. No request log is written, because the URLs
carry the token.

## Third-party code and references

The page draws its plots with [uPlot](https://github.com/leeoniya/uPlot) 1.6.32 (MIT, © Leon Sorokin) and its
formulas with [KaTeX](https://github.com/KaTeX/KaTeX) 0.16.47 (MIT, © Khan Academy and other contributors), both
bundled with the app (`static/uPlot.iife.min.js`, `static/uPlot.LICENSE`; `static/katex/`, `static/katex/KaTeX.LICENSE`).
The formulas come from [SBML2LaTeX](https://github.com/draeger-lab/SBML2LaTeX)
([Dräger et al. 2009](https://doi.org/10.1093/bioinformatics/btp170); GPL-3.0, external, see above). The Explorer's variable details
(definitions with linked symbols, references, scoped search) follow
[SBML4Humans](https://github.com/matthiaskoenig/sbml4humans) (MIT, © 2021-2026 Matthias König). The SBGN maps are
written and validated with [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) 0.8.0 (MIT License, Copyright (c)
2025 Matthias König; the full notice: [THIRD_PARTY.md](https://github.com/bibymaths/phoskintime/blob/main/THIRD_PARTY.md))
on [SBGN](https://sbgn.github.io/) ([Le Novère et al. 2009](https://doi.org/10.1038/nbt.1558)). The Gaussian
processes are fitted with [scikit-learn](https://github.com/scikit-learn/scikit-learn)
([Pedregosa et al. 2011](https://jmlr.org/papers/v12/pedregosa11a.html)); the model is that of
[Rasmussen and Williams 2006](https://doi.org/10.7551/mitpress/3206.001.0001). Plot decimation follows M4
([Jugel et al. 2014](https://doi.org/10.14778/2732951.2732953)). The changepoint methods are cited in
[Changepoints](#experiment-explorer) above; all references: [Cite](cite.md).
