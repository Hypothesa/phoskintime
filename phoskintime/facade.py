"""PhosKinTime from Python in a few lines: ``phoskintime.Model`` and ``phoskintime.compare`` (the facade).

The facade opens doors to what PhosKinTime already does; every method calls the existing function and returns what
it returns. It adds no science: no model, objective, default or file format of its own.

- ``Model(study_folder)``: a study folder (``phoskintime.study``). ``.fit(**settings)`` runs it (``study.run``) and
  returns the model; a folder whose ``results/`` holds a finished run opens on the newest one (``.run_dir``).
- Reading the run: ``.explain()``, ``.equations()``, ``.parameters()``, ``.trajectories()``, ``.sensitivity()``,
  ``.steady_state()``, ``.tables()`` (``api.read_results``); figures ``.plot_fit()``, ``.plot_sensitivity()``.
- ``Model.lab``: in-silico experiments on the fitted model (``api.simulate``): ``.knockout``, ``.inhibit``,
  ``.knockdown``, ``.dose_response``, ``.pulse``, ``.cut``, and ``.next_experiment()`` (``analyze design``).
- ``.export(folder)``, ``.make_bundle()``, ``.explore()``; ``compare(models)`` (``api.compare_runs``).
- Round 2, the rest by name: run tables and files (``.activity()``, ``.rates()``, ``.figures()``, ...), the
  analyses (``.profiles()``, ``.ensemble()``, ``.temporal()``, ``.insights()``, ...; each runs ``phoskintime
  analyze`` and reads what it wrote), checks and single exports, ``Lab.interventions``/``run``/``write``, and
  ``overview(models)``.

Ids are PhosKinTime's own: proteins as in the data, sites as ``psite`` (``S_15``), observables as SBML ids.
Nothing here is imported by ``import phoskintime``: ``phoskintime.Model`` loads this module on first use.
"""
from __future__ import annotations

import tempfile
import tomllib
from pathlib import Path

__all__ = ["Lab", "Model", "NotFitted", "Served", "compare", "overview", "runner_settings"]

#: fit(...) keyword -> the runner option it sets (the config keys of the study, for this run only)
SETTINGS = {"likelihood": "--observation-model", "posterior": "--posterior-method", "priors": "--prior-file"}


class NotFitted(RuntimeError):
    """The study has no finished run yet: call ``.fit()`` first."""


def _finished(run: Path) -> bool:
    """A run folder whose fit finished (``metadata.json`` ``multistart.status = "complete"``)."""
    import json

    meta = run / "metadata.json"
    if not meta.is_file():
        return False
    try:
        return (json.loads(meta.read_text(encoding="utf-8")).get("multistart") or {}).get("status") == "complete"
    except ValueError:
        return False


def newest_run(results) -> Path | None:
    """The newest finished run in ``results``: the folder itself when it is a run (``study.run``'s default output),
    else its newest finished sub-folder; None when there is none."""
    results = Path(results)
    if not results.is_dir():
        return None
    if _finished(results):
        return results
    runs = [p for p in results.iterdir() if p.is_dir() and _finished(p)]
    return max(runs, key=lambda p: (p / "metadata.json").stat().st_mtime_ns) if runs else None


def runner_args(likelihood=None, posterior=None, priors=None) -> list[str]:
    """The runner options of ``Model.fit``'s three settings (``SETTINGS``): ``likelihood`` (``--observation-model``),
    ``posterior`` (``--posterior-method``) and ``priors`` (``--prior-file``, made absolute); None leaves the study's
    config.toml in charge."""
    out = []
    for key, value in (("likelihood", likelihood), ("posterior", posterior), ("priors", priors)):
        if value is not None:
            out += [SETTINGS[key], str(Path(value).expanduser().resolve()) if key == "priors" else str(value)]
    return out


class _AnyDefault(dict):
    """Config defaults for building the runner's parser only to read its options (every default is None)."""

    def __missing__(self, key):
        return None


def runner_settings(**settings) -> list[str]:
    """Runner options from keywords, by the runner's own parser (``runner.build_parser``): one keyword per option,
    its name the option's (``fit_evaluations_per_parameter=500``, ``sensitivity=True``,
    ``sensitivity_by_observable=True``).

    A switch (``--sensitivity``) takes only the value it sets (True); the other value is the config's to give, so
    passing it is refused rather than ignored. A ``true``/``false`` option takes a bool; a value is written as it is
    (a list for an option that takes several).

    Raises:
        TypeError: An unknown name (the message names close ones), a key the study folder sets itself (its data,
            mechanism, network, config and output folder), or a switch given the value it cannot set.
    """
    import argparse
    import difflib

    from phoskintime.networkmodel.run.runner import build_parser
    from phoskintime.study.materialize import SET_KEYS

    actions = {a.dest: a for a in build_parser(_AnyDefault())._actions if a.option_strings and a.dest != "help"}
    out = []
    for key, value in settings.items():
        if key in SET_KEYS or key in ("conf", "output_dir", "kinase_net", "tf_net", "ms", "rna"):
            raise TypeError(f"{key!r} is set by the study folder (its config.toml, data, mechanism and network)")
        act = actions.get(key)
        if act is None:
            close = difflib.get_close_matches(key, actions, n=3)
            raise TypeError(f"unknown runner setting {key!r}" + (f"; did you mean {', '.join(close)}?" if close else
                                                                 " (python -m phoskintime.networkmodel.run.runner "
                                                                 "--help lists them)"))
        flag = act.option_strings[0]
        if isinstance(act, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            on = isinstance(act, argparse._StoreTrueAction)
            if value is not on:  # a switch only sets its value; it cannot undo what the config sets
                raise TypeError(f"{key} is a switch ({flag}) and takes only {on}; to set it to {not on}, set it in "
                                "the study's config.toml")
            out.append(flag)
        elif isinstance(value, bool):
            out += [flag, "true" if value else "false"]
        elif isinstance(value, (list, tuple)):
            out += [flag, *(str(v) for v in value)] if act.nargs in ("+", "*") else [flag, ",".join(map(str, value))]
        else:
            out += [flag, str(value)]
    return out


class Model:
    """A study folder and its fitted run.

    Args:
        study_folder (str | Path): A study folder (``phoskintime study init``).

    Attributes:
        root (Path): The study folder.
        run_dir (Path | None): The run the model reads: the newest finished run in ``<study>/results``, or the one
            ``.fit()`` made; None before the first fit.
    """

    def __init__(self, study_folder):
        self.root = Path(study_folder).expanduser().resolve()
        if not (self.root / "config.toml").is_file():
            raise FileNotFoundError(f"{self.root}: not a study folder (no config.toml; phoskintime study init makes one)")
        self.run_dir = newest_run(self.root / "results")
        self._results = None

    def __repr__(self) -> str:
        return f"Model({str(self.root)!r}, run_dir={None if self.run_dir is None else str(self.run_dir)!r})"

    # ---- the fit ------------------------------------------------------------------------------------------------
    def fit(self, *, likelihood: str | None = None, posterior: str | None = None, priors=None, extra_args=(),
            output_dir=None, log=None, **settings) -> "Model":
        """Run the study (``phoskintime.study.run``) and open its run.

        Args:
            output_dir (str | Path | None): The run folder (default: ``<study>/results``, as ``study run``).
            log: The run's console output (``api.run``); default: the caller's.
            likelihood (str | None): The ``observation_model`` of this run (``log_fc_gaussian``, ...).
            posterior (str | None): ``[networkmodel.posterior] method`` of this run (``none``, ``laplace``, ``mcmc``).
            priors (str | Path | None): The priors file of this run (``prior_file``).
            extra_args (Iterable): Further runner options as on the command line (``["--cores", "2"]``;
                ``python -m phoskintime.networkmodel.run.runner --help``).
            **settings: Further runner options by name (`runner_settings`: ``cores=2``,
                ``fit_evaluations_per_parameter=500``, ``sensitivity=True``, ``sensitivity_by_observable=True``).

            A setting left out is the study's config.toml's, as ``phoskintime study run``; none is written to it.

        Returns:
            Model: self, opened on the new run.
        """
        from phoskintime import study

        args = [*runner_args(likelihood, posterior, priors), *runner_settings(**settings), *[str(a) for a in extra_args]]
        self.run_dir = Path(study.run(self.root, output_dir, args, log=log))
        self._results = None
        return self

    @property
    def _run(self) -> Path:
        if self.run_dir is None:
            raise NotFitted(f"{self.root}: no finished run in results/; call .fit() first")
        return self.run_dir

    # ---- reading the run --------------------------------------------------------------------------------------------
    def explain(self) -> str:
        """The study's mechanism in words, reaction by reaction (``api.explain_mechanism``)."""
        from phoskintime.networkmodel.run import api
        from phoskintime.study.folder import DEFAULT_MECHANISM

        st = tomllib.loads((self.root / "config.toml").read_text(encoding="utf-8")).get("study") or {}
        return api.explain_mechanism(self.root / st.get("mechanism", DEFAULT_MECHANISM))

    def equations(self) -> str:
        """The ODEs of the fitted model as Markdown, as the standards export writes ``equations.md`` (sbmlode on the
        run's SBML model, ``api.export_sbml``)."""
        from sbmlode import OdeSystem

        from phoskintime.networkmodel.run import api

        with tempfile.TemporaryDirectory(prefix="phoskintime-equations-") as tmp:
            xml = api.export_sbml(self._run, Path(tmp))  # a run folder: <out>/networkmodel_reactions.xml
            return OdeSystem.from_sbml(str(xml)).render("markdown")

    def tables(self) -> dict:
        """Every table of the run (``api.read_results``), with ``missing`` (table -> reason) and ``conditions``."""
        if self._results is None:
            from phoskintime.networkmodel.run import api

            self._results = api.read_results(self._run)
        return self._results

    def _table(self, name: str):
        res = self.tables()
        if name not in res:
            reason = res["missing"].get(name, "the run does not write it")
            raise KeyError(f"{self._run.name} has no table {name!r}: {reason}")
        return res[name]

    def parameters(self):
        """The fitted parameters (table ``parameters``), with the source of each value (``parameter_provenance``)
        joined on the name when the run records it."""
        par = self._table("parameters")
        prov = self.tables().get("parameter_provenance")
        if prov is None:
            return par
        extra = prov.drop(columns=[c for c in ("workflow", "group") if c in prov]).rename(columns={"parameter": "name"})
        return par.merge(extra, on="name", how="left")

    def trajectories(self):
        """Data and model at the observed times (table ``trajectories``: layer, protein, psite, time, value_obs,
        value_pred, ...)."""
        return self._table("trajectories")

    def steady_state(self):
        """The steady state of each protein (table ``steady_state``)."""
        return self._table("steady_state")

    def sensitivity(self, site: str | None = None, reduction: str | None = None):
        """Morris indices of the run.

        Args:
            site (str | None): None: the run-wide table ``sensitivity`` (one metric over the model). A site: its rows
                of the per-observable analysis (``sensitivity_indices_by_observable.csv``, written with
                ``sensitivity_by_observable = true``). Its observables are named ``<state>__<reduction>``
                (``X_P10001_S_5__mean``; ``sim.sensitivity.REDUCTIONS``): the site matches the observable whose id
                is ``site``, or whose state is ``site`` or ends in ``_<site>`` (``P10001_S_5``).
            reduction (str | None): The reduction (``mean``, ``max``, ``min``, ``last``); default: the only one the
                table has for the site, else ``mean``.

        Raises:
            KeyError: The run has no such table, or no such observable (the message lists those there are).
        """
        if site is None:
            return self._table("sensitivity")
        import pandas as pd

        from phoskintime.networkmodel.sim.sensitivity import BY_OBSERVABLE_CSV, REDUCTIONS

        hits = sorted(self._run.rglob(BY_OBSERVABLE_CSV))
        if not hits:
            raise KeyError(f"{self._run.name} has no {BY_OBSERVABLE_CSV}: run with sensitivity = true and "
                           "sensitivity_by_observable = true")
        df = pd.read_csv(hits[0])
        names = sorted(df["observable"].astype(str).unique())

        def split(name):  # (state, reduction) of <state>__<reduction>; (name, None) otherwise
            state, sep, red = name.rpartition("__")
            return (state, red) if sep and red in REDUCTIONS else (name, None)

        site = str(site)
        match = [n for n in names if n == site]
        if not match:
            match = [n for n in names if split(n)[0] == site or split(n)[0].endswith(f"_{site}")]
            if reduction is not None:
                match = [n for n in match if split(n)[1] == reduction]
            elif len({split(n)[1] for n in match}) > 1:
                match = [n for n in match if split(n)[1] == "mean"]
        if len(match) != 1:
            raise KeyError(f"{'no' if not match else 'more than one'} observable for {site!r}"
                           f"{'' if reduction is None else f' ({reduction})'} in {hits[0].name}"
                           f"{': ' + ', '.join(match) if match else ''}; it has {names[:20]} "
                           f"(reductions {', '.join(REDUCTIONS)})")
        return df[df["observable"].astype(str) == match[0]].reset_index(drop=True)

    # ---- figures ----------------------------------------------------------------------------------------------------
    def plot_fit(self, layer: str | None = None, site: str | None = None):
        """Data (points) against the model (lines) from ``trajectories()``: one panel per layer.

        Args:
            layer (str | None): One layer (``protein``, ``rna``, ``phospho``; as in the table) or all.
            site (str | None): A protein or a psite (``S_15``) to draw alone; default every series.

        Returns:
            matplotlib.figure.Figure
        """
        from matplotlib.figure import Figure

        df = self.trajectories()
        if layer is not None:
            df = df[df["layer"].astype(str).str.lower() == str(layer).lower()]
        if site is not None:
            df = df[(df["protein"].astype(str) == site) | (df["psite"].astype(str) == site)]
        if df.empty:
            raise KeyError(f"no trajectories for layer={layer!r}, site={site!r}")
        layers = list(dict.fromkeys(df["layer"].astype(str)))
        fig = Figure(figsize=(5 * len(layers), 3.6), layout="constrained")
        for ax, lay in zip(fig.subplots(1, len(layers), squeeze=False)[0], layers):
            part = df[df["layer"].astype(str) == lay]
            for key, s in part.groupby([part["protein"].astype(str), part["psite"].fillna("").astype(str)]):
                s = s.sort_values("time")
                label = " ".join(k for k in key if k)
                line = ax.plot(s["time"], s["value_pred"], label=label)[0]
                ax.plot(s["time"], s["value_obs"], "o", color=line.get_color(), ms=3)
            ax.set(title=lay, xlabel="time (min)", ylabel="value")
            if part.groupby(["protein", "psite"], dropna=False).ngroups <= 12:
                ax.legend(fontsize=7)
        return fig

    def plot_sensitivity(self, site: str | None = None, top: int = 15, reduction: str | None = None):
        """The Morris mu* of the parameters for ``site``, largest first, from ``sensitivity(site, reduction)`` (None:
        run-wide).

        Returns:
            matplotlib.figure.Figure
        """
        from matplotlib.figure import Figure

        df = self.sensitivity(site, reduction)
        pcol = "parameter" if "parameter" in df else "Parameter"
        df = df.sort_values("mu_star", ascending=False).head(int(top))
        fig = Figure(figsize=(6, 0.3 * len(df) + 1.2), layout="constrained")
        ax = fig.subplots()
        ax.barh(df[pcol].astype(str)[::-1], df["mu_star"][::-1])
        ax.set(xlabel="mu*", title=site or "run-wide")
        return fig

    # ---- run tables by name (round 2) -------------------------------------------------------------------------------
    def activity(self):
        """Each kinase's activity over time (table ``kinase_activity``)."""
        return self._table("kinase_activity")

    def starts(self):
        """The multistart starts, to see whether they agree on the optimum (table ``multistart``)."""
        return self._table("multistart")

    def quality(self):
        """Goodness of fit per layer and protein (table ``metrics``)."""
        return self._table("metrics")

    def dense(self):
        """The model on the dense time grid, peaks between the observations (table ``trajectories_dense``; written
        with ``dense_trajectory_points``)."""
        return self._table("trajectories_dense")

    def forms(self):
        """The generated protein forms and their sites (table ``forms``; models with generated forms only)."""
        return self._table("forms")

    def _file(self, rel: str):
        import pandas as pd

        path = self._run / rel
        if not path.is_file():
            raise FileNotFoundError(f"{self._run.name} has no {rel}")
        return pd.read_csv(path)

    def rates(self):
        """The phosphorylation input rate S of each site over time, as the run wrote it (``S_rates_picked.csv``,
        ``run/export.py`` ``export_S_rates``)."""
        return self._file("S_rates_picked.csv")

    def bounds(self):
        """The fitted parameters at or near their bounds, as the run wrote them
        (``insights/parameters/raw_theta_parameters_near_bounds.csv``, ``networkmodel/insights.py``)."""
        return self._file("insights/parameters/raw_theta_parameters_near_bounds.csv")

    def coverage(self) -> dict:
        """What the network covers, as the run wrote it (``insights/network/*.csv``: kinase_support,
        protein_observability, site_topology, tf_support): name -> DataFrame."""
        import pandas as pd

        folder = self._run / "insights" / "network"
        files = sorted(folder.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"{self._run.name} has no insights/network/*.csv")
        return {f.stem: pd.read_csv(f) for f in files}

    def figures(self) -> dict:
        """The figure files the run wrote (``plots/``, ``steady_state_summary/``, ``insights/``, ``analysis/``):
        relative path -> Path, PNG and PDF; nothing is drawn."""
        run = self._run
        return {str(p.relative_to(run)): p for p in sorted(run.rglob("*"))
                if p.suffix in (".png", ".pdf") and p.is_file() and "problem" not in p.relative_to(run).parts}

    # ---- analyses of the run (round 2; each runs ``phoskintime analyze <name>`` and reads what it wrote) ------------
    def _analyze(self, name: str, args, **kwargs) -> None:
        from phoskintime.networkmodel.run import api

        code = api.analyze(name, [str(a) for a in args], **kwargs)
        if code != 0:
            raise RuntimeError(f"phoskintime analyze {name} failed (exit {code}) on {self._run}")

    def profiles(self, *, indices=None, **options):
        """Profile likelihoods: which parameters the data pin down, and their intervals. Slow (a walk of refits per
        parameter, minutes each).

        The run's own table ``profile_likelihood`` when the fit profiled; otherwise ``phoskintime analyze profiles``
        (``analysis/milestone_profiles.py``) on the run, written to ``<run>/analysis/profiles/``, and its table.

        Args:
            indices (Iterable[int] | None): Parameter indices to profile (default: every free parameter).
            **options: The analysis's options by name (``cores=2``, ``walk="restarts"``, ``restarts=8``).

        Returns:
            pandas.DataFrame: ``profile_likelihood``, or the analysis's ``<run>_labels.csv`` (parameter, label,
                value_fit, value_data_only, lower, upper, ...).
        """
        import pandas as pd

        if indices is None and not options and "profile_likelihood" in self.tables():
            return self._table("profile_likelihood")
        args = ["--runs", self._run]
        if indices is not None:
            args += ["--indices", ",".join(str(int(i)) for i in indices)]
        for key, value in options.items():
            args += ["--" + key.replace("_", "-"), value]
        self._analyze("profiles", args)
        return pd.read_csv(self._run / "analysis" / "profiles" / f"{self._run.name}_labels.csv")

    def ensemble(self, **settings):
        """Model bands over the posterior draws on a dense time grid. Slow (one simulation per draw); needs a fit
        with ``posterior=``.

        Runs ``phoskintime analyze ensemble`` (``analysis/posterior_ensemble.py``) on the run, written to
        ``<run>/analysis/ensemble/``.

        Args:
            **settings: Keys of ``[analysis.ensemble]`` for this call (``source="laplace"``, ``n_draws=100``,
                ``n_points=500``, ``proteins="P1"``); the rest are the study config.toml's, else the defaults.
                Nothing is written to the study folder.

        Returns:
            pandas.DataFrame: The bands of every protein (``bands.csv``: time_min, time_h, per series ``__best_fit``
                and ``__q<q>``), with a ``protein`` column.
        """
        import json

        st = tomllib.loads((self.root / "config.toml").read_text(encoding="utf-8"))
        merged = {**((st.get("analysis") or {}).get("ensemble") or {}), **settings}
        with tempfile.TemporaryDirectory(prefix="phoskintime-ensemble-") as tmp:
            conf = Path(tmp) / "ensemble.toml"
            conf.write_text("[analysis.ensemble]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in merged.items()),
                            encoding="utf-8")
            self._analyze("ensemble", ["--run", self._run, "--conf", conf])
        return self._ensemble_csv("bands.csv")

    def _ensemble_csv(self, name: str):
        import pandas as pd

        folder = self._run / "analysis" / "ensemble"
        files = sorted(folder.glob(f"*/{name}"))
        if not files:
            raise FileNotFoundError(f"{self._run.name} has no analysis/ensemble/*/{name}: run .ensemble() first")
        return pd.concat([pd.read_csv(f).assign(protein=f.parent.name) for f in files], ignore_index=True)

    def phase(self):
        """Phase portraits of the ensemble (mRNA against protein, unmodified against modified, site against site):
        ``analysis/ensemble/*/phase_trajectories.csv`` with a ``protein`` column; the figures are in ``figures()``
        (``phase_portraits.png``). Needs ``.ensemble()`` first."""
        return self._ensemble_csv("phase_trajectories.csv")

    def flux(self):
        """The phosphorylation drive and flux of each site over the draws, and each kinase's share of the drive:
        ``analysis/ensemble/*/flux.csv`` with a ``protein`` column (proteins with sites). Needs ``.ensemble()``
        first."""
        return self._ensemble_csv("flux.csv")

    def posterior(self, source: str = "laplace", **options):
        """The posterior draws of the run (``api.load_draws``): one row per draw, one column per SBML parameter.

        Args:
            source (str): ``laplace`` or ``mcmc``.
            **options: ``n`` (200), ``seed`` (0), ``protein`` (mcmc).
        """
        from phoskintime.networkmodel.run import api

        return api.load_draws(self._run, source, **options)

    def temporal(self, *, samples: int = 128, seed: int = 0):
        """Which parameters drive each protein's total over time: Sobol indices (``phoskintime analyze temporal``,
        ``analysis/temporal_sensitivity.py``), written to ``<run>/analysis/temporal/``. Slow (Saltelli design).

        Returns:
            pandas.DataFrame: The ``gsa_<protein>.csv`` tables with a ``protein`` column.
        """
        import pandas as pd

        self._analyze("temporal", ["--results-dir", self._run, "--samples", int(samples), "--seed", int(seed)])
        files = sorted((self._run / "analysis" / "temporal").glob("gsa_*.csv"))
        if not files:
            raise FileNotFoundError(f"{self._run.name}: the analysis wrote no gsa_*.csv (no protein varies)")
        return pd.concat([pd.read_csv(f).assign(protein=f.stem[len("gsa_"):]) for f in files], ignore_index=True)

    def insights(self) -> dict:
        """Refractory period, kinetic lag, transcriptional saturation and feedback gain (``phoskintime analyze
        insights``, ``analysis/mechanistic_insights.py``): the sheets of ``Mechanistic_Discovery_Report.xlsx`` in
        ``<run>/analysis/insights/``, sheet -> DataFrame."""
        import pandas as pd

        self._analyze("insights", ["--output-dir", self._run])
        return pd.read_excel(self._run / "analysis" / "insights" / "Mechanistic_Discovery_Report.xlsx",
                             sheet_name=None, index_col=0)

    def accumulators(self, threshold: float = 100.0) -> str:
        """Proteins whose predicted protein rises while their mRNA does not (``phoskintime analyze accumulators``,
        ``analysis/find_protein_accumulators.py`` on ``model_trajectories.csv``): what it prints."""
        with tempfile.TemporaryFile("w+", encoding="utf-8") as out:
            self._analyze("accumulators", ["--trajectories", self._run / "model_trajectories.csv",
                                           "--threshold", float(threshold)], stdout=out)
            out.seek(0)
            return out.read()

    def subnetworks(self, folder, hops=1) -> Path:
        """The neighbourhood of each node shared by the kinase and TF networks of the run's study
        (``phoskintime analyze subnetworks``, ``analysis/export_subnetworks.py``) written to ``folder``.

        Args:
            folder (str | Path): The output folder (outside the run).
            hops (int | str): Hops around each node, or ``"auto"`` (its whole component).

        Returns:
            Path: ``<folder>/INDEX.csv``.
        """
        inputs = self._run / "study" / "inputs"
        folder = Path(folder).expanduser().resolve()
        self._analyze("subnetworks", ["--input2", inputs / "kinase_net.csv", "--input4", inputs / "tf_net.csv",
                                      "--outdir", folder, "--hops", hops])
        return folder / "INDEX.csv"

    def motifs(self):
        """Feed-forward motifs (a -> b -> c with a -> c) among the kinase -> substrate edges of the study's network,
        as the network pruning finds them (``networkpruning.api.preprocess_network``, default settings, on the
        retained triplets; its plots off). Nothing is refitted.

        Returns:
            pandas.DataFrame: ``motif_table.csv`` (motif_type, node_a, node_b, node_c, edge_mask, score and the node
                labels); empty when there is none.
        """
        import pandas as pd

        from phoskintime.networkpruning.api import preprocess_network
        from phoskintime.networkpruning.dataclasses import NetworkPreprocessingConfig

        edges = pd.read_csv(self._run / "study" / "inputs" / "kinase_net.csv")
        edges = edges.rename(columns={"GeneID": "protein", "Psite": "psite", "Kinase": "kinase"})
        config = NetworkPreprocessingConfig(generate_plots=False)
        with tempfile.TemporaryDirectory(prefix="phoskintime-motifs-") as tmp:
            preprocess_network(edges, config=config, output_dir=tmp)
            hits = sorted(Path(tmp).rglob("motif_table.csv"))
            if not hits:
                return pd.DataFrame(columns=["motif_type", "node_a", "node_b", "node_c", "edge_mask", "score"])
            return pd.read_csv(hits[0])

    # ---- checks, single exports (round 2) ---------------------------------------------------------------------------
    def check(self) -> dict:
        """Whether the study folder will run, before fitting (``phoskintime.study.check``): ok, errors, warnings,
        counts."""
        from phoskintime import study

        return study.check(self.root)

    def verify(self, bundle=None):
        """Whether the run bundle is intact (``api.check_bundle``), by default the run's own
        (``<run>/<run name>.pkt.zip``, ``api.bundle_path``).

        Returns:
            BundleCheck: ``ok`` with the errors and warnings found.
        """
        from phoskintime.networkmodel.run import api

        return api.check_bundle(bundle if bundle is not None else api.bundle_path(self._run))

    def sbml(self, folder) -> Path:
        """The fitted model as SBML (``api.export_sbml``): ``<folder>/networkmodel_reactions.xml``."""
        from phoskintime.networkmodel.run import api

        return api.export_sbml(self._run, Path(folder))

    def petab(self, folder, **options) -> dict:
        """The fit problem as PEtab (``api.export_petab``; ``log_parameters=True`` for log-scaled parameters)."""
        from phoskintime.networkmodel.run import api

        return api.export_petab(self._run, Path(folder), **options)

    def sbgn(self, folder) -> dict:
        """The SBGN Process Description and Activity Flow maps of the fitted model (``app/sbgn.py`` ``maps`` on
        ``api.export_sbml``'s model), written as ``<folder>/<run name>_pd.sbgn`` and ``_af.sbgn``.

        Returns:
            dict: ``pd`` and ``af`` -> Path.
        """
        from phoskintime.networkmodel.app.sbgn import maps

        folder = Path(folder).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="phoskintime-sbgn-") as tmp:
            xml = self.sbml(tmp)
            res = maps(Path(xml).read_text(encoding="utf-8"), self._run.name)
        out = {}
        for key in ("pd", "af"):
            out[key] = folder / f"{self._run.name}_{key}.sbgn"
            out[key].write_bytes(res[key])
        return out

    def webapp(self, folder, **options) -> Path:
        """The interactive web app of the run, a static folder to serve over HTTP (``phoskintime export webapp``,
        ``exchange/webapp.py``). Slow (compiles the model).

        Args:
            folder (str | Path): The output folder.
            **options: The export's options by name (``genes="P1,P2"``, ``points=300``, ``condition="c1"``).

        Returns:
            Path: The app's ``index.html`` (``<folder>/model/index.html``; serve its folder, e.g. ``python -m
                http.server``: opening it from disk cannot work).
        """
        from phoskintime.networkmodel.run import api

        folder = Path(folder).expanduser().resolve()
        args = ["--results", str(self._run), "--out", str(folder)]
        for key, value in options.items():
            args += ["--" + key.replace("_", "-"), str(value)]
        with api.run_config_of(self._run):  # the webapp rebuilds the run (P-21)
            code = api.export("webapp", args)
        if code != 0:
            raise RuntimeError(f"phoskintime export webapp failed (exit {code}) on {self._run}")
        pages = sorted(folder.rglob("index.html"), key=lambda p: len(p.parts))
        if not pages:
            raise FileNotFoundError(f"phoskintime export webapp wrote no index.html under {folder}")
        return pages[0]

    # ---- experiments, exports ---------------------------------------------------------------------------------------
    @property
    def lab(self) -> "Lab":
        """In-silico experiments on the fitted model (``Lab``); none of them changes the fit."""
        return Lab(self)

    def export(self, folder, **options) -> dict:
        """The COMBINE archive of the run (``api.export_standards``: SBML, equations, SBGN, CellML, SED-ML, PEtab)."""
        from phoskintime.networkmodel.run import api

        return api.export_standards(self._run, folder, **options)

    def make_bundle(self, out=None, **options) -> Path:
        """The run bundle for the viewers (``api.make_bundle``)."""
        from phoskintime.networkmodel.run import api

        return api.make_bundle(self._run, out, **options)

    def explore(self, *, block: bool = True, **options):
        """Open the run in the app (``networkmodel.app.server``).

        Args:
            block (bool): True: serve until Ctrl+C (``server.serve``) and return its exit status. False: serve in a
                background thread and return at once (``server.make_server``), so a script can go on and stop it.
            **options: ``serve``'s options (``port``, ``open_browser``, ``workspace``).

        Returns:
            int | Served: ``serve``'s exit status, or with ``block=False`` the running app (``.url``, ``.stop()``).
        """
        from phoskintime.networkmodel.app import server

        if block:
            return server.serve(source=self._run, **options)
        return Served.start(self._run, **options)


class Served:
    """The app of a run, served in a background thread (``Model.explore(block=False)``).

    Attributes:
        url (str): The page, with the session's token (do not share it).
        server: The ``ThreadingHTTPServer`` (``server.make_server``).
    """

    def __init__(self, url: str, httpd, thread):
        self.url, self.server, self._thread = url, httpd, thread

    @classmethod
    def start(cls, source, *, port: int = 0, open_browser: bool = False, workspace=None) -> "Served":
        """Open ``source`` in a new session and serve it (as ``server.serve`` does, without blocking)."""
        import threading
        import webbrowser

        from phoskintime.networkmodel.app import server

        session = server.Session(Path(workspace) if workspace is not None else Path.cwd())
        server.open_source(session, source)
        httpd = server.make_server(session, port=port)
        thread = threading.Thread(target=httpd.serve_forever, name="phoskintime-app", daemon=True)
        thread.start()
        link = server.url(httpd, session)
        if open_browser:
            webbrowser.open(link)
        return cls(link, httpd, thread)

    def stop(self) -> None:
        """Stop serving and close the port."""
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    def __repr__(self) -> str:
        return f"Served({self.url.split('?')[0]!r})"


class Lab:
    """In-silico experiments on a fitted ``Model`` (``api.simulate``).

    Each method returns the ``phoskintime.networkmodel.sim.Result`` of ``api.simulate``, with the unperturbed time
    course (scenario ``timecourse``) beside the experiment; with bands when the run has posterior draws (Laplace,
    else MCMC). Targets and sites are PhosKinTime's ids.
    """

    def __init__(self, model: Model):
        self.model = model

    def _draws(self):
        from phoskintime.networkmodel import sim
        from phoskintime.networkmodel.sim.experiments import SpecError

        for source in ("laplace", "mcmc"):
            try:
                return sim.load_draws(self.model._run, source)
            except SpecError:
                continue
        return None

    def _run(self, experiments):
        from phoskintime.networkmodel import sim
        from phoskintime.networkmodel.run import api

        fitted = sim.load(self.model._run)
        base = sim.preset("timecourse", fitted)
        return api.simulate(fitted, base + list(experiments(fitted)), draws=self._draws())

    def _preset(self, name: str, **options):
        from phoskintime.networkmodel import sim

        return self._run(lambda fitted: sim.preset(name, fitted, **options))

    def knockout(self, target: str):
        """``target`` removed (preset ``knockout``)."""
        return self._preset("knockout", target=target)

    def inhibit(self, target: str, fraction: float):
        """``target`` kinase inhibited by ``fraction`` (preset ``inhibit``)."""
        return self._preset("inhibit", target=target, fraction=fraction)

    def knockdown(self, target: str, fraction: float):
        """Transcription of ``target`` reduced by ``fraction`` (preset ``knockdown``)."""
        return self._preset("knockdown", target=target, fraction=fraction)

    def dose_response(self, target: str):
        """``target`` kinase inhibited at 0, 10, 25, 50, 75, 90 and 100 % (preset ``dose_response``)."""
        return self._preset("dose_response", target=target)

    def pulse(self, target: str, off: float, tau: float):
        """The stimulus of ``target`` kinase withdrawn at ``off`` minutes, decaying with ``tau`` minutes (preset
        ``pulse``). Both are required: the engine has no default time scale."""
        return self._preset("pulse", target=target, t_off=off, tau=tau)

    def cut(self, kinase: str, site: str):
        """The edge ``kinase`` -> ``site`` removed (``Perturbation("remove_edge")``)."""
        from phoskintime.networkmodel.sim import Experiment, Perturbation

        return self._run(lambda fitted: [Experiment(f"cut_{kinase}_{site}",
                                                    (Perturbation("remove_edge", kinase=kinase, site=site),))])

    def interventions(self):
        """Every intervention at once: each kinase inhibited to 50 % and each gene's transcription halved, one
        experiment each (preset ``d5``, design D5 of the design report). Slow (one simulation per intervention)."""
        return self._preset("d5")

    def timecourse(self, times=None):
        """The fitted model unperturbed (preset ``timecourse``), at ``times`` (minutes) or the preset's times."""
        from phoskintime.networkmodel import sim
        from phoskintime.networkmodel.run import api

        fitted = sim.load(self.model._run)
        exp = sim.preset("timecourse", fitted, **({} if times is None else {"times": tuple(times)}))
        return api.simulate(fitted, exp, draws=self._draws())

    def run(self, file):
        """The experiments of a specification file (``phoskintime.experiment/1`` JSON; ``api.read_experiments``),
        beside the unperturbed time course."""
        from phoskintime.networkmodel.run import api

        experiments = api.read_experiments(file)
        return self._run(lambda fitted: experiments)

    def write(self, result, path) -> Path:
        """The experiment bundle of a result of this lab (``sim/bundle.py`` ``write_bundle``): a folder, or
        ``.pke.zip``; read back with ``api.read_experiment_bundle``."""
        from phoskintime.networkmodel.sim.bundle import write_bundle

        return write_bundle(result, path)

    def next_experiment(self, **options):
        """The experiment designs D1-D6 scored at the fitted parameters (``api.analyze("design")``, written to
        ``<run>/analysis/design/``): one row per design, in the report's order.

        Which designs, D1's and D2's times and D5's factor are the study config.toml's ``[analysis.design]`` (the
        config the run was made with; #84); its ``"auto"`` times come from the run's own time grid.

        Args:
            **options: The analysis's options by name (``points=10``, ``seed=0``, ``rank_tol=1e-6``, ``design=file``,
                ``conf=file``: another config's ``[analysis.design]``).

        Returns:
            pandas.DataFrame: ``design``, ``description``, ``rank``, ``delta_log_det``, ``flat_min_eigenvalue``,
                ``two_sided``, ``times`` (D1 and D2: the extra times, min), and ``status`` (``ok``, or why a design
                was not scored).

        Raises:
            RuntimeError: The analysis failed (its exit code; its output says why).
        """
        import json

        import pandas as pd

        from phoskintime.networkmodel.run import api

        run = self.model._run
        args = ["--runs", str(run)]
        for key, value in options.items():
            args += ["--" + key.replace("_", "-"), str(value)]
        code = api.analyze("design", args)
        if code != 0:
            raise RuntimeError(f"phoskintime analyze design failed (exit {code}) on {run}")
        res = json.loads((run / "analysis" / "design" / run.name / "experiment_design.json").read_text())
        hat = (res.get("points") or {}).get("theta_hat") or {}
        rows = []
        for d in ("D1", "D2", "D3", "D4", "D5", "D6"):
            r = hat.get(d, {})
            rows.append({"design": d, "description": r.get("design", ""), "rank": r.get("rank"),
                         "delta_log_det": r.get("delta_log_det"), "flat_min_eigenvalue": r.get("flat_min_eigenvalue"),
                         "two_sided": r.get("two_sided"), "times": r.get("times"),
                         "status": "ok" if "rank" in r else str(r.get("failed", r.get("skipped", "not scored")))})
        return pd.DataFrame(rows)


def compare(models):
    """AIC, AICc and BIC of fitted models on the same data (``api.compare_runs`` on their run folders).

    Args:
        models (Iterable[Model | str | Path]): Models, or run folders.

    Returns:
        pandas.DataFrame: ``api.compare_runs``'s table (its refusals stay as they are).
    """
    from phoskintime.networkmodel.run import api

    return api.compare_runs([m._run if isinstance(m, Model) else Path(m) for m in models])


def overview(models):
    """One row per fitted model: optimizer, observation model, objective, starts, convergence, KKT, wall time
    (``analysis/summary_table.py`` ``run_row``, the rows of ``phoskintime analyze summary``).

    Args:
        models (Iterable[Model | str | Path] | dict): Models or run folders; a dict gives the row labels.

    Returns:
        pandas.DataFrame
    """
    import pandas as pd

    from phoskintime.networkmodel.analysis.summary_table import run_row

    items = models.items() if isinstance(models, dict) else ((None, m) for m in models)
    rows = []
    for label, m in items:
        run = m._run if isinstance(m, Model) else Path(m)
        rows.append(run_row(label or run.name, run, None))
    return pd.DataFrame(rows)
