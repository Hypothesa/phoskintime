"""The static sbmlsim-web bundle of a run: everything a page needs to simulate the model offline.

``export(run_dir, out)`` writes the bundle ``sbmlsim.serve.export`` builds — ``bundle.json`` (contract
``panelbundle/8``) with the compiled ``model.wasm`` and the engine beside it — from the declaration
``app.panels.build`` returns and the enriched SBML copy ``exchange.panels_sbml.write`` makes. The page answers its
own requests from that bundle (``endpoint="local:<name>"``), so nothing is served and nothing is fetched.

The registry is built in the process: ``sbmlsim.serve`` names a project as ``module:attribute`` on its command line,
which a run folder has no module for, while ``ModelEntry(id, project, title)`` takes the project itself. A run's own
``model/model.xml`` is never read into the bundle: only the copy is (hard rule 1).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

#: the contract of the bundle this module writes and the Explorer's page reads
BUNDLE_CONTRACT = "panelbundle/8"
#: the model id inside a bundle; one run is one model
MODEL_ID = "model"
#: the observation tables of a run that become datasets of the panels
DATASETS = ("rna", "protein", "phospho")

#: the modules whose code decides what a bundle holds; their text is part of ``recipe_fingerprint``
_RECIPE_SOURCES = ("phoskintime.networkmodel.sim.panels_bundle",
                   "phoskintime.networkmodel.app.panels",
                   "phoskintime.networkmodel.exchange.panels_sbml")
#: The page's own files, copied into every bundle (`write_standalone`); a change to them alone must rebuild too.
_PAGE_FILES = ("sbmlsim-theme.css", "webapp-shell.js")

_FINGERPRINT: str | None = None


def recipe_fingerprint() -> str:
    """What decides the content of a bundle, as a short hex digest.

    A caller that caches a built bundle must put this in its key. The bundle is a *derived* artefact: when the
    contract, the installed sbmlsim-web or the code that writes the declaration changes, a bundle built earlier is
    stale, and serving it hides the change. It cost a whole debugging session once -- a fix to the declaration was
    invisible because the cached bundle was reused and ``verify`` accepts a stale one as sound.

    The digest covers the bundle contract, the installed ``sbmlsim`` and ``sbmlsim-web`` versions, and the text of
    the modules of ``_RECIPE_SOURCES`` and of the page files ``_PAGE_FILES``, so an edit in a checkout busts it
    too. (The page files were left out once: a cached app kept the shell it was built with after the shell changed.)

    Returns:
        str: 12 hex characters, computed once per process.
    """
    global _FINGERPRINT
    if _FINGERPRINT is not None:
        return _FINGERPRINT
    import hashlib
    import importlib
    import importlib.metadata as md

    h = hashlib.sha256(BUNDLE_CONTRACT.encode())
    for dist in ("sbmlsim", "sbmlsim-core"):
        try:
            h.update(f"|{dist}={md.version(dist)}".encode())
        except Exception:  # not installed, or no metadata: the sources below still pin the recipe
            h.update(f"|{dist}=?".encode())
    for name in _RECIPE_SOURCES:
        try:
            src = Path(importlib.import_module(name).__file__)
            h.update(b"|")
            h.update(hashlib.sha256(src.read_bytes()).digest())
        except Exception:  # a frozen build has no source to read
            h.update(f"|{name}=?".encode())
    static = Path(__file__).resolve().parents[1] / "app" / "static"
    for name in _PAGE_FILES:
        src = static / name
        h.update(f"|{name}|".encode())
        h.update(hashlib.sha256(src.read_bytes()).digest() if src.is_file() else b"?")
    _FINGERPRINT = h.hexdigest()[:12]
    return _FINGERPRINT


def write_datasets(run_dir, data_dir, *, condition: str | None = None) -> Path | None:
    """Write a run's observed points where the bundle's reader looks for them.

    ``PanelData.dataset`` is read by ``sbmlsim.data.load_pkdb_dataframe``, whose layout is
    ``<data_path>/<study>/.<dataset>.tsv``, tab separated, the study being the dataset id up to its first underscore.
    The three tables of ``observations_scaled/`` (``rna``, ``protein``, ``phospho``) are copied into that layout
    with their columns (``protein``, ``psite``, ``time``, ``fc``) plus the ``time_unit`` and ``fc_unit`` a dataset
    annotates units with, so ``PanelData.sel`` selects a series and the reader can convert it.

    Args:
        run_dir (Path | None): The run folder.
        data_dir (Path): The directory to write into, which becomes ``Project.data_path``.
        condition (str | None): Only the rows of this experimental condition (the tables' ``condition`` column),
            for a condition's web app; None copies every row.

    Returns:
        Path | None: ``data_dir`` when a table was written, else None.

    Raises:
        ValueError: ``condition`` given and a table has no ``condition`` column.
    """
    import pandas as pd

    if run_dir is None:
        return None
    data_dir = Path(data_dir)
    written = False
    for name in DATASETS:
        src = Path(run_dir) / "observations_scaled" / f"{name}.csv"
        if not src.is_file():
            continue
        folder = data_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(src)
        if condition is not None:
            if "condition" not in frame.columns:
                raise ValueError(f"{src}: no condition column, so no rows of condition {condition!r}")
            frame = frame[frame["condition"].astype(str) == str(condition)]
        # a dataset annotates a column's unit with a '<column>_unit' column (sbmlsim.data.DataSet.from_df):
        # the run's times are minutes and its values fold changes
        frame["time_unit"] = "min"
        frame["fc_unit"] = "dimensionless"
        frame.to_csv(folder / f".{name}.tsv", sep="\t", index=False)
        written = True
    return data_dir if written else None


def write_bands(run_dir, sbml_path, *, perturbed: dict | None = None) -> int:
    """Give the exported model the distributions a reader draws its band from; how many, or 0.

    The only live band sbmlsim-web can draw is one it samples itself, from the ``distrib`` uncertainty of the
    SBML: the bundle carries the recipe and the engine in the browser runs the draws in the same request as the
    curve, so the band follows every knob instead of being a picture taken at the defaults.

    The distributions come from the run's own multistart, which is the only uncertainty a PhosKinTime run
    stores (`phoskintime.networkmodel.sim.bands`). A run with no usable multistart simply gets no band, which
    is the honest outcome: nothing here invents one.

    Args:
        run_dir (Path | None): The run folder, or None for a model without a run.
        sbml_path (Path): The exported copy of the model, modified in place.
        perturbed (dict | None): ``{SBML id: (pf, pa)}``, one condition's perturbations
            (``exchange.standards.condition_plan``): each member's value of such a parameter becomes
            ``value * pf + pa``, as the condition's model has it. None leaves the members as fitted.

    Returns:
        int: How many parameters were given a distribution; 0 when the run carries no usable ensemble.
    """
    if run_dir is None:
        return 0
    from phoskintime.networkmodel.sim import bands as B

    try:
        draws = B.multistart_draws(run_dir)
        if perturbed:
            draws = perturb_draws(draws, perturbed)
        formulas = B.distribution_formulas(draws)
    except B.BandError:
        return 0          # no multistart, too few converged starts, or nothing that moves: no band
    except (OSError, KeyError, ValueError):
        return 0          # a run whose spec or multistart cannot be read is not a reason to fail the export
    if not formulas:
        return 0
    return B.write_distributions(sbml_path, sbml_path, formulas, name="multistart")


def perturb_draws(frame, perturbed: dict):
    """The draws of the shared θ as one condition has them: every column ``id`` of ``perturbed`` becomes
    ``value * pf + pa`` (``data.conditions.apply_overrides``, composed; ``exchange.petab_conditions``).

    Args:
        frame (pandas.DataFrame): Draws, one column per SBML parameter (``bands.multistart_draws``).
        perturbed (dict): ``{SBML id: (pf, pa)}``.

    Returns:
        pandas.DataFrame: A copy, with its ``attrs``.
    """
    out = frame.copy()
    for pid, (pf, pa) in perturbed.items():
        if pid in out.columns:
            out[pid] = out[pid].to_numpy(dtype=float) * float(pf) + float(pa)
    out.attrs = dict(frame.attrs)
    return out


def seed_ensemble_draws(bundle_dir, run_dir, *, seed: int = 0, perturbed: dict | None = None) -> int:
    """Replace the bundle's drawn parameter vectors with the run's own ensemble, and return how many panels changed.

    This is what makes the live band mean something. The export draws the band's parameter vectors as a Latin
    hypercube of the distrib *marginals*, one distribution per parameter and no correlation between them --
    `sbmlsim.serve.export` never passes a correlation, and distrib has nowhere to carry one. For a fit whose
    uncertainty lies in a correlated subspace that is catastrophic: the members of this run's multistart differ
    almost entirely along directions in which their effects cancel, so sampling each parameter independently
    explores combinations the data rule out.

    Measured on a 206-gene distributive benchmark run (v0.7.x), against the same ensemble simulated in Python
    (``sim.simulate(draws=...)``, 28 members):

    | curve | correlated | independent marginals | with this |
    |---|---|---|---|
    | ``X_ABL2_Y_439`` | 0.0055 | 0.5370 (98x) | 0.0070 (1.3x) |
    | ``X_ABL2_S_620`` | 0.0077 | 0.9251 (120x) | 0.0069 (0.9x) |
    | ``X_ABL2_S_936`` | 0.0081 | 0.4817 (59x) | 0.0080 (1.0x) |

    No choice of marginals fixes the independent band: 28 members span 27 directions in 308 dimensions, and a
    product of marginals cannot represent a rank-27 subspace. The joint rows can, and the bundle's draw matrix
    is exactly a list of joint rows, so they go in as they are.

    The distributions stay in the SBML even though their marginals are no longer sampled: they are what makes
    the export emit the uncertainty block at all, and what fixes which parameters the block covers.

    Args:
        bundle_dir (Path): The bundle directory, holding ``bundle.json``.
        run_dir (Path | None): The run whose ensemble to use, or None to leave the bundle alone.
        seed (int): The seed of the choice of rows, when the block wants fewer than the ensemble has.
        perturbed (dict | None): One condition's perturbations (``write_bands``): the rows are those of the
            condition's model. None leaves them as fitted.

    Returns:
        int: How many panels had their draws replaced; 0 when there is no ensemble or no band.
    """
    if run_dir is None:
        return 0
    import numpy as np

    from phoskintime.networkmodel.sim import bands as B

    path = Path(bundle_dir) / "bundle.json"
    if not path.is_file():
        return 0
    try:
        frame = B.multistart_draws(run_dir)
    except (B.BandError, OSError, KeyError, ValueError):
        return 0
    if perturbed:
        frame = perturb_draws(frame, perturbed)
    payload = json.loads(path.read_text(encoding="utf-8"))
    # every variant is answered separately and each carries its own draws: a bundle with structural variants
    # would otherwise keep the independent marginals in all but the default one
    panels = {f"{variant}/{pid}": panel
              for variant, answers in (payload.get("answers") or {}).items()
              for pid, panel in ((answers or {}).get("panels") or {}).items()}
    changed = 0
    for panel in panels.values():
        run = panel.get("run") or {}
        block = run.get("uncertainty")
        if not block or not block.get("draws"):
            continue
        names = [n for n in block.get("parameters", []) if n in frame.columns]
        if len(names) != len(block.get("parameters", [])):
            continue          # the block covers a parameter the ensemble does not: leave it as the export made it
        wanted = len(block["draws"])
        rows = frame[names].to_numpy(dtype=float)
        if len(rows) >= wanted:   # spread the choice over the ensemble instead of taking its first members
            pick = np.linspace(0, len(rows) - 1, wanted).round().astype(int)
        else:
            pick = np.resize(np.arange(len(rows)), wanted)
        block["draws"] = [[float(x) for x in rows[i]] for i in pick]
        block["fit"] = "multistart ensemble"
        changed += 1
    if changed:
        path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return changed


#: the structural experiments the app can offer, as ``(variant id, label, [Perturbation])``.
#:
#: Each one is a **separate model**: `pulse` and `remove_edge` rewrite the SBML's assignment rules rather than
#: set a parameter (`phoskintime.networkmodel.sim.experiments.apply_structure`), so no knob can express them --
#: a knob sets a value, these change what the model *is*. The library's own mechanism for that is a variant of
#: the project which a reader switches to (`sbmlsim.panel.AppVariant`), and `compile_models` compiles every
#: variant the bundle carries. That is the cost: one more SBML and one more compiled model each, so the set has
#: to be chosen rather than enumerated.
#:
#: Empty by default -- an export nobody asked for a variant costs nothing -- and overridden per call: ``export``
#: and ``project_of`` take ``structural``, ``phoskintime export webapp`` takes ``--remove-edge`` (and
#: ``--pulse``), and a build no argument reaches, the app's own, reads the environment variable ``VARIANTS_ENV``
#: (`structural_default`). Nothing here has to be edited to ship a variant.
STRUCTURAL: tuple = ()

#: the environment variable naming the structural variants of an export, in the syntax of `structural_spec`
VARIANTS_ENV = "PHOSKINTIME_WEBAPP_VARIANTS"


def structural_spec(text) -> tuple:
    """Read structural variants from text: ``(variant id, label, [Perturbation])`` per entry, as ``STRUCTURAL``.

    One entry per comma, each naming an interaction to remove or a stimulus to withdraw:

    | entry | what it is |
    |---|---|
    | ``MAPK1->EGFR_T_693`` | the kinase MAPK1 leaves the inflow of the site ``EGFR_T_693`` (``<kinase>-><gene>_<site>``) |
    | ``tf:MYC->ABL2`` | the transcription factor MYC leaves the TF input of the gene ABL2 |
    | ``pulse:EGFR@30/60`` | the stimulus of the kinase EGFR is withdrawn at 30 min and relaxes with tau 60 min (``@<t_off>/<tau>``, both required) |
    | ``renormalise:MAPK1->EGFR_T_693``, ``renormalise:tf:MYC->ABL2`` | the interaction removed with ``renormalise``: the other edges of its row take over its share (`experiments`) |

    The ids are the model's own names, as a perturbation of `experiments` takes them; a target the model does not
    have is skipped where the variant is written (`structural_variants`), not here.

    Args:
        text (str | None): The entries, comma separated; ``None`` or empty text is no variant.

    Returns:
        tuple: ``(variant id, label, [Perturbation])`` per entry, in the order they are named.

    Raises:
        ValueError: Naming the entry, for one this syntax cannot read.
    """
    from phoskintime.networkmodel.sim.experiments import Perturbation
    from phoskintime.networkmodel.sim.model import sbml_id

    out: list = []
    for raw in str(text or "").split(","):
        entry = raw.strip()
        if not entry:
            continue
        if entry.lower().startswith("pulse:"):
            body = entry.split(":", 1)[1].strip()
            kinase, _, timing = body.partition("@")
            t_off, _, tau = timing.partition("/")
            try:
                off = float(t_off)
                relax = float(tau)
            except ValueError:
                raise ValueError(f"{entry!r}: a pulse is '<kinase>@<t_off>/<tau>' in minutes, e.g. 'pulse:EGFR@30/60' "
                                 "(no default time scale)") from None
            vid = f"pulse_{sbml_id(kinase.strip())}_{off:g}"
            out.append((vid, f"{kinase.strip()} withdrawn at {off:g} min",
                        [Perturbation("pulse", kinase.strip(), t_off=off, tau=relax)]))
            continue
        renorm = entry.lower().startswith("renormalise:")
        if renorm:
            entry = entry.split(":", 1)[1].strip()
        is_tf = entry.lower().startswith("tf:")
        body = entry.split(":", 1)[1].strip() if is_tf else entry
        source, sep, target = (s.strip() for s in body.partition("->"))
        if not sep or not source or not target:
            raise ValueError(f"{entry!r}: an interaction is '<kinase>-><gene>_<site>', 'tf:<tf>-><gene>' or "
                             f"'pulse:<kinase>@<t_off>', each optionally after 'renormalise:'")
        vid, also = ("_renormalised", ", the others take over") if renorm else ("", "")
        if is_tf:
            out.append((f"no_tf_{sbml_id(source)}_{sbml_id(target)}{vid}", f"without {source} on {target}{also}",
                        [Perturbation("remove_edge", tf=source, gene=target, renormalise=renorm)]))
        else:
            import re

            # '<gene>_<residue>_<position>' reads as '<gene> <residue><position>' in the picker
            shown = re.sub(r"_([A-Za-z])_(\d+)$", r" \1\2", target).replace("_", " ")
            out.append((f"no_{sbml_id(source)}_{sbml_id(target)}{vid}", f"without {source} on {shown}{also}",
                        [Perturbation("remove_edge", kinase=source, site=target, renormalise=renorm)]))
    return tuple(out)


def structural_default() -> tuple:
    """The structural variants of an export no caller named any for: ``STRUCTURAL``, or what the environment names.

    The app builds its bundle in process (`networkmodel.app.explorer.Explorer.webapp`) and takes no such argument,
    so the owner names the variants of *that* build in the environment -- ``PHOSKINTIME_WEBAPP_VARIANTS``, read
    here -- rather than by editing `STRUCTURAL`. Unreadable text is reported and no variant is carried: a bundle
    is worth more than the typo in a variable.

    Returns:
        tuple: ``(variant id, label, [Perturbation])`` per variant; empty when neither names one.
    """
    import os

    if STRUCTURAL:
        return tuple(STRUCTURAL)
    text = os.environ.get(VARIANTS_ENV, "")
    if not text.strip():
        return ()
    try:
        return structural_spec(text)
    except ValueError as exc:
        import logging

        logging.getLogger(__name__).warning(
            f"{VARIANTS_ENV} names no structural variant the export can read: {exc}")
        return ()


def structural_variants(model, out_dir, wanted) -> tuple:
    """Write one SBML per structural experiment and return ``({variant id: path}, (AppVariant, ...))``.

    ``model`` is the model the panels run on and not the run's own: a variant is simulated by the same panels as
    the default, whose curves read the occupancy rules and whose knobs read the parameters that
    `exchange.panels_sbml.enriched` adds. Derived from the run's model instead, a variant would be missing both,
    and every curve of it would come back null.

    Args:
        model: A ``FittedModel`` of the **exported** copy (`project_of` passes the enriched one).
        out_dir (Path): Where the variant SBML is written, beside the default copy.
        wanted (iterable): ``(variant id, label, [Perturbation])`` as in ``STRUCTURAL``.

    Returns:
        tuple: the project's extra variants, and their declarations for ``App.variants``.
    """
    from sbmlsim.panel import AppVariant

    from phoskintime.networkmodel.sim.experiments import SpecError, apply_structure

    paths: dict = {}
    declared: list = []
    for vid, label, perturbations in wanted or ():
        try:
            sbml = apply_structure(model, list(perturbations))
        except (SpecError, ValueError, KeyError):
            continue            # a target this model does not have: the variant is skipped, not faked
        path = Path(out_dir) / f"{vid}.xml"
        path.write_text(sbml, encoding="utf-8")
        paths[vid] = path
        declared.append(AppVariant(id=vid, label=label))
    return paths, tuple(declared)


def condition_model(run_dir, condition):
    """The fitted model of one condition of a multi-condition run, as the web app runs it.

    The condition's plan at θ̂ (``exchange.standards.condition_plan``: its own drive, initial state and declared
    perturbations) written as SBML exactly as a single-condition run writes ``model/model.xml``
    (``exchange.sbml.write_fitted_model``), and read back as a ``FittedModel``. The run's own ``model/model.xml``,
    the merged model of every condition, is not touched.

    Args:
        run_dir (Path): The finished run folder.
        condition (str): The condition id.

    Returns:
        tuple: ``(FittedModel, perturbed, record)``: the model, the condition's ``{SBML id: (pf, pa)}`` and its
        ``condition_record``.

    Raises:
        ValueError: The written model has SBML errors.
    """
    import tempfile

    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.exchange.standards import condition_plan
    from phoskintime.networkmodel.sim.model import FittedModel

    run_dir = Path(run_dir)
    made = condition_plan(run_dir, condition)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.xml"
        result = sm.write_sbml(made.plan, made.start, path, provenance={"run": run_dir.name,
                                                                         "condition": str(condition)})
        if result["errors"]:
            raise ValueError(f"condition {condition}: the model has {result['errors']} SBML errors")
        text = path.read_text(encoding="utf-8")
    model = FittedModel.from_sbml(text, f"{run_dir / 'model' / 'model.xml'} [condition {condition}]")
    return model, made.perturbed, made.record


def project_of(run_dir, out_dir, *, genes=None, points: int = 300, data: bool = True, model=None,
               bands: bool = True, structural=None, condition: str | None = None, _perturbed: dict | None = None,
               end: float | None = None):
    """The ``sbmlsim.project.Project`` of a run, with its enriched SBML copy written into ``out_dir``.

    Args:
        run_dir (Path | None): The run folder.
        out_dir (Path): Where the SBML copy is written.
        genes (list | None): The genes to give a page (see ``app.panels.build``).
        points (int): Points per curve.
        data (bool): Attach the observed points.
        model: A ``FittedModel``; read from ``run_dir`` when omitted.
        bands (bool): Write the run's parameter distributions into the exported copy, so every panel draws a
            band the reader's own engine samples (``write_bands``).
        structural (iterable | None): Structural experiments to carry as variants (``structural_variants``);
            ``None`` takes `structural_default`.
        end (float | None): The curves' last time (minutes); None: the run's last observed time (required without a run).
        condition (str | None): One experimental condition of a multi-condition run: the model is the condition's
            own (``condition_model``, unless ``model`` is given), the band's members carry its perturbations, the
            observed points are its rows only. None: a run of one condition, as always.
        _perturbed (dict | None): Internal: the condition's perturbations, when ``model`` was made by
            ``condition_model`` already.

    Returns:
        tuple: ``(Project, App)``.

    Raises:
        ConditionError: A multi-condition run without ``condition`` (``exchange.standards.require_condition``).
    """
    from sbmlsim.panel import AppVariant
    from sbmlsim.project import Project

    from phoskintime.networkmodel.app import panels as P
    from phoskintime.networkmodel.exchange import panels_sbml
    from phoskintime.networkmodel.sim.model import FittedModel

    run_dir = Path(run_dir) if run_dir is not None else None
    out_dir = Path(out_dir)
    if run_dir is not None:
        from phoskintime.networkmodel.exchange.standards import require_condition

        condition = require_condition(run_dir, condition, "the web app")
    perturbed = _perturbed
    if model is None and condition is not None:
        model, perturbed, _record = condition_model(run_dir, condition)
    if model is None:
        from phoskintime.networkmodel import sim

        model = sim.load(run_dir)
    run_file = (run_dir / "model" / "model.xml") if run_dir is not None else None
    copy = panels_sbml.write(model, out_dir, run_file=run_file)
    # The band is written into this copy, never into the run: a run folder is the record of a fit. It has to
    # happen before the panels are built, because a panel declares its band and the declaration has to agree
    # with the file the engine will run on.
    if condition is None:
        declared = write_bands(run_dir, copy) if bands else 0
        app, panel_map = P.build(run_dir, genes=genes, points=points, data=data, model=model,
                                 uncertainty=declared > 0, end=end)
        data_path = write_datasets(run_dir, out_dir / "data") if data else None
    else:
        # θ is shared, so the multistart is every condition's; each member carries this condition's perturbations
        declared = write_bands(run_dir, copy, perturbed=perturbed) if bands else 0
        app, panel_map = P.build(run_dir, genes=genes, points=points, data=data, model=model,
                                 uncertainty=declared > 0, condition=condition, end=end,
                                 title=f"{run_dir.name} ({condition})")
        data_path = write_datasets(run_dir, out_dir / "data", condition=condition) if data else None
    extra = {"data_path": data_path} if data_path is not None else {}
    wanted = structural_default() if structural is None else structural
    extra_variants: dict = {}
    named: tuple = ()
    if wanted:
        # a variant is derived from the exported copy, which carries the occupancy rules and the knob parameters
        # the panels read: one of the run's own model would answer every curve of every panel with null
        panel_model = FittedModel.from_sbml(copy.read_text(encoding="utf-8"), str(copy))
        extra_variants, named = structural_variants(panel_model, out_dir, wanted)
    if named:
        # the default is named too, so the reader's picker offers the whole model as a choice and not only the
        # removals: the library shows the picker for more than one variant and marks the one it is in by id
        app = app.model_copy(update={"variants": (AppVariant(id="default", label="all interactions"),
                                                  *app.variants, *named)})
    project = Project(name=app.title, root=out_dir, variants={"default": copy, **extra_variants},
                      panels=panel_map, app=app, **extra)
    return project, app


def export(run_dir, out_dir, *, genes=None, points: int = 300, data: bool = True, model=None,
           model_id: str = MODEL_ID, bands: bool = True, structural=None, condition: str | None = None,
           end: float | None = None) -> Path:
    """Write the static bundle of a run and return its directory (``out_dir/<model_id>``).

    Args:
        run_dir (Path | None): The run folder.
        out_dir (Path): The export directory (created when missing).
        genes (list | None): The genes to give a page.
        points (int): Points per curve.
        data (bool): Attach the observed points.
        model: A ``FittedModel``; read from ``run_dir`` when omitted.
        model_id (str): The model id inside the bundle.
        bands (bool): Write the run's parameter distributions into the exported model, so every panel draws an
            uncertainty band the reader's own engine samples (``write_bands``).
        structural (iterable | None): Structural experiments to carry as variants a reader switches to
            (``structural_variants``); each costs one more SBML and one more compiled model. ``None`` takes
            `structural_default`, which reads the environment.
        end (float | None): The curves' last time (minutes); None: the run's last observed time (required without a run).
        condition (str | None): One experimental condition of a multi-condition run, whose web app this is: the
            condition's own model at θ̂ (drive, initial state, declared perturbations; ``condition_model``), the
            run's multistart band with the condition's perturbations, and the condition's observed points only. A
            multi-condition run needs one; None (a run of one condition) exports as always. A ``model`` given with
            a condition is taken as that condition's, and the band's members are then left as fitted.

    Returns:
        Path: The bundle directory, holding ``bundle/bundle.json`` and the compiled model.

    Raises:
        ValueError: A panel the bundle cannot carry (from ``sbmlsim.serve.export.build_bundle``).
        ConditionError: A multi-condition run without ``condition``, or one it does not have
            (``exchange.standards.require_condition``, a ValueError).
    """
    from sbmlsim.serve.export import export_bundles
    from sbmlsim.serve.runner import ModelEntry, ModelRegistry

    out_dir = Path(out_dir)
    perturbed = None
    if run_dir is not None:
        from phoskintime.networkmodel.exchange.standards import require_condition

        condition = require_condition(run_dir, condition, "the web app")
    elif condition is not None:
        raise ValueError(f"condition {condition!r} needs the run folder")
    if condition is not None:
        if model is None:
            model, perturbed, _record = condition_model(run_dir, condition)
        project, app = project_of(run_dir, out_dir / "sbml", genes=genes, points=points, data=data, model=model,
                                  bands=bands, structural=structural, condition=condition, _perturbed=perturbed,
                                  end=end)
    else:
        project, app = project_of(run_dir, out_dir / "sbml", genes=genes, points=points, data=data, model=model,
                                  bands=bands, structural=structural, end=end)
    registry = ModelRegistry({model_id: ModelEntry(id=model_id, project=project, title=app.title)})
    written = export_bundles(registry, out_dir)
    bundle_dir = written[0]
    if bands:
        # the export drew the band from independent marginals; the ensemble's own rows carry its correlation
        if condition is None:
            seed_ensemble_draws(bundle_dir, run_dir)
        else:
            seed_ensemble_draws(bundle_dir, run_dir, perturbed=perturbed)
    compile_models(bundle_dir)
    write_web_assets(bundle_dir)
    write_standalone(bundle_dir, title=app.title)  # the folder opens on its own, served statically
    return bundle_dir


def compile_models(bundle_dir) -> list[Path]:
    """Compile every SBML the bundle carries, beside it, so the page needs nothing from the network.

    ``sbmlsim.serve.export`` writes ``bundle.json`` and the SBML of each model key, and names the folder of the key
    as its ``compiled``; the engine of the browser is written by ``sim.web.compile_web`` (``model.wasm``,
    ``model.json``, ``engine.wasm``, ``mathlib.wasm``, ``plot.wasm``, ``sbmlsim-core.js``). Compiling the bundle's own
    SBML, not
    the model it came from, keeps the compiled model and the declaration in step.

    Args:
        bundle_dir (Path): The bundle directory.

    Returns:
        list: The folders compiled into.
    """
    from phoskintime.networkmodel.sim.model import FittedModel
    from phoskintime.networkmodel.sim.web import compile_web

    out = []
    for sbml in sorted(Path(bundle_dir).glob("models/*/model.xml")):
        compile_web(FittedModel.from_sbml(sbml.read_text(encoding="utf-8"), str(sbml)), sbml.parent)
        out.append(sbml.parent)
    return out


#: the shell of the portable export. Relative paths only, no session token and no server API: the bundle answers
#: the page's own requests, so the folder *is* the app.
_STANDALONE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="sbmlsim-theme.css">
<style>
  html, body { height: 100%%; }
  body { margin: 0; background: var(--pkv-bg); color: var(--pkv-ink);
         font: 14px/1.5 system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
         display: flex; flex-direction: column; }
  #bar { display: flex; gap: .6rem; align-items: baseline; padding: .5rem .9rem;
         border-bottom: 1px solid var(--pkv-border); background: var(--pkv-surface); }
  #bar .hint { color: var(--pkv-ink-3); font-size: .8rem; }
  #bar button { margin-left: auto; background: none; border: 1px solid var(--pkv-border);
                color: var(--pkv-ink); border-radius: 6px; padding: .2rem .5rem; cursor: pointer; }
  #host { flex: 1 1 auto; min-height: 0; overflow: auto; }
  #msg { padding: 1rem .9rem; color: var(--pkv-ink-2); }
  #msg.bad { color: var(--pkv-bad-ink); }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
</style>
</head>
<body>
<div id="bar">
  <b>__TITLE__</b>
  <span class="hint">simulated in this page &middot; nothing is sent anywhere</span>
  <button type="button" id="theme" aria-label="light or dark">&#9680;</button>
</div>
<div id="msg">loading the model &hellip;</div>
<div id="host"></div>
<script src="%(compiled)s/sbmlsim-core.js"></script>
<script src="web/sbmlsim-web.iife.js"></script>
<script src="webapp-shell.js"></script>
<script>
(function () {
  var msg = document.getElementById('msg');
  var saved = null;
  try { saved = localStorage.getItem('phoskintime-theme'); } catch (e) { saved = null; }
  if (saved) { document.documentElement.dataset.theme = saved; }
  document.getElementById('theme').addEventListener('click', function () {
    var next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('phoskintime-theme', next); } catch (e) { /* a file:// page has no storage */ }
  });

  function bytes(path) { return fetch(path).then(function (r) {
    if (!r.ok) { throw new Error(path + ' (' + r.status + ')'); }
    return r.arrayBuffer();
  }).then(function (b) { return new Uint8Array(b); }); }

  var C = '%(compiled)s/';
  // Each variant of the model has a compiled model of its own, under the path the bundle names for it, and the
  // endpoint asks for those paths as it answers: the page cannot know them before it has read bundle.json, so
  // the files go in after it. The engine, the math library and the renderer are the same for every variant.
  var dirsOf = function (text) {
    var seen = ['%(compiled)s'];
    var models = (JSON.parse(text) || {}).models || {};
    Object.keys(models).forEach(function (key) {
      var dir = String((models[key] || {}).compiled || '').replace(/[/]+$/, '');
      if (dir && seen.indexOf(dir) < 0) { seen.push(dir); }
    });
    return seen;
  };
  fetch('bundle.json').then(function (r) {
    if (!r.ok) { throw new Error('bundle.json (' + r.status + ')'); }
    return r.text();
  }).then(function (text) {
    var names = [];
    dirsOf(text).forEach(function (dir) {
      names.push(dir + '/model.wasm', dir + '/model.json', dir + '/model.xml');
    });
    return Promise.all([
      bytes(C + 'engine.wasm'), bytes(C + 'mathlib.wasm'), bytes(C + 'plot.wasm'),
      Promise.all(names.map(bytes))
    ]).then(function (got) {
      var files = {};
      names.forEach(function (name, i) { files[name] = got[3][i]; });
      // a renderer is the object of four pieces: sbmlsim-web calls attachFigure(figure, plot, spec) and checks
      // that boxStats and histogram are functions. As the Plot alone, every panel simulates and draws nothing.
      return window.sbmlsimCore.loadPlot(got[2]).then(function (drawer) {
        window.sbmlsimWeb.registerRenderer({
          plot: drawer,
          attachFigure: window.sbmlsimCore.attachFigure,
          boxStats: window.sbmlsimCore.boxStats,
          histogram: window.sbmlsimCore.histogram
        });
        var endpoint = window.sbmlsimCore.createInlineEndpoint({
          bundle: text, files: files, engine: got[0], mathlib: got[1]
        });
        // the name carries the local: prefix itself, and the panels name the very same string
        window.sbmlsimWeb.registerEndpoint('local:%(model)s', endpoint);
        // the page is composed from <sbmlsim-panel> elements, so the parameter table can read what they drew
        var BASE = 'https://phoskintime.invalid';
        var ask = function (path) {
          return endpoint(BASE + path).then(function (r) {
            if (!r.ok) { throw new Error(path + ' (' + r.status + ')'); }
            return r.json();
          });
        };
        var seen = {};
        // the declaration of a panel is the one of the variant shown: a reader switching the structure gets the
        // curve labels and units of the model it switched to
        var panelOf = function (id, variant) {
          var key = (variant || '') + ' ' + id;
          if (!seen[key]) {
            seen[key] = ask('/api/models/%(model)s/panels/' + encodeURIComponent(id)
                            + (variant ? '?variant=' + encodeURIComponent(variant) : ''));
          }
          return seen[key];
        };
        return ask('/api/models/%(model)s/app').then(function (declaration) {
          msg.remove();
          window.pktShell.mount({
            endpoint: 'local:%(model)s', model: '%(model)s', app: declaration,
            panelOf: panelOf, host: document.getElementById('host')
          });
        });
      });
    });
  }).catch(function (err) {
    msg.className = 'bad';
    msg.innerHTML = 'this page could not load the model: ' + String(err.message || err)
      + '.<br>Serve the folder over HTTP -- <code>python -m http.server</code> in it, then open the address it '
      + 'prints. Opening index.html straight from disk (file://) cannot work: the browser refuses the modules, '
      + 'the WebAssembly and the Web Workers this app is built from.';
  });
}());
</script>
</body>
</html>
"""

#: what the exported folder is and how to open it, beside the page
_STANDALONE_README = """# __TITLE__

An interactive app of this PhosKinTime run: a panel per gene, simulated in the browser. The model, the solver and
the user interface are all in this folder -- it needs no PhosKinTime, no Python and no network.

## Open it

Serve this folder over HTTP and open the address that is printed:

    python -m http.server

Then go to http://localhost:8000/ -- any static web server will do.

**Opening `index.html` straight from disk does not work.** A `file://` page may not load ES modules, instantiate
WebAssembly or start the Web Workers the solver runs in; browsers refuse all three from that origin. This is a
browser rule, not a limitation of the export.

Any current Chrome, Edge, Firefox or Safari can run it (sbmlsim-web states Chrome/Edge 123, Firefox 120,
Safari 17.5 and later).

## What is in here

- `index.html` -- the page; `webapp-shell.js` -- its frame and parameter table; `sbmlsim-theme.css` -- its colours
- `bundle.json` -- the panels, and the recipe of each simulation
- `%(compiled)s/` -- the compiled model and the solver (`model.wasm`, `engine.wasm`, `mathlib.wasm`, `plot.wasm`)
- `%(compiled)s/model.xml` -- the SBML the panels read, with the reporting rules added
- `models/<variant>/` -- one SBML and one compiled model per structural variant the export carries (an
  interaction removed); the **Structure** picker above the panels switches between them, and a page without one
  carries only the model itself
- `sbml/` -- the model and the observed data as exported
- `web/` -- the sbmlsim-web custom elements, with their licence and notices

Nothing in the page is sent anywhere: every simulation runs in the browser that opened it.
"""


def write_standalone(bundle_dir, *, title: str | None = None) -> list[Path]:
    """Write the portable page into a built bundle, so the folder opens on any machine.

    The Explorer's own page needs the running app (a session token, the export endpoint). This writes a second
    entry point that needs none of it: ``index.html`` loads the bundle from beside itself with relative paths and
    mounts the same ``<sbmlsim-app>``. Copy the folder anywhere, serve it statically, and it is the app.

    ``file://`` cannot work -- modules, WebAssembly and Web Workers are all refused from that origin -- so the page
    says so itself when a fetch fails, and the README gives the one-line server.

    Args:
        bundle_dir (Path): A bundle directory, after ``compile_models`` and ``write_web_assets``.
        title (str | None): The page title; the bundle's own title by default.

    Returns:
        list: The files written.

    Raises:
        FileNotFoundError: The bundle carries no compiled model to point the page at.
    """
    import shutil

    bundle_dir = Path(bundle_dir)
    compiled = sorted(p.parent for p in bundle_dir.glob("models/*/model.wasm"))
    if not compiled:
        raise FileNotFoundError(f"{bundle_dir} carries no compiled model: run compile_models first")
    where = compiled[0].relative_to(bundle_dir).as_posix()
    if title is None:
        try:
            title = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8")).get("title") or "PhosKinTime"
        except (OSError, ValueError):
            title = "PhosKinTime"
    fields = {"compiled": where, "model": MODEL_ID}
    page = (_STANDALONE % fields).replace("__TITLE__", title)
    readme = (_STANDALONE_README % fields).replace("__TITLE__", title)

    out = []
    for name, text in (("index.html", page), ("README.md", readme)):
        path = bundle_dir / name
        path.write_text(text, encoding="utf-8")
        out.append(path)
    static = Path(__file__).resolve().parents[1] / "app" / "static"
    for name in _PAGE_FILES:  # one source of truth, shared with the app's own page
        src = static / name
        if src.is_file():
            shutil.copy2(src, bundle_dir / name)
            out.append(bundle_dir / name)
    return out


def write_web_assets(bundle_dir) -> dict:
    """Copy the sbmlsim-web files the page loads beside the bundle, from the installed sbmlsim.

    sbmlsim carries the built custom elements (``sbmlsim/resources/web/sbmlsim-web/sbmlsim-web.iife.js``) with their
    licence, notices and version. Serving that copy keeps the page in step with the pinned sbmlsim and needs no
    network: the app's CSP is ``default-src 'self'``, which refuses a CDN.

    Args:
        bundle_dir (Path): The bundle directory.

    Returns:
        dict: What ``VERSION.json`` names (package, version), empty when sbmlsim ships no copy.
    """
    import shutil

    import sbmlsim

    src = Path(sbmlsim.__file__).parent / "resources" / "web" / "sbmlsim-web"
    if not src.is_dir():
        return {}
    out = Path(bundle_dir) / "web"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_file():
            shutil.copyfile(f, out / f.name)
    version = out / "VERSION.json"
    return json.loads(version.read_text(encoding="utf-8")) if version.is_file() else {}


def report(bundle_dir) -> dict:
    """What a written bundle holds: its contract, pages, panels and the size of its files.

    Args:
        bundle_dir (Path): The directory ``export`` returned.

    Returns:
        dict: ``{"contract", "title", "pages", "panels", "maps", "variants", "bytes", "files"}``; ``variants``
            are the ids a reader can switch to, the default one first.
    """
    bundle_dir = Path(bundle_dir)
    path = _bundle_json(bundle_dir)
    doc = json.loads(path.read_text(encoding="utf-8")) if path is not None else {}
    sizes = {p.relative_to(bundle_dir).as_posix(): p.stat().st_size
             for p in sorted(bundle_dir.rglob("*")) if p.is_file()}
    # by name, as a caller asks for one ("model.wasm" in files); the bytes are of every file, because the
    # variants of a bundle carry one model.wasm each and a sum over the names counts them once
    files = {Path(name).name: size for name, size in sizes.items()}
    # the declaration is answered per variant: answers.<variant>.{app,panels,maps}
    default = doc.get("variant") or "default"
    answers = (doc.get("answers") or {}).get(default) or {}
    app = answers.get("app") or {}
    others = sorted(k for k in (doc.get("answers") or {}) if k != default)
    return {"contract": doc.get("contract"), "title": doc.get("title"),
            "pages": len(app.get("pages") or []), "panels": len(answers.get("panels") or {}),
            "maps": len(answers.get("maps") or {}), "variants": [default, *others],
            "bytes": sum(sizes.values()), "files": files}


def verify(bundle_dir, *, contract: str = BUNDLE_CONTRACT) -> dict:
    """Check a written bundle: the contract it names, and that the compiled model and the engine are there.

    Args:
        bundle_dir (Path): The directory ``export`` returned.
        contract (str): The contract the bundle must name.

    Returns:
        dict: The ``report``.

    Raises:
        ValueError: The bundle names another contract, or a file is missing.
    """
    out = report(bundle_dir)
    if out["contract"] != contract:
        raise ValueError(f"{bundle_dir}: the bundle names the contract {out['contract']!r}, not {contract!r}")
    folders = sorted(Path(bundle_dir).glob("models/*"))
    if not folders:
        raise ValueError(f"{bundle_dir}: the bundle carries no model")
    for folder in folders:
        for needed in ("model.xml", "model.wasm", "model.json", "engine.wasm", "plot.wasm"):
            if not (folder / needed).is_file():
                raise ValueError(f"{bundle_dir}: {folder.name} has no {needed}")
    return out


def _bundle_json(bundle_dir) -> Path | None:
    """The bundle's ``bundle.json``, wherever the writer put it."""
    for p in (Path(bundle_dir) / "bundle" / "bundle.json", Path(bundle_dir) / "bundle.json"):
        if p.is_file():
            return p
    return next(iter(sorted(Path(bundle_dir).rglob("bundle.json"))), None)


def build(run_dir, out_dir, **kwargs) -> dict:
    """Export a run's bundle and verify it; returns the report with ``path`` and ``seconds``."""
    t0 = time.perf_counter()
    path = export(run_dir, out_dir, **kwargs)
    out = verify(path)
    return {**out, "path": str(path), "seconds": round(time.perf_counter() - t0, 1)}
