"""A small synthetic example project (``phoskintime example <folder>``): inputs, KinOpt/TFOpt workbooks and a
config.toml that runs in a few minutes. The data are invented smooth curves (no measurements); use the project to try
the command line, the app and the library, never as a result.

Network: kinases K1 (also a protein with a site) and K2 (kinase only, measured protein); proteins with sites A (S_1,
S_2), B (Y_4), K1 (T_3); TFs A (a protein with sites) -> B, and orphan TFs T1 (mRNA and one own site, S_9), T2 (no
data) and T3 (protein data only). KinOpt: A S_2 has a vertex weight (K2 alpha 0). TFOpt: A's TF-level beta is
negative. The same inputs back the end-to-end tests (tests/synthetic_network.py).
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.config_loader import shipped_file
from phoskintime.networkmodel.data.time_columns import format_time

PROTEIN_TIMES = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
RNA_TIMES = [4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]


def _curve(t, amp, tau, base=1.0):
    """Smooth synthetic time course ``base * (1 + amp * (t / tau) * exp(1 - t / tau))`` (peak ``base * (1 + amp)``
    at ``t = tau``)."""
    t = np.asarray(t, float)
    return base * (1.0 + amp * (t / tau) * np.exp(1.0 - t / tau))


#: Stable (see `phoskintime.networkmodel.run.api`): `config_text` fills a config template, as a project kit does.
__all__ = ["config_text", "write_example_project", "write_inputs"]


def write_inputs(folder, *, flat_kinases: bool = False) -> dict[str, Path]:
    """Write the four input CSVs and the two workbooks.

    Args:
        folder (str | Path): Where to write (created).
        flat_kinases (bool): Constant kinase protein data and constant data of the orphan TFs (T1's mRNA and site,
            T3's protein), so every drive is constant (an oracle case: under pre-equilibration the model stays at
            rest and every predicted fold change is 1). Under the default ``tf_data_drive_measurement = "mrna"``
            only T1 is data-driven, by its mRNA; T1's site S_9 is then unused (validation rule
            ``driven_tf_data_unused``); T2 (no data) and T3 (no mRNA) lose their edges under the default
            ``data_drive_fallback = "drop"`` (round 4, V29; "state" is refused for them: no TF edge regulates
            them). With ``"protein"`` T3 is driven instead, with ``"phospho"`` T1 by S_9.

    Returns:
        dict[str, Path]: ``kinase_net``, ``tf_net``, ``ms``, ``rna``, ``kinopt``, ``tfopt``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    kin = pd.DataFrame({"GeneID": ["A", "A", "B", "K1"], "Psite": ["S_1", "S_2", "Y_4", "T_3"],
                        "Kinase": ["{K1}", "{K1, K2}", "{K1, K2}", "{K2}"]})
    tf = pd.DataFrame({"Source": ["T1", "T1", "T2", "T3", "A"], "Target": ["A", "B", "A", "K1", "B"]})
    ms_rows = []
    for gene, psite, amp, tau in [("A", "", 0.3, 30.0), ("B", "", -0.2, 60.0), ("K1", "", 0.5, 8.0),
                                  ("K2", "", 0.8, 4.0), ("T3", "", 0.4, 120.0), ("A", "S_1", 1.2, 4.0),
                                  ("A", "S_2", 0.7, 16.0), ("B", "Y_4", 0.9, 8.0), ("K1", "T_3", 1.5, 2.0),
                                  ("T1", "S_9", 0.6, 30.0)]:
        # flat: the kinase drives and the data-driven TFs' own data (T1's site, T3's protein) are constant
        flat = flat_kinases and ((gene in ("K1", "K2") and not psite) or gene in ("T1", "T3"))
        v = _curve(PROTEIN_TIMES, 0.0 if flat else amp, tau, base=2.0)
        ms_rows.append({"GeneID": gene, "Psite": psite, **{format_time(t): x for t, x in zip(PROTEIN_TIMES, v)}})
    rna_rows = []
    for gene, amp, tau in [("A", 0.6, 60.0), ("B", 0.4, 120.0), ("K1", -0.3, 30.0), ("T1", 1.0, 30.0)]:
        v = _curve(RNA_TIMES, 0.0 if (flat_kinases and gene == "T1") else amp, tau, base=3.0)
        rna_rows.append({"GeneID": gene, **{format_time(t): x for t, x in zip(RNA_TIMES, v)}})
    paths = {"kinase_net": folder / "kinase_net.csv", "tf_net": folder / "tf_net.csv", "ms": folder / "ms.csv",
             "rna": folder / "rna.csv", "kinopt": folder / "kinopt_results.xlsx",
             "tfopt": folder / "tfopt_results.xlsx"}
    kin.to_csv(paths["kinase_net"], index=False)
    tf.to_csv(paths["tf_net"], index=False)
    pd.DataFrame(ms_rows).to_csv(paths["ms"], index=False)
    pd.DataFrame(rna_rows).to_csv(paths["rna"], index=False)
    kinopt = {
        "Alpha Values": pd.DataFrame({"Gene": ["A", "A", "A", "B", "B", "K1"],
                                      "Psite": ["S_1", "S_2", "S_2", "Y_4", "Y_4", "T_3"],
                                      "Kinase": ["K1", "K1", "K2", "K1", "K2", "K2"],
                                      "Alpha": [1.0, 1.0, 0.0, 0.7, 0.3, 1.0]}),
        # As in real KinOpt output: per kinase a protein row (empty Psite) and one row per own site; sum 1, signed.
        "Beta Values": pd.DataFrame({"Kinase": ["K1", "K1", "K2"], "Psite": [None, "T_3", None],
                                     "Beta": [-0.4, 1.4, 1.0]}),
        "Estimated": pd.DataFrame({"Gene": ["A"], "Psite": ["S_1"]}),
    }
    tfopt = {
        "Alpha Values": pd.DataFrame({"mRNA": ["A", "B", "A", "K1", "B"], "TF": ["T1", "T1", "T2", "T3", "A"],
                                      "Value": [0.6, 0.5, 0.4, 1.0, 0.5]}),
        # As in real TFOpt output: a TF-level row plus one row per TF site; sum 1 per TF, signed (A: -0.7 + 1.7).
        "Beta Values": pd.DataFrame({"TF": ["T1", "T1", "T2", "T3", "A", "A"],
                                     "PSite": [None, "S_9", None, None, None, "S_1"],
                                     "Value": [0.6, 0.4, 1.0, 1.0, -0.7, 1.7]}),
        "Estimated": pd.DataFrame({"mRNA": ["A"]}),
    }
    for key, sheets in (("kinopt", kinopt), ("tfopt", tfopt)):
        with pd.ExcelWriter(paths[key]) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=False)
    return paths


def config_text(template: str, settings: dict) -> str:
    """Return ``template`` (a config.toml) with ``key = value`` lines replaced.

    For each key, the first line starting with ``key =`` is replaced. Booleans are written as ``true``/``false``,
    numbers with ``repr``, anything else as a quoted string with backslashes turned into forward slashes.

    Args:
        template (str): The config.toml text.
        settings (dict): Key -> new value; each key must have a line in ``template``.

    Returns:
        str: The edited config text.

    Raises:
        KeyError: ``template`` has no line for a key.
    """
    text = template
    for key, value in settings.items():
        if isinstance(value, bool):
            v = "true" if value else "false"
        elif isinstance(value, (int, float)):
            v = repr(value)
        else:
            v = '"' + str(value).replace("\\", "/") + '"'
        text, n = re.subn(rf"(?m)^{re.escape(key)}\s*=.*$", f"{key} = {v}", text, count=1)
        if n != 1:
            raise KeyError(f"config template has no line for {key!r}")
    return text


def with_example_grids(template: str) -> str:
    """Return ``template`` (a config.toml) with the example's time grids in ``[networkmodel.timepoints]``.

    The shipped config leaves the grids empty (they belong to the data); the example's are ``PROTEIN_TIMES`` (protein
    and phospho_protein) and ``RNA_TIMES`` (rna), in minutes.

    Args:
        template (str): The config.toml text; must have a ``[networkmodel.timepoints]`` table with the lines
            ``protein =``, ``phospho_protein =`` and ``rna =``.

    Returns:
        str: The edited config text.

    Raises:
        KeyError: ``template`` has no such table or line.
    """
    head = re.search(r"(?m)^\[networkmodel\.timepoints\][ \t]*$", template)
    if head is None:
        raise KeyError("config template has no [networkmodel.timepoints] table")
    nxt = re.search(r"(?m)^\[", template[head.end():])
    end = head.end() + (nxt.start() if nxt else len(template) - head.end())
    body = template[head.end():end]
    for key, times in (("protein", PROTEIN_TIMES), ("phospho_protein", PROTEIN_TIMES), ("rna", RNA_TIMES)):
        body, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {[float(t) for t in times]}", body, count=1)
        if n != 1:
            raise KeyError(f"[networkmodel.timepoints] of the config template has no line for {key!r}")
    return template[:head.end()] + body + template[end:]


def example_config_text() -> str:
    """The shipped config.toml with the example's time grids (``with_example_grids``): the template of the example
    project, and of every test that runs the synthetic inputs of ``write_inputs``."""
    return with_example_grids(shipped_file("config.toml").read_text(encoding="utf-8"))


def write_example_project(folder, *, n_starts: int = 4, cores: int | None = None) -> Path:
    """Write an example project.

    The project holds ``data/`` (inputs and workbooks), ``priors_lognormal.toml``, ``config.toml`` (the repository's
    config.toml with the example's time grids, input paths ``data/...`` and output ``results``, relative to the project folder where the
    config file lies (N37), a few starts, no profiles) and ``README.md``. The MS and RNA files name their time
    columns by the time in minutes.

    Args:
        folder (str | Path): The project folder (created; must be empty or new).
        n_starts (int): Multistart starts of the example run.
        cores (int | None): Cores for the run (default: up to 4).

    Returns:
        Path: the project's config.toml.

    Raises:
        FileExistsError: ``folder`` exists and is not empty.
    """
    folder = Path(folder).resolve()
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty")
    paths = write_inputs(folder / "data")
    shutil.copyfile(shipped_file("priors_lognormal.toml"), folder / "priors_lognormal.toml")
    rel = {k: p.relative_to(folder).as_posix() for k, p in paths.items()}  # relative to config.toml's folder (N37)
    settings = {"kinase_net": rel["kinase_net"], "tf_net": rel["tf_net"], "ms": rel["ms"], "rna": rel["rna"],
                "kinopt": rel["kinopt"], "tfopt": rel["tfopt"], "output_dir": "results",
                "n_starts": int(n_starts), "cores": int(cores or min(4, os.cpu_count() or 1)),
                "profile_likelihood": False, "prior_file": "priors_lognormal.toml"}
    conf = folder / "config.toml"
    conf.write_text(config_text(example_config_text(), settings), encoding="utf-8")
    (folder / "README.md").write_text(
        "# PhosKinTime example project (synthetic data)\n\n"
        "The inputs in `data/` are invented curves for trying PhosKinTime, not measurements.\n\n"
        "```bash\n"
        f"pixi run phoskintime validate --conf {conf}\n"
        f"pixi run phoskintime run --conf {conf}\n"
        f"pixi run phoskintime bundle inspect {folder / 'results' / 'results.pkt.zip'}\n"
        "```\n", encoding="utf-8")
    return conf
