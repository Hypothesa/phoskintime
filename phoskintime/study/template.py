"""``phoskintime study init``: a new study folder from PhosKinTime's templates.

The folder gets ``config.toml`` (PhosKinTime's config without the keys the study decides, and a ``[study]`` table),
``mechanism.toml`` (the distributive mechanism with each layer's sheet named), a ``data.xlsx`` with the three layer
sheets, a ``meta`` sheet and a ``conditions`` sheet holding only headers, and ``README.md``. With ``network=False``
the mechanism writes the dynamics of a model without a network: constant synthesis (transcription ``rate = "{A}"``,
no regulators) and every site's inflow the fitted basal rate ``k_basal`` (``where = "no_kinase"``; without a
network no site has a kinase edge). The engine adds neither by itself.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import tomlkit

from phoskintime.config_loader import shipped_file
from phoskintime.networkmodel.model.mechanism import MODELS_DIR
from phoskintime.study.materialize import SET_KEYS

NO_NETWORK_TRANSCRIPTION = '''
# ---- a study without a network (phoskintime study init --no-network): constant synthesis. This reaction replaces
# the skeleton's transcription (rate {synth}, modulated by the TF regulators): there are no regulators, so the mRNA
# is made at the constant rate A_i. Each site's inflow is the basal rate k_basal below (where = "no_kinase": with no
# network no site has a kinase edge). PhosKinTime adds neither by itself.
[[reactions]]
kind = "transcription"
per = "protein"
products = ["R"]
rate = "{A}"
sbo = "SBO:0000183"
go = "GO:0006351"
'''


def _config(name: str, network: bool) -> str:
    doc = tomlkit.parse(shipped_file("config.toml").read_text(encoding="utf-8"))
    nm = doc["networkmodel"]
    for k in (*SET_KEYS, "timepoints"):
        if k in nm:
            del nm[k]
    if not network:
        nm["sites_without_kinase"] = "basal"
    if "exports" not in nm:  # P-10: shown in a new study (its default, unchanged)
        nm.add(tomlkit.comment("what a finished run exports after its bundle: all (the COMBINE archive and the web app; "
                               "the archive's own sensitivity is the slow part) | standards | webapp | none"))
        nm["exports"] = "all"
    study = tomlkit.table()
    study.add(tomlkit.comment("the study folder (phoskintime.study): paths relative to this folder"))
    study["name"] = name
    study["mechanism"] = "mechanism.toml"
    study["data"] = "data.xlsx"
    study["network"] = "network" if network else "none"
    out = tomlkit.document()
    out.add(tomlkit.comment("PhosKinTime study config. The data, mechanism and network keys of [networkmodel] are "
                            "set by the study folder; everything else is PhosKinTime's config.toml."))
    out["study"] = study
    for k, v in doc.items():
        out[k] = v
    return tomlkit.dumps(out)


def _mechanism(network: bool) -> str:
    text = (MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    for layer in ("mrna", "protein", "phospho"):
        a = f'[[observables]]\nlayer = "{layer}"\n'
        if a not in text:
            raise RuntimeError(f"distributive.toml: no [[observables]] for {layer}")
        extra = f'sheet = "{layer}"          # the data.xlsx sheet of this layer (or bundle = "ptmcurve/<name>")\n'
        if layer == "phospho":
            extra += 'where = { ptm = "phospho" }  # the rows of the sheet that feed it\n'
        text = text.replace(a, a + extra, 1)
    return text if network else text.rstrip("\n") + "\n" + NO_NETWORK_TRANSCRIPTION


def init(path, *, network: bool = True, name: str | None = None) -> Path:
    """Write a new study folder.

    Args:
        path (str | Path): The folder (created; must be empty or new).
        network (bool): Expect a ptmweave network in ``network/``; False: a study without a network.
        name (str | None): The study's name (default: the folder's name).

    Returns:
        Path: The study's config.toml.

    Raises:
        FileExistsError: The folder is not empty.
    """
    root = Path(path).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")
    root.mkdir(parents=True, exist_ok=True)
    name = name or root.name
    (root / "config.toml").write_text(_config(name, network), encoding="utf-8")
    (root / "mechanism.toml").write_text(_mechanism(network), encoding="utf-8")
    shutil.copyfile(shipped_file("priors_lognormal.toml"), root / "priors_lognormal.toml")
    with pd.ExcelWriter(root / "data.xlsx") as xw:
        pd.DataFrame(columns=["protein", "gene", "condition", "replicate", "0"]).to_excel(xw, sheet_name="mrna", index=False)
        pd.DataFrame(columns=["protein", "gene", "condition", "replicate", "0"]).to_excel(xw, sheet_name="protein", index=False)
        pd.DataFrame(columns=["protein", "gene", "residue", "position", "ptm", "ptm_id", "condition", "replicate",
                              "0"]).to_excel(xw, sheet_name="phospho", index=False)
        pd.DataFrame({"sheet": ["mrna", "protein", "phospho"], "time_unit": ["min"] * 3,
                      "value_type": ["linear_fc"] * 3, "baseline": [""] * 3}).to_excel(xw, sheet_name="meta", index=False)
        pd.DataFrame(columns=["condition", "stimulus", "perturbation", "dose", "description"]).to_excel(
            xw, sheet_name="conditions", index=False)
    if network:
        (root / "network").mkdir()
    (root / "README.md").write_text(
        f"# Study {name}\n\n"
        "- `data.xlsx`: one sheet per layer (`mrna`, `protein`, `phospho`); the entity in `protein` (an accession, "
        "the canonical id), `gene` for display only; phospho rows also `residue`, `position`, `ptm` (or `ptm_id`, "
        "`P04637-S-15-phospho`); optional `condition` and `replicate`; then one column per time. The `meta` sheet "
        "declares each sheet's `time_unit` and `value_type` (`linear_fc`, `log2_fc`, `intensity`, "
        "`log2_intensity`; intensities need a `baseline`). Remove the `conditions` sheet, or fill it.\n"
        f"- `network/`: {'a ptmweave network (ptmweave build ... --out network)' if network else 'none: this study has no network (the mechanism writes constant synthesis and basal site inflow)'}.\n"
        "- `mechanism.toml`: the reactions; `[[observables]]` name the sheet (or ptmcurve bundle) of each layer.\n\n"
        "From the folder that holds this one (the README names no absolute path, so a bundle of a run does not "
        "carry one either):\n\n"
        "```bash\n"
        f"phoskintime study check {root.name}\n"
        f"phoskintime study run {root.name}\n"
        "```\n", encoding="utf-8")
    return root / "config.toml"
