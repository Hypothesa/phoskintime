"""The shipped family files and their skeleton form compile to the same model (owner decision, round 2).

Each family is compiled twice: from its file with the skeleton written out and from its form with
``skeleton = "mrna_protein"`` (``tests.mechanism_files._written_out`` and ``_skeleton_form``: one of them is the shipped
file, the other made from it, text for text; ``test_the_two_forms_are_each_others_text`` checks that the two
rewrites are inverse). Both are built without data (``model.unfitted``)
on two networks: the synthetic example's (``run.example``) and the invented network of ``tools/bench_network.py``
at 12 proteins. Compared with ``==``:

- the compiled SBML math: compartments, species, parameters, initial assignments, rules, function definitions,
  events and reactions with their stoichiometry, modifiers, kinetic laws and local parameters
  (``tests/golden/capture._sbml_math``: libsbml's L3 formula strings);
- the state order (the System's SBML state map);
- the parameter table (θ's groups, their ids, scopes and SBML names);
- the right-hand side and its Jacobian (central differences of the SBML model's rates) at two states: the initial
  state, and a fixed positive state.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.mechanism_files import _skeleton_form, _skeleton_form_of, _written_out, _written_out_of

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")


def _bench_edges(tmp_path):
    """The kinase and TF edges of tools/bench_network.py's invented network (12 proteins, seed 0), every weight 1."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_network", ROOT / "tools" / "bench_network.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    paths = bench.write_network(tmp_path / "bench", 12, seed=0)
    kin = pd.read_csv(paths["kinase_net"])
    rows = [{"protein": r.GeneID, "psite": r.Psite, "kinase": k.strip(), "alpha": 1.0}
            for r in kin.itertuples() for k in str(r.Kinase).strip("{}").split(",")]
    tf = pd.read_csv(paths["tf_net"])
    return pd.DataFrame(rows), pd.DataFrame({"tf": tf["Source"], "target": tf["Target"], "alpha": 1.0})


def _network(name, tmp_path):
    from tests.test_unfitted import _example_edges

    return _example_edges() if name == "example" else _bench_edges(tmp_path)


def _build(tmp_path, text, kin, tf):
    from phoskintime.networkmodel.model import unfitted as U
    from tests.test_unfitted import EXPR, VALUES

    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "m.toml"
    path.write_text(text + EXPR, encoding="utf-8")
    return U.build(path, kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})


def _compiled(model, tmp_path) -> dict:
    from phoskintime.networkmodel.sim.simulate_sbml import model_of
    from tests.golden.capture import _sbml_math

    xml = model.write(tmp_path / "out")
    sm = model_of(model.sys)
    y0 = np.asarray(model.sys.y0(), dtype=float)
    y1 = 0.5 + 0.1 * (np.arange(y0.size) % 7)  # a fixed positive state
    point = {}
    for label, y in (("y0", y0), ("y1", y1)):
        dy = sm.rates(model.sys, 3.0, y)
        # the Jacobian by central differences of the same rates (roadrunner's getFullJacobian did not return on the
        # combinatorial bench network within minutes), column by column in state order
        h = 1e-6 * np.maximum(1.0, np.abs(y))
        jac = np.empty((y.size, y.size))
        for j in range(y.size):
            e = np.zeros(y.size)
            e[j] = h[j]
            jac[:, j] = (sm.rates(model.sys, 3.0, y + e) - sm.rates(model.sys, 3.0, y - e)) / (2.0 * h[j])
        point[label] = (dy, jac)
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    groups = [dataclasses.astuple(g) if dataclasses.is_dataclass(g) else vars(g)
              for g in ParameterTable.of(model.mechanism).groups]
    return {"math": _sbml_math(Path(xml).read_text(encoding="utf-8")), "state_map": list(sm.state_map),
            "groups": groups, "point": point}


@pytest.mark.parametrize("network", ["example", "bench"])
@pytest.mark.parametrize("family", FAMILIES)
def test_the_skeleton_form_compiles_to_the_same_model(family, network, tmp_path):
    old, new = _written_out(family), _skeleton_form(family)
    assert "mrna_protein" in new and len(new) < len(old)
    kin, tf = _network(network, tmp_path)
    a = _compiled(_build(tmp_path / "old", old, kin, tf), tmp_path / "old")
    b = _compiled(_build(tmp_path / "new", new, kin, tf), tmp_path / "new")
    assert a["state_map"] == b["state_map"]
    assert a["groups"] == b["groups"]
    for key in a["math"]:
        assert a["math"][key] == b["math"][key], key
    for label in ("y0", "y1"):
        assert np.array_equal(a["point"][label][0], b["point"][label][0]), label
        assert np.array_equal(a["point"][label][1], b["point"][label][1]), label
        assert np.all(np.isfinite(a["point"][label][1]))


@pytest.mark.parametrize("family", FAMILIES)
def test_the_two_forms_are_each_others_text(family):
    old, new = _written_out(family), _skeleton_form(family)
    assert _written_out_of(new) == old and _skeleton_form_of(old) == new
