"""The examples of the Library page run, and the library functions for a project kit do what they wrap.

- ``docs/Documentation/library.md``: every Python block after an ``<!-- api-example -->`` marker runs, in order and in
  one namespace, in an empty folder (no ``data/``); ``old.toml`` is a format-1 file made here as v0.7.1 wrote them.
- ``api.export_petab`` of a problem with two experimental conditions writes one PEtab condition each (the synthetic
  two-condition network of ``tests/test_multicondition.py``).
- The wrappers return what the functions they wrap return (mechanism check, parameter table per parameter, the θ
  mapping) and refuse what the command line refuses.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.run import api

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "docs" / "Documentation" / "library.md"
MARKER = "<!-- api-example -->"
RUN_MARKER = "<!-- api-example: run -->"


def example_blocks(text: str) -> list[str]:
    """The Python blocks that follow an example marker, in page order."""
    return re.findall(re.escape(MARKER) + r"\s*```python\n(.*?)```", text, flags=re.S)


def _format_1(family: str = "sequential") -> str:
    """A shipped format-2 file as v0.7.1 wrote it: format 1, no [forms], no [[parameters]] (test_mechanism.py)."""
    text = api.presets()[family].read_text(encoding="utf-8")
    head = text.split("\n# ---- parameter bounds", 1)[0]
    head = head.replace('format = "phoskintime-mechanism/2"', 'format = "phoskintime-mechanism/1"')
    return head[:head.index("\n[forms]\n")] + head[head.index("\n[ptm]\n"):] + "\n"


def test_the_page_has_its_examples():
    blocks = example_blocks(LIBRARY.read_text(encoding="utf-8"))
    assert len(blocks) == 7
    used = " ".join(blocks)
    # not called: classes and the table; and the four the page names without running them (Node.js, a run with a
    # posterior, a run with a likelihood, network access), compared with their commands in
    # tests/test_cli_equivalence.py and tests/test_sim.py
    pinned = set(api.__all__) - {"MechanismCheck", "ValidationReport", "CliEquivalent", "CLI_EQUIVALENTS",
                                 "compile_web", "load_draws", "compare_runs", "export_standards"}
    used += run_block(LIBRARY.read_text(encoding="utf-8"))
    assert {n for n in pinned if f"api.{n}(" not in used} == set()


def run_block(text: str) -> str:
    """The page's run example (a fit: run on its own, as a script)."""
    (block,) = re.findall(re.escape(RUN_MARKER) + r"\s*```python\n(.*?)```", text, flags=re.S)
    return block


def test_the_run_example_runs(tmp_path, monkeypatch):
    """The fit of the synthetic example project, its tables, rebuilt problem, exports and bundle (~2 min)."""
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    exec(compile(run_block(LIBRARY.read_text(encoding="utf-8")), "library.md run example", "exec"),  # noqa: S102
         namespace)
    assert namespace["fitted"].theta_hat is not None and "parameters" in namespace["tables"]
    assert namespace["xml"].is_file() and (tmp_path / "run-petab" / "problem.yaml").is_file()


def test_the_library_examples_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "old.toml").write_text(_format_1(), encoding="utf-8")
    namespace = {"__name__": "library_example"}
    for k, block in enumerate(example_blocks(LIBRARY.read_text(encoding="utf-8"))):
        try:
            exec(compile(block, f"library.md example {k + 1}", "exec"), namespace)  # noqa: S102
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"library.md example {k + 1} fails: {type(e).__name__}: {e}")
    assert (tmp_path / "model" / "model.xml").is_file() and (tmp_path / "sbml" / "model.xml").is_file()
    assert (tmp_path / "petab" / "problem.yaml").is_file()
    assert api.load_mechanism(tmp_path / "new.toml").forms.sets == "prefixes"
    assert namespace["summary"]["value_provenance"] == {"estimate": len(namespace["params"])}
    drawn = api.parameter_provenance(tmp_path / "drawn")
    assert set(drawn.loc[drawn["parameter"].str.startswith("A_i["), "provenance"]) == {"prior_draw"}


def test_check_and_parameter_table(tmp_path):
    good = api.check_mechanism(api.presets()["distributive"])
    assert good.ok and good.errors == [] and good.mechanism.family == "distributive"
    bad = tmp_path / "bad.toml"
    bad.write_text(api.presets()["distributive"].read_text().replace("[ptm]", "[ptmx]", 1))
    res = api.check_mechanism(bad)
    assert not res.ok and res.mechanism is None and res.errors and res.errors[0].where.startswith(str(bad))
    from phoskintime.networkmodel.model.mechanism import MechanismError

    with pytest.raises(MechanismError):
        api.load_mechanism(bad)
    kin = pd.DataFrame({"protein": ["A", "A"], "psite": ["S_1", "S_2"], "kinase": ["K1", "K2"]})  # no alpha
    t = api.parameter_table(api.presets()["distributive"], kin)
    # no TF edges: tf_scale has no structural effect and is not a parameter (V73 (2), owner decision 2026-12-22)
    assert t["parameter"].tolist() == ["A_i[A]", "B_i[A]", "C_i[A]", "D_i[A]", "E_i[A]", "c_k[K1]", "c_k[K2]",
                                       "Dp_i[A_S_1]", "Dp_i[A_S_2]"]
    assert t["sbml_id"].notna().all() and set(t["unit"]) >= {"per_min"}
    with pytest.raises(ValueError, match="kinase"):
        api.parameter_table(api.presets()["distributive"], kin.drop(columns="kinase"))


def test_build_model_options_are_checked():
    with pytest.raises(ValueError, match="seed"):
        api.build_model("m.toml", "kin.csv", parameters={}, provenance={}, draw_from_prior=True)
    with pytest.raises(ValueError, match="draw_from_prior"):
        api.build_model("m.toml", "kin.csv", parameters={}, provenance={}, seed=3)


def test_remap_theta_of_a_stack():
    old = api.theta_v07_names(["A", "B"], [["S_1"], []], ["K1"], lambdas=["lambda_kin"])
    stack = np.arange(2 * len(old), dtype=float).reshape(2, -1)
    new = list(reversed(old))
    m = api.remap_theta(stack, old, new)
    assert np.array_equal(m.theta, stack[:, ::-1]) and m.dropped == () and m.missing == ()
    from phoskintime.networkmodel.model.theta_v07 import ThetaMapError

    with pytest.raises(ThetaMapError, match="lacks"):
        api.remap_theta(stack[0], old, new + ["extra"])
    assert api.remap_theta(stack[0], old, new + ["extra"], fill=0.5).theta[-1] == 0.5


def test_export_petab_of_two_conditions(tmp_path):
    from tests.test_multicondition import _write_two_condition_inputs

    conf = api.write_example(tmp_path / "project", n_starts=2, cores=1)
    paths = _write_two_condition_inputs(tmp_path / "data")
    shutil.copyfile(ROOT / "tests" / "fixtures" / "conditions_example" / "conditions.csv", paths["conditions"])
    args = [a for key, path in paths.items() for a in (f"--{key.replace('_', '-')}", str(path))]
    prob = api.problem(conf, args, work_dir=tmp_path / "work")
    assert len(prob.conditions) == 2
    ref = api.export_petab(prob, tmp_path / "petab")
    cond = pd.read_csv(tmp_path / "petab" / "conditions.tsv", sep="\t")
    assert len(cond) == 2 and set(ref["per_condition"]) == set(cond["conditionId"])
    with pytest.raises(FileExistsError):
        api.export_petab(prob, tmp_path / "petab")
    with pytest.raises(ValueError, match="run folder"):
        api.export_petab(tmp_path / "run", tmp_path / "other", log_parameters=True)


@pytest.mark.parametrize("module", ["phoskintime.networkmodel.run.api", "phoskintime.networkmodel.fit.noise",
                                    "phoskintime.networkmodel.fit.dirichlet",
                                    "phoskintime.networkmodel.model.parameterisation",
                                    "phoskintime.networkmodel.model.form_table",
                                    "phoskintime.networkmodel.model.theta_v07"])
def test_the_docstring_examples(module):
    """The ``Example:`` blocks of the library interface and of the scientific modules it documents run."""
    import doctest
    import importlib

    res = doctest.testmod(importlib.import_module(module), optionflags=doctest.ELLIPSIS)
    assert res.attempted > 0 and res.failed == 0
