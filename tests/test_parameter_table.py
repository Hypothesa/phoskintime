"""The parameter table declared in the mechanism files (mechanism v2, step 4).

The table replaced the group lists, the group -> SBML id maps and the entity rules that were written out in the
modules; these tests pin that it gives the same names, ids and entities as those copies did, and that the loader
refuses a malformed ``[[parameters]]`` entry.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.parameter_table import AUX, ParameterTable, table_of
from tests.mechanism_files import written_out

IDX = SimpleNamespace(proteins=["P1", "P2", "P3"], kinases=["K1", "K2"], sites=[["S_10", "T_20"], [], ["Y_5"]])
FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")


def _old_name_map(idx):
    """v0.7.1's ``exchange.petab.name_map``, as it was written out."""
    from phoskintime.networkmodel.exchange.sbml import sid

    out = {"tf_scale": "tf_scale", "lambda_kin": "lambda_kin", "lambda_tf": "lambda_tf"}
    for k in idx.kinases:
        out[f"c_k[{k}]"] = sid("ck", k)
    for i, g in enumerate(idx.proteins):
        for grp, short in (("A_i", "A"), ("B_i", "B"), ("C_i", "C"), ("D_i", "D"), ("E_i", "E")):
            out[f"{grp}[{g}]"] = sid(short, g)
        for s in idx.sites[i]:
            out[f"Dp_i[{g}_{s}]"] = sid("Dp", g, s)
    return out


def _old_parameter_names(slices, idx):
    """v0.7.1's ``fit.problem.parameter_names``."""
    n = max(int(sl.stop) for sl in slices.values())
    names = np.empty(n, dtype=object)
    for name, sl in slices.items():
        if name == "c_k":
            labels = [f"c_k[{k}]" for k in idx.kinases]
        elif name == "Dp_i":
            labels = [f"Dp_i[{p}_{s}]" for p, sites in zip(idx.proteins, idx.sites) for s in sites]
        elif name in ("tf_scale", "lambda_kin", "lambda_tf"):
            labels = [name]
        else:
            labels = [f"{name}[{p}]" for p in idx.proteins]
        names[sl] = labels
    return names.tolist()


def _slices(idx, aux=()):
    sizes = {"A_i": 3, "B_i": 3, "C_i": 3, "D_i": 3, "E_i": 3, "c_k": len(idx.kinases), "tf_scale": 1,
             "Dp_i": sum(len(s) for s in idx.sites)}
    for a in aux:
        sizes[a] = 1
    out, at = {}, 0
    for g, n in sizes.items():
        out[g] = slice(at, at + n)
        at += n
    return out


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_file_declares_the_same_table(family):
    t = ParameterTable.of(M.load(M.MODELS_DIR / f"{family}.toml"))
    assert t == ParameterTable.default()
    assert t.ids == [*M.PARAMETER_GROUPS, "k_basal"]  # N32: the basal rate, a file's own group after the eight


def test_the_table_gives_v0_7_1_s_names_and_ids():
    from phoskintime.networkmodel.exchange.petab import name_map
    from phoskintime.networkmodel.fit.problem import parameter_names

    assert name_map(IDX) == _old_name_map(IDX)
    for aux in ((), AUX, ("lambda_tf",)):
        sl = _slices(IDX, aux)
        assert parameter_names(sl, IDX) == _old_parameter_names(sl, IDX)


def test_the_table_gives_the_sbml_prefixes_of_the_modules():
    t = ParameterTable.default()
    assert t.sbml_prefixes() == {"A_i": "A", "B_i": "B", "C_i": "C", "D_i": "D", "E_i": "E", "c_k": "ck",
                                 "tf_scale": "tf_scale", "Dp_i": "Dp", "k_basal": "kb"}
    from phoskintime.networkmodel.exchange.standards import KINETIC_GLOBALS, KINETIC_PREFIXES

    assert set(KINETIC_PREFIXES) == {"ck_", "A_", "B_", "C_", "D_", "E_", "Dp_", "kb_"} and KINETIC_GLOBALS == ("tf_scale",)
    from phoskintime.networkmodel.data.conditions import SET_GROUPS

    assert SET_GROUPS == ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k")
    assert t.one("kinase_gain").id == "c_k" and t.one("synthesis").id == "A_i"


@pytest.mark.parametrize("name,expected", [
    ("A_i[P1]", dict(group="A_i", kind="protein", protein="P1", psite=None, kinase=None)),
    ("c_k[K2]", dict(group="c_k", kind="kinase", protein=None, psite=None, kinase="K2")),
    ("Dp_i[P1_S_10]", dict(group="Dp_i", kind="site", protein="P1", psite="S_10", kinase=None)),
    ("tf_scale", dict(group="tf_scale", kind="global", protein=None, psite=None, kinase=None)),
    ("sigma_rna", dict(group=None, kind=None, protein=None, psite=None, kinase=None)),
])
def test_entity_of_a_name(name, expected):
    assert ParameterTable.default().entity(name) == expected


def test_bundle_split_matches_v0_7_1():
    from phoskintime.common.bundle.build import split_parameter_name as split

    assert split("A_i[ABL2]") == {"protein": "ABL2", "psite": None, "kinase": None}
    assert split("Dp_i[ABL2_S_620]") == {"protein": "ABL2", "psite": "S_620", "kinase": None}
    assert split("c_k[MAPK3]") == {"protein": None, "psite": None, "kinase": "MAPK3"}
    assert split("sigma[rna]") == {"protein": None, "psite": None, "kinase": None}
    assert split("tf_scale") == {"protein": None, "psite": None, "kinase": None}
    assert split("other[X]") == {"protein": "X", "psite": None, "kinase": None}


def test_nonnegative_tags_match_v0_7_1():
    from phoskintime.networkmodel.uncertainty.sensitivity import _is_nonnegative_parameter as nonneg

    for name in ("A_i_P1", "B_i_P1", "C_i_P1", "D_i_P1", "E_i_P1", "Dp_i_P1_S_10", "tf_scale"):
        assert nonneg(name), name
    for name in ("c_k_K1", "lambda_kin", "sigma_rna", "tf_scale_x"):
        assert not nonneg(name), name


def test_sample_columns_map_to_sbml_ids():
    from phoskintime.networkmodel.sim.run import column_sbml_id

    assert column_sbml_id("c_k[K1]") == "ck_K1"
    assert column_sbml_id("Dp_i[P1_S_10]") == "Dp_P1_S_10"
    assert column_sbml_id("tf_scale") == "tf_scale"
    assert column_sbml_id("sigma[rna]") is None and column_sbml_id("lambda_kin") is None


def test_with_aux_and_table_of():
    t = ParameterTable.default().with_aux({"lambda_tf": slice(0, 1)})
    assert t.ids[-1] == "lambda_tf" and t.group("lambda_tf").unit == "dimensionless"
    assert table_of(None) == ParameterTable.default()
    mech = M.load(M.MODELS_DIR / "saturation.toml")
    assert table_of(SimpleNamespace(mechanism=mech)) == ParameterTable.of(mech)
    with pytest.raises(KeyError, match="exactly one"):
        ParameterTable.default().one("rate")


def _file_with(tmp_path, edit):
    text = written_out("distributive")  # the skeleton written out: A_i and B_i are the file's first entries
    f = tmp_path / "m.toml"
    f.write_text(edit(text))
    return f


@pytest.mark.parametrize("edit,match", [
    (lambda s: s.replace('per = "kinase"', 'per = "cell"', 1), "per must be one of"),
    (lambda s: s.replace('sbml = "ck"', 'sbml = "c k"', 1), "sbml must be an SBML id"),
    (lambda s: s.replace('unit = "dimensionless"', 'unit = "per_hour"', 1), "unit must be one of"),
    (lambda s: s.replace('tags = ["gain", "kinase_gain"]', 'tags = "gain"', 1), "tags must be a list"),
])
def test_loader_refuses_a_malformed_entry(tmp_path, edit, match):
    with pytest.raises(M.MechanismError, match=match):
        M.load(_file_with(tmp_path, edit))


def test_loader_takes_another_order(tmp_path):
    def swap(text):
        head, rest = text.split("\n[[parameters]]\n", 1)
        blocks = ("[[parameters]]\n" + rest).split("\n[[parameters]]\n")
        blocks[0], blocks[1] = blocks[1], blocks[0].replace("[[parameters]]\n", "", 1)
        blocks[0] = "[[parameters]]\n" + blocks[0].replace("[[parameters]]\n", "", 1)
        return head + "\n" + "\n[[parameters]]\n".join(blocks)

    # named parameters (phase 1): the file's order is θ's order, whatever it is
    m = M.load(_file_with(tmp_path, swap))
    assert [g.id for g in m.groups][:2] == ["B_i", "A_i"]


def test_model_spec_has_the_parameter_table(tmp_path, monkeypatch):
    from tests.test_problem import build_synthetic

    run, prob, _args = build_synthetic(tmp_path, monkeypatch)
    df = pd.read_csv(run / "model_spec" / "parameter_table.tsv", sep="\t")
    assert list(df["parameter"]) == list(prob.parameter_names[:prob.n_model])
    assert set(df["group"]) <= set(ParameterTable.default().ids) | set(AUX)
    assert (df["lower"] <= df["start"]).all() and (df["start"] <= df["upper"]).all()
    ck = df[df["group"] == "c_k"]
    assert ck["sbml_id"].str.startswith("ck_").all() and ck["kinase"].notna().all()
    assert set(df["estimate"]) <= {0, 1}
