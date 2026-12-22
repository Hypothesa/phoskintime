"""phoskintime.processing.cleanup and phoskintime.processing.map on synthetic raw files in a temporary tree.

Both modules derive every path from ``__file__`` (and cleanup changes the working directory on import), so their
source is executed with ``__file__`` pointing into the temporary tree; the code objects keep the real file name. No
raw or processed data of the repository is read or written, and MyGene.info is replaced by a stub (no network).

The real modules are imported once first (their import-time effects: a change of directory, restored here, and the
existing ``mapping/`` folder): coverage decides per source file, at its first execution, whether to trace it.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_cwd = os.getcwd()
try:
    import phoskintime.processing.cleanup  # noqa: F401  (changes the working directory)
    import phoskintime.processing.map  # noqa: F401
finally:
    os.chdir(_cwd)
SYMBOLS = {"101": "A", "102": "B"}


class FakeMyGene:
    queries: list = []

    def __init__(self):
        pass

    def querymany(self, ids, **kwargs):
        FakeMyGene.queries.append((list(ids), kwargs))
        index = [str(i) for i in ids]
        return pd.DataFrame({"symbol": [SYMBOLS.get(i, np.nan) for i in index],
                             "notfound": [np.nan if i in SYMBOLS else True for i in index]}, index=index)


def load(module: str, tree: Path, name: str):
    source = ROOT / "phoskintime" / "processing" / f"{module}.py"
    mod = types.ModuleType(name)
    mod.__file__ = str(tree / "phoskintime" / "processing" / f"{module}.py")
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), mod.__dict__)
    return mod


@pytest.fixture
def tree(tmp_path, monkeypatch):
    (tmp_path / "processing" / "raw").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "processing")  # restores the working directory after the test
    fake = types.ModuleType("mygene")
    fake.MyGeneInfo = FakeMyGene
    monkeypatch.setitem(sys.modules, "mygene", fake)
    FakeMyGene.queries = []
    return tmp_path


#: the protein grid of the tree's config.toml: the minutes of the MS file's unit_time 0..13 (N37)
MS_TIMES = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
MS_NAMES = ["0", "0.5", "0.75", "1", "2", "4", "8", "16", "30", "60", "120", "240", "480", "960"]


def write_raw(tree: Path):
    raw = tree / "processing" / "raw"
    (tree / "configs").mkdir(exist_ok=True)
    (tree / "configs" / "config.toml").write_text(f"[networkmodel.timepoints]\nprotein = {MS_TIMES}\n",
                                                  encoding="utf-8")
    pd.DataFrame({"source": ["x1", "x1", "x2", "x3", "x4", "x5"],
                  "target": ["y"] * 6,
                  "source_genesymbol": ["T1", "T1", "COMPLEX:q", "T3", " ", None],
                  "target_genesymbol": ["A", "A", "A", "OTHER", "A", "A"]}
                 ).assign(source=["x1", "x1", "COMPLEX:a_b", "x3", "x4", "x5"]).to_csv(raw / "CollecTRI.csv",
                                                                                     index=False)
    pd.DataFrame({"GeneID": ["A", "A", "B", None, " "], "Psite": ["S_1", "S_2", "Y_4", "T_1", "T_1"]}
                 ).to_csv(raw / "input2.csv", index=False)
    rows = []
    for gene, site in (("101", "s_10"), ("101", None), ("102", "y_4"), ("102", "k_7"), ("999", "T_2")):
        for t in range(14):
            rows.append({"GeneID": gene, "site": site, "unit_time": t, "predict_mean": t / 10.0,
                         "predict_std": 0.1})
    pd.DataFrame(rows).to_csv(raw / "MS_Gaussian_updated_09032023.csv", index=False)
    cols = ["Min4vsCtrl", "Min8vsCtrl", "Min15vsCtrl", "Min30vsCtrl", "Hr1vsCtrl", "Hr2vsCtrl", "Hr4vsCtrl",
            "Hr8vsCtrl", "Hr16vsCtrl"]
    pd.DataFrame({"GeneID": ["101", "999"], **{c: [float(i), -1.0] for i, c in enumerate(cols)}, "other": [0, 0]}
                 ).to_csv(raw / "Rout_LimmaTable.csv", index=False)


@pytest.mark.parametrize("value, expected", [(np.nan, ""), ("", ""), ("y_1172", "Y_1172"), ("s_1_a", "S_1_a"),
                                             ("abc", "ABC")])
def test_format_site(tree, value, expected):
    assert load("cleanup", tree, "c").format_site(value) == expected


def test_the_whole_preprocessing_pipeline(tree):
    write_raw(tree)
    mod = load("cleanup", tree, "__main__")  # runs the pipeline of ``python -m phoskintime.processing.cleanup``
    data = tree / "data"
    assert Path(os.getcwd()) == tree / "processing" and mod.DATA_DIR == data
    edges = pd.read_csv(data / "input4.csv")
    assert list(zip(edges.Source, edges.Target)) == [("T1", "A")]  # no complexes, blanks, duplicates, other targets
    ms = pd.read_csv(data / "input1.csv", keep_default_na=False)
    assert list(ms.columns) == ["GeneID", "Psite"] + MS_NAMES  # named by the time in minutes (N37)
    got = set(zip(ms.GeneID.astype(str), ms.Psite))
    assert got == {("A", "S_10"), ("A", ""), ("B", "Y_4"), ("999", "T_2")}  # k_7 dropped, unknown id kept
    assert ms["0"].iloc[0] == 1.0 and ms["120"].iloc[0] == pytest.approx(2.0)
    std = pd.read_csv(tree / "processing" / "input1_wstd.csv", keep_default_na=False)
    assert std["120_std"].iloc[0] == pytest.approx(2.0 * np.log(2) * 0.1)
    rna = pd.read_csv(data / "input3.csv")
    assert list(rna.GeneID.astype(str)) == ["A", "999"]
    assert list(rna.columns) == ["GeneID", "4", "8", "15", "30", "60", "120", "240", "480", "960"]
    assert rna.loc[0, "30"] == 8.0 and rna.loc[1, "960"] == 0.5 and "other" not in rna
    assert (data / "input2.csv").is_file()
    for name in mod.PROCESSED_FILES:
        assert not (tree / "processing" / name).exists()  # moved, not copied
    assert len(FakeMyGene.queries) == 3 and FakeMyGene.queries[0][1]["species"] == "human"


def test_move_processed_files_skips_missing_files(tree):
    mod = load("cleanup", tree, "c")
    (tree / "processing" / "input3.csv").write_text("GeneID\nA\n")
    mod.move_processed_files()
    assert sorted(p.name for p in (tree / "data").iterdir()) == ["input3.csv"]
    assert not (tree / "processing" / "input3.csv").exists()


def test_symbol_update_without_misses(tree, monkeypatch):
    mod = load("cleanup", tree, "c")

    class AllFound(FakeMyGene):
        def querymany(self, ids, **kwargs):
            return pd.DataFrame({"symbol": ["A"]}, index=[str(i) for i in ids])

    monkeypatch.setattr(mod.mygene, "MyGeneInfo", AllFound)
    pd.DataFrame({"GeneID": [101, 101], "x1": [1, 2]}).to_csv("f.csv", index=False)
    mod.update_gene_symbols("f.csv")
    assert list(pd.read_csv("f.csv").GeneID) == ["A", "A"]


# ------------------------------------------------------------------------------------------------ mapping

def workbooks(tree: Path):
    data = tree / "data"
    data.mkdir(exist_ok=True)
    tf = pd.DataFrame({"mRNA": ["A", "A", "A", "B"], "TF": ["T1", "T2", "T3", "T1"],
                       "Value": [0.6, 0.4, 0.0001, 0.5]})
    kin = pd.DataFrame({"Gene": ["A", "A", "A", "A", "C"], "Psite": ["S_1", "S_2", "S_2", "S_2", "T_1"],
                        "Kinase": ["K1", "K1", "K2", "K3", "K1"], "Alpha": [1.0, 0.7, 0.3, 0.0, 0.5]})
    for name, df in (("tfopt_results.xlsx", tf), ("kinopt_results.xlsx", kin)):
        with pd.ExcelWriter(data / name) as w:
            df.to_excel(w, sheet_name="Alpha Values", index=False)


def test_map_optimization_results_filters_and_joins(tree):
    workbooks(tree)
    mod = load("map", tree, "m")
    out = mod.map_optimization_results(tree / "data" / "tfopt_results.xlsx", tree / "data" / "kinopt_results.xlsx")
    assert list(zip(out.mRNA, out.Psite, out.Kinase)) == [("A", "S_1", "K1"), ("A", "S_2", "K1, K2"),
                                                          ("C", "T_1", "K1")]
    assert out.loc[0, "TF"] == "T1, T2" and out.loc[0, "TF_strength"] == "0.6, 0.4"
    assert out.loc[1, "TF"] == "" and out.loc[1, "TF_strength"] == ""  # repeated cell blanked
    assert pd.isna(out.loc[2, "TF"])


def test_cytoscape_edges_and_nodes(tree):
    mod = load("map", tree, "m")
    pd.DataFrame({"mRNA": ["A", "C"], "Psite": ["S_2", "T_1"], "Kinase": ["K1, K2", None],
                  "Kinase_strength": ["0.7", None], "TF": ["T1", "K1"], "TF_strength": ["0.6", "0.2"]}
                 ).to_csv("m.csv", index=False)
    edges = mod.create_cytoscape_table("m.csv")
    assert list(zip(edges.Source, edges.Target, edges.Interaction)) == [
        ("K1", "A", "phosphorylates"), ("K2", "A", "phosphorylates"), ("T1", "A", "regulates"),
        ("K1", "C", "regulates")]
    assert list(edges.Strength.astype(str)) == ["0.7", "", "0.6", "0.2"]
    nodes = mod.generate_nodes(edges).set_index("Node")
    assert nodes.loc["T1", "Type"] == "TF" and nodes.loc["K1", "Type"] == "Kinase"
    assert nodes.loc["A", "Psite"] == "S_2" and nodes.loc["T1", "Psite"] == ""


def test_the_mapping_script_with_kinetic_strengths(tree):
    workbooks(tree)
    params = tree / "Distributive_results" / "Distributive"
    params.mkdir(parents=True)
    with pd.ExcelWriter(params / "Distributive_results.xlsx") as w:
        pd.DataFrame({"S1": [11.0], "S2": [22.0]}).to_excel(w, sheet_name="A_params", index=False)
    load("map", tree, "__main__")  # runs ``python -m phoskintime.processing.map``
    out = tree / "mapping"
    assert {p.name for p in out.iterdir()} == {"mapping.csv", "mapping_.csv", "nodes.csv",
                                                "mapping_Distributive.csv", "mapping_Distributive_.csv"}
    m = pd.read_csv(out / "mapping_Distributive.csv").set_index(["mRNA", "Psite"])["Kinetic_strength"]
    assert m[("A", "S_1")] == 11.0 and m[("A", "S_2")] == 22.0 and np.isnan(m[("C", "T_1")])  # no C sheet
    e = pd.read_csv(out / "mapping_Distributive_.csv")
    phos = e[(e.Interaction == "phosphorylates") & (e.Target == "A")]
    assert list(phos.Kinetic_strength) == [11.0, 22.0, 22.0]
    nodes = pd.read_csv(out / "nodes.csv").set_index("Node")
    assert nodes.loc["A", "Psite"] == "S_1, S_2"
    assert not list((tree / "processing").glob("*.csv"))
