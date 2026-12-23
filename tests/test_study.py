"""Study folders (phoskintime.study): ids, conversions, sources, the ptmweave adapter, the engine's inputs, replicates,
a study without a network, and one run end to end. The data are invented (tests/study_synthetic.py)."""
from __future__ import annotations

import json
import tomllib
import zipfile

import numpy as np
import pandas as pd
import pytest

from phoskintime.study import StudyError, ids, load
from phoskintime.study import convert
from phoskintime.study.materialize import materialize
from tests.study_synthetic import write_network, write_study


# --- ids -------------------------------------------------------------------------------------------------------------
def test_canonical_ids_round_trip():
    assert ids.site_id("P04637", "s", 15, "Phosphorylation") == "P04637-S-15-phospho"
    assert ids.parse("P04637-S-15-phospho") == {"kind": "site", "protein": "P04637", "residue": "S", "position": 15,
                                                "ptm": "phospho"}
    assert ids.parse("P04637")["kind"] == "protein"
    assert ids.to_engine("P04637-S-15-phospho") == ("P04637", "S_15")
    assert ids.from_engine("P04637", "S_15") == "P04637-S-15-phospho"
    assert ids.parse("S0")["kind"] == "protein"  # an opaque name: a protein id, refused by a site layer
    for bad in ("P04637_S15", "P04637-S-15", "P04637-S-15-nonsense"):
        with pytest.raises(ids.IdError):
            ids.parse(bad)


def test_ptm_id_wins_and_a_mismatch_is_an_error():
    row = {"protein": "P1", "residue": "S", "position": 5, "ptm": "phospho"}
    assert ids.row_id(row, site=True, where="t") == "P1-S-5-phospho"
    assert ids.row_id({"ptm_id": "P1-S-5-phospho"}, site=True, where="t") == "P1-S-5-phospho"
    assert ids.row_id({**row, "ptm_id": "P1-S-5-phospho"}, site=True, where="t") == "P1-S-5-phospho"
    with pytest.raises(ids.IdError, match="disagree"):
        ids.row_id({**row, "ptm_id": "P1-T-5-phospho"}, site=True, where="t")
    with pytest.raises(ids.IdError, match="protein id in a site sheet"):
        ids.row_id({"ptm_id": "P1"}, site=True, where="t")


# --- conversions -----------------------------------------------------------------------------------------------------
def test_declarations_must_exist_and_agree():
    with pytest.raises(convert.ConvertError, match="no time_unit"):
        convert.resolve("s", meta={"value_type": "linear_fc"})
    with pytest.raises(convert.ConvertError, match="'min' in meta and 'h' in config"):
        convert.resolve("s", meta={"time_unit": "min", "value_type": "linear_fc"}, config={"time_unit": "hours"})
    with pytest.raises(convert.ConvertError, match="needs a baseline"):
        convert.resolve("s", meta={"time_unit": "min", "value_type": "intensity"})
    d = convert.resolve("s", meta={"time_unit": "min", "value_type": "linear_fc"}, config={"time_unit": "minutes"})
    assert d["declared_by"] == {"time_unit": ["meta", "config"], "value_type": ["meta"]}


def test_log2_intensity_over_each_replicates_own_reference():
    df = pd.DataFrame({"id": ["a"] * 4, "condition": ["c"] * 4, "replicate": ["r1", "r1", "r2", "r2"],
                       "time": [0.0, 1.0, 0.0, 1.0], "value": [10.0, 11.0, 12.0, 14.0]})
    decl = convert.resolve("s", meta={"time_unit": "h", "value_type": "log2_intensity", "baseline": 0})
    out, rec = convert.apply(df, decl, "s")
    np.testing.assert_allclose(out["value"], [1.0, 2.0, 1.0, 4.0])
    np.testing.assert_allclose(out["time"], [0.0, 60.0, 0.0, 60.0])
    assert rec["conversion"][0] == "2 ** value" and rec["series_without_baseline"] == []


# --- the study folder ------------------------------------------------------------------------------------------------
def test_study_with_replicates_and_network(tmp_path):
    s = load(write_study(tmp_path / "s"))
    assert set(s.layers) == {"mrna", "protein", "phospho"}
    assert sorted(s.layers["phospho"].rows["replicate"].unique()) == ["r1", "r2"]
    assert not s.no_network and s.record()["label"] == "network"
    rec = s.network_record
    assert rec["edges_left_out"]["phosphatase"] == 1 and rec["edges_left_out"]["other_ptm"] == 1
    assert rec["edges_left_out"]["protein-protein"] == 1
    assert rec["unmatched"]["network_only"] == ["P10002-K-7-acetyl", "P99999"]
    assert sorted(s.kinase_edges["Psite"]) == ["S_5", "T_9", "Y_3"]
    assert list(s.tf_edges[["Source", "Target"]].itertuples(index=False, name=None)) == [("T10001", "P10002")]
    assert set(s.entities.loc[s.entities["id"] == "P10001", "gene"]) == {"GENEA"}  # display only
    assert set(rec["files_sha256"]) == {"manifest.json", "nodes.parquet", "edges.parquet"}


def test_network_as_csv(tmp_path):
    root = write_study(tmp_path / "s", network=False)
    write_network(root / "network", csv=True)
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace('network = "none"', 'network = "network"'), "utf-8")
    assert len(load(root).kinase_edges) == 3


def test_log2_sheet_is_converted(tmp_path):
    s = load(write_study(tmp_path / "s", log2_protein=True))
    lay = s.layers["protein"]
    assert lay.conversion["conversion"] == ["2 ** value"]
    assert np.allclose(lay.rows.loc[lay.rows["time"] == 0.0, "value"], 1.0)


def test_ptmcurve_raw_observations_and_reference_time(tmp_path):
    s = load(write_study(tmp_path / "s", ptmcurve=True))
    lay = s.layers["phospho"]
    assert lay.source == "ptmcurve" and lay.record["reference_time_from"] == "contrasts.csv"
    assert lay.record["series_baseline_read"] is False and lay.record["curves_read"] is False
    assert lay.record["rows"] == lay.record["rows_used"] + 1  # the row marked used = false is left out
    # fold changes of the raw observations over the same replicate at the reference time (not series.csv baseline)
    assert np.allclose(lay.rows.loc[lay.rows["time"] == 0.0, "value"], 1.0)
    assert lay.rows["value"].max() < 3.0
    assert sorted(lay.rows["time"].unique())[:3] == [0.0, 0.5, 1.0]  # hours -> minutes


def test_ptmcurve_reference_time_from_statistics_or_declared(tmp_path):
    root = write_study(tmp_path / "s", ptmcurve=True)
    b = root / "ptmcurve" / "sites"
    (b / "contrasts.csv").unlink()
    with pytest.raises(StudyError, match="needs a baseline"):
        load(root)
    meta = json.loads((b / "metadata.json").read_text(encoding="utf-8"))
    meta["statistics"] = {"ref_time": None}
    (b / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert load(root).layers["phospho"].record["reference_time_from"] == "metadata.json statistics.ref_time"


@pytest.mark.parametrize("old_id, message", [("P10001_S5", "not canonical"), ("S0", "protein ids")])
def test_ptmcurve_ids_must_be_canonical(tmp_path, old_id, message):
    root = write_study(tmp_path / "s", ptmcurve=True)
    obs = root / "ptmcurve" / "sites" / "observations.csv"
    obs.write_text(obs.read_text(encoding="utf-8").replace("P10001-S-5-phospho", old_id), encoding="utf-8")
    with pytest.raises(StudyError, match=message):
        load(root)


@pytest.mark.parametrize("change, message", [
    ("sheet_and_bundle", "one source per layer"),
    ("stray_sheet", "feed no layer"),
    ("config_conflict", "'min' in meta and 'h' in config"),
    ("duplicate_rows", "give a replicate column"),
])
def test_ambiguity_is_an_error(tmp_path, change, message):
    root = write_study(tmp_path / "s", ptmcurve=change == "sheet_and_bundle")
    x = root / "data.xlsx"
    sheets = pd.read_excel(x, sheet_name=None)
    if change == "sheet_and_bundle":
        sheets["phospho"] = sheets["protein"]
    elif change == "stray_sheet":
        sheets["extra"] = sheets["protein"]
    elif change == "duplicate_rows":
        sheets["protein"] = sheets["protein"].drop(columns=["replicate"])
    if change == "config_conflict":
        cfg = root / "config.toml"
        cfg.write_text(cfg.read_text(encoding="utf-8").replace(
            "[study]\n", "[study.sources.protein]\ntime_unit = \"h\"\n\n[study]\n", 1), encoding="utf-8")
    with pd.ExcelWriter(x) as xw:
        for k, v in sheets.items():
            v.to_excel(xw, sheet_name=k, index=False)
    with pytest.raises(StudyError, match=message):
        load(root)


def test_inputs_and_run_config(tmp_path):
    s = load(write_study(tmp_path / "s", network=False, conditions=("ctrl", "egf")))
    conf = materialize(s, tmp_path / "run")
    sd = tmp_path / "run" / "study"
    ms = pd.read_csv(sd / "inputs" / "ms.csv")
    assert list(ms.columns[:4]) == ["GeneID", "Psite", "Condition", "Replicate"]
    cfg = tomllib.loads(conf.read_text(encoding="utf-8"))
    nm = cfg["networkmodel"]
    assert nm["entities_from"] == "data" and nm["time_unit"] == "min" and nm["kinopt"] == ""
    assert "study" not in cfg
    assert nm["timepoints"]["rna"] == [0.0, 30.0, 60.0, 120.0, 240.0]
    rec = json.loads((sd / "study.json").read_text(encoding="utf-8"))
    assert rec["label"] == "no network" and rec["files_sha256"] == s.files
    assert "data.xlsx" in rec["files_sha256"] and (sd / "folder" / "data.xlsx").is_file()
    assert pd.read_csv(sd / "inputs" / "conditions.csv")["condition"].tolist() == ["ctrl", "egf"]


def test_study_keys_in_networkmodel_are_refused(tmp_path):
    root = write_study(tmp_path / "s")
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("[networkmodel]\n", "[networkmodel]\nms = \"x.csv\"\n", 1),
                   encoding="utf-8")
    with pytest.raises(StudyError, match="set by the study folder"):
        materialize(load(root), tmp_path / "run")


def test_no_network_template_writes_its_dynamics(tmp_path):
    root = write_study(tmp_path / "s", network=False)
    text = (root / "mechanism.toml").read_text(encoding="utf-8")
    assert 'kind = "transcription"' in text and 'rate = "{A}"' in text.split("study without a network", 1)[1]
    assert 'where = "no_kinase"' in text
    from phoskintime.networkmodel.model import mechanism

    mechanism.load(root / "mechanism.toml")  # the file is valid


# --- replicates in the engine ----------------------------------------------------------------------------------------
def test_replicate_means_and_restore():
    from phoskintime.networkmodel.data import replicates

    df = pd.DataFrame({"protein": ["A"] * 4, "time": [0.0, 0.0, 5.0, 5.0], "fc": [1.0, 3.0, 2.0, 4.0],
                       "replicate": ["r1", "r2", "r1", "r2"]})
    m = replicates.means(df)
    assert m["fc"].tolist() == [2.0, 3.0] and "replicate" not in m
    kept = m.iloc[1:].assign(w=1.0)
    back = replicates.restore(kept, df)
    assert back["fc"].tolist() == [2.0, 4.0] and back["w"].tolist() == [1.0, 1.0]
    plain = df.drop(columns=["replicate"])
    assert replicates.means(plain) is plain and replicates.restore(plain, plain) is plain


def test_read_ms_keeps_replicates(tmp_path):
    from phoskintime.networkmodel.data.io import read_ms

    p = tmp_path / "ms.csv"
    pd.DataFrame({"GeneID": ["A", "A"], "Psite": ["S_1", "S_1"], "Replicate": ["r1", "r2"], "0": [1.0, 1.0],
                  "5": [2.0, 3.0]}).to_csv(p, index=False)
    prot, pho = read_ms(p, time_points=[0.0, 5.0], scaling_method="none", time_unit="min")
    assert sorted(pho["replicate"]) == ["r1", "r1", "r2", "r2"] and len(prot) == 0


# --- check and run ---------------------------------------------------------------------------------------------------
def test_check_builds_the_problem(tmp_path):
    from phoskintime.study import check

    rep = check(write_study(tmp_path / "s", network=False), work_dir=tmp_path / "w")
    assert rep["ok"], rep["validation"]["errors"]
    assert rep["study"]["label"] == "no network"


def test_run_end_to_end_bundle_carries_the_study(tmp_path):
    from phoskintime.common.bundle import check_bundle
    from phoskintime.study import run

    root = write_study(tmp_path / "s", network=False)
    out = run(root, output_dir=tmp_path / "run", log=tmp_path / "run.log")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["run_label"] == "no network" and meta["study"]["name"] == "s"
    status = pd.read_csv(out / "parameter_status.csv")
    assert status["group"].eq("k_basal").sum() == 3  # every site of a study without a network: its basal inflow
    from phoskintime.networkmodel.run.api import bundle_path

    bundle = bundle_path(out)
    assert check_bundle(bundle).ok
    with zipfile.ZipFile(bundle) as z:
        names = z.namelist()
        man = json.loads(z.read(next(n for n in names if n.endswith("/manifest.json"))))
    assert man["study"]["label"] == "no network"
    assert man["study"]["files_sha256"] == meta["study"]["files_sha256"]
    assert any(n.endswith("provenance/study/folder/data.xlsx") for n in names)


# --- ptmweave 0.2.0's example network (tests/fixtures/ptmweave_example_network: copied from ptmweave's
# tests/fixtures/example_network at its release 0.2.0, not imported) ---------------------------------------------------
@pytest.mark.parametrize("form", ["parquet", "csv"])
def test_ptmweave_example_network(tmp_path, form):
    import shutil
    from pathlib import Path

    from phoskintime.study import ptmweave

    src = Path(__file__).parent / "fixtures" / "ptmweave_example_network"
    net_dir = tmp_path / "network"
    net_dir.mkdir()
    shutil.copy(src / "manifest.json", net_dir)
    for name in ("nodes", "edges"):
        shutil.copy(src / f"{name}.{form}", net_dir)
    net = ptmweave.read(net_dir)
    assert net["manifest"]["ptmweave_version"] == "0.2.0"
    data_ids = {"Q9ZZB2", "Q9ZZB2-S-8-phospho", "Q9ZZB2-T-13-phospho", "Q9ZZC3", "Q9ZZX9"}
    kin, tf, rec = ptmweave.adapt(net, data_ids=data_ids)
    assert kin.to_dict("records") == [{"GeneID": "Q9ZZB2", "Psite": "S_8", "Kinase": "{Q9ZZA1}"},
                                      {"GeneID": "Q9ZZB2", "Psite": "T_13", "Kinase": "{Q9ZZA1}"}]
    assert tf.to_dict("records") == [{"Source": "Q9ZZC3", "Target": "Q9ZZB2", "Sign": -1}]
    assert rec["edges_left_out"] == {"phosphatase": 1, "other_ptm": 0, "ptm<->ptm": 1, "protein-protein": 2,
                                     "unsigned_enzyme": 0, "other": 0}
    # score_kind from the manifest, per source; the score is never a weight
    src_rec = rec["edge_sources"]
    assert src_rec["omnipath"]["score_kind"] == "count" and src_rec["omnipath"]["score_range"] == [0, None]
    assert src_rec["ptmcode"]["score_kind"] == "none"
    assert src_rec["omnipath"]["edges_used"] == 3 and src_rec["omnipath"]["edges_left_out"] == 3
    assert src_rec["ptmcode"]["edges_used"] == 0 and src_rec["ptmcode"]["edges_left_out"] == 1
    assert rec["score_used_as_weight"] is False
    assert rec["network_provenance"]["licences"]["non_commercial"] is True
    assert rec["unmatched"]["data_only"] == ["Q9ZZX9"]
    assert "Q9ZZC3-S-20-phospho" in rec["unmatched"]["network_only"]
    assert set(rec["files_sha256"]) == {"manifest.json", f"nodes.{form}", f"edges.{form}"}


def test_ptmweave_source_without_score_kind_is_refused(tmp_path):
    import shutil
    from pathlib import Path

    from phoskintime.study import ptmweave

    src = Path(__file__).parent / "fixtures" / "ptmweave_example_network"
    net_dir = tmp_path / "network"
    shutil.copytree(src, net_dir)
    man = json.loads((net_dir / "manifest.json").read_text(encoding="utf-8"))
    del man["sources"]["omnipath"]["score_kind"]
    (net_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ptmweave.NetworkError, match="no score_kind"):
        ptmweave.adapt(ptmweave.read(net_dir), data_ids=set())


FAKE_PTMWEAVE = '''import sys, pandas as pd
# stands in for `ptmweave map IN -o OUT`: GENE* symbols map to their table's accession, GENEX is unknown
_, cmd, src, _o, out = sys.argv[:5]
table = {"GENEA": "P10001", "GENEB": "P10002", "KINA": "K10001", "TFA": "T10001", "GENEA2": "P10001",
         "NKX3-1": "Q99801", "HLA_A": "P04439", "ZNF 7": "P17097"}
df = pd.read_csv(src, dtype=str, keep_default_na=False)
rows = []
for i, r in enumerate(df.to_dict("records"), 1):
    acc = table.get(r["gene"])
    sid = None if acc is None else (acc if not r["residue"] else f"{acc}-{r['residue']}-{r['position']}-{r['ptm']}")
    rows.append({"input_row": i, "input": r["gene"], "id": sid, "accession": acc, "gene": r["gene"],
                 "residue": r["residue"], "position": r["position"], "ptm": r["ptm"],
                 "status": "ok" if acc else "unknown", "reason": None if acc else "not found in the mapping table"})
pd.DataFrame(rows).to_csv(out, index=False)
'''


def _symbol_study(tmp_path, extra=None):
    """The synthetic study with gene symbols only (no accessions) in the protein and phospho sheets."""
    import sys

    root = write_study(tmp_path / "s")
    with pd.ExcelFile(root / "data.xlsx") as xf:
        sheets = {s: pd.read_excel(xf, sheet_name=s) for s in xf.sheet_names}
    for s in ("protein", "phospho", "mrna"):
        sheets[s]["protein"] = None
    if extra is not None:
        sheets["protein"] = pd.concat([sheets["protein"], extra(sheets["protein"])], ignore_index=True)
    with pd.ExcelWriter(root / "data.xlsx") as xw:
        for s, df in sheets.items():
            df.to_excel(xw, sheet_name=s, index=False)
    script = tmp_path / "fake_ptmweave.py"
    script.write_text(FAKE_PTMWEAVE, encoding="utf-8")
    return root, f"{sys.executable} {script}"


def test_ids_from_ptmweave_map_and_unmapped_listed(tmp_path):
    from phoskintime.study import map_ids

    def unknown(df):
        x = df[df["gene"] == "GENEA"].copy()
        x["gene"] = "GENEX"
        return x

    root, cmd = _symbol_study(tmp_path, unknown)
    with pytest.raises(StudyError, match="ptm_id|protein|accession|id"):
        load(root)  # symbols only and no id table: no id
    rec = map_ids(root, command=cmd)
    assert rec["not_ok"] == {"unknown": 1} and rec["ok"] >= 4
    st = load(root)
    assert set(st.layers["protein"].rows["protein"]) == {"P10001", "P10002", "K10001", "T10001"}
    assert "P10001-S-5-phospho" in set(st.layers["phospho"].rows["id"])
    un = st.record()["ids"]["unmapped"]
    assert [u["entity"] for u in un] == ["GENEX"] and un[0]["status"] == "unknown" and un[0]["rows"] > 0
    assert "not found" in un[0]["reason"]
    # a sheet that changes after the mapping: the id table is stale
    with pd.ExcelFile(root / "data.xlsx") as xf:
        sheets = {s: pd.read_excel(xf, sheet_name=s) for s in xf.sheet_names}
    sheets["protein"].loc[0, "gene"] = "GENEB2"
    with pd.ExcelWriter(root / "data.xlsx") as xw:
        for s, df in sheets.items():
            df.to_excel(xw, sheet_name=s, index=False)
    with pytest.raises(StudyError, match="study map"):
        load(root)


def test_two_entities_with_one_id_are_an_error(tmp_path):
    from phoskintime.study import map_ids

    def alias(df):
        x = df[df["gene"] == "GENEA"].copy()
        x["gene"] = "GENEA2"
        return x

    root, cmd = _symbol_study(tmp_path, alias)
    map_ids(root, command=cmd)
    with pytest.raises(StudyError, match="several entities.*P10001.*GENEA, GENEA2"):
        load(root)


def _with_noise(root, sd=("mrna", "protein", "phospho"), noise=True):
    """The study's sheets ``sd`` with an sd column (0.1 for r1, 0.2 for r2) and noise = "data" in its config."""
    if sd:
        with pd.ExcelFile(root / "data.xlsx") as xf:
            sheets = {s: pd.read_excel(xf, sheet_name=s) for s in xf.sheet_names}
        for name in sd:
            sheets[name]["sd"] = np.where(sheets[name]["replicate"] == "r1", 0.1, 0.2)
        with pd.ExcelWriter(root / "data.xlsx") as xw:
            for s, df in sheets.items():
                df.to_excel(xw, sheet_name=s, index=False)
    if noise:
        cfg = root / "config.toml"
        cfg.write_text(cfg.read_text(encoding="utf-8").replace("[networkmodel]\n", '[networkmodel]\nnoise = "data"\n', 1),
                       encoding="utf-8")
    return root


def test_noise_data_weighs_rows_by_their_sd(tmp_path):
    from phoskintime.networkmodel.run import api

    root = _with_noise(write_study(tmp_path / "s", network=False))
    st = load(root)
    conv = st.layers["protein"].conversion
    assert conv["sd"]["conversion"] == "none" and conv["sd"]["rows"] > 0
    p = api.problem(materialize(st, tmp_path / "run"), work_dir=tmp_path / "w")
    w = p.net.df_prot.set_index("replicate")["w"]
    assert np.allclose(w.groupby(level=0).first().to_dict()["r1"], 1.6)  # 100 and 25, mean 1 over equal counts
    assert np.allclose(w.groupby(level=0).first().to_dict()["r2"], 0.4)
    assert np.isclose(p.net.df_prot["w"].mean(), 1.0)
    assert set(np.round(p.net.df_pho["w"], 9)) == {1.6, 0.4}
    # a layer without an sd column: an error, not a default weight
    part = _with_noise(write_study(tmp_path / "p", network=False), sd=("protein",))
    with pytest.raises(Exception, match="mrna rows have no positive sd"):
        api.problem(materialize(load(part), tmp_path / "run_p"), work_dir=tmp_path / "w2")


def test_noise_default_is_uniform_and_data_without_sd_is_an_error(tmp_path):
    from phoskintime.networkmodel.run import api

    root = _with_noise(write_study(tmp_path / "s", network=False), noise=False)
    p = api.problem(materialize(load(root), tmp_path / "run"), work_dir=tmp_path / "w")
    assert (p.net.df_prot["w"] == 1.0).all()  # the default: unchanged
    root2 = _with_noise(write_study(tmp_path / "s2", network=False), sd=())
    with pytest.raises(Exception, match="noise_sd_file"):
        api.problem(materialize(load(root2), tmp_path / "run2"), work_dir=tmp_path / "w3")


def test_sd_of_log2_intensity_by_the_delta_method():
    """ptmcurve's noise_sd on log2 intensity: sd(fc) = ln 2 * fc * sd (the reference value's own sd not carried)."""
    df = pd.DataFrame({"id": "P10001", "condition": "default", "replicate": "r1", "time": [0.0, 1.0],
                       "value": [10.0, 11.0], "sd": [0.1, 0.1]})
    decl = convert.resolve("t", metadata={"time_unit": "h", "value_type": "log2_intensity", "baseline": 0.0})
    out, rec = convert.apply(df, decl, "t")
    assert np.allclose(out["value"], [1.0, 2.0]) and np.allclose(out["sd"], np.log(2) * np.array([1.0, 2.0]) * 0.1)
    assert "delta method" in rec["sd"]["conversion"] and list(out["time"]) == [0.0, 60.0]
    assert rec["sd"]["rows_log2_sd_above_limit"] == 0 and "warning" not in rec["sd"]


def test_a_log2_sd_above_one_half_warns_and_points_to_log_space(caplog):
    """Owner decision 2026-12-22: the delta method is kept; above sd 0.5 on the log2 scale it warns."""
    df = pd.DataFrame({"id": "P10001", "condition": "default", "replicate": "r1", "time": [0.0, 1.0, 2.0],
                       "value": [10.0, 11.0, 12.0], "sd": [0.1, 0.5, 0.8]})
    decl = convert.resolve("t", metadata={"time_unit": "h", "value_type": "log2_intensity", "baseline": 0.0})
    with caplog.at_level("WARNING"):
        out, rec = convert.apply(df, decl, "t")
    assert rec["sd"]["rows_log2_sd_above_limit"] == 1 and rec["sd"]["log2_sd_max"] == 0.8
    assert "poor approximation" in rec["sd"]["warning"] and 'transformation = "log"' in rec["sd"]["warning"]
    assert any("above 0.5 on the log2 scale" in r.message for r in caplog.records)
    assert np.allclose(out["sd"], np.log(2) * out["value"] * df["sd"])  # the values are converted as before


def _without_kinase_data(root):
    with pd.ExcelFile(root / "data.xlsx") as xf:
        sheets = {s: pd.read_excel(xf, sheet_name=s) for s in xf.sheet_names}
    sheets["protein"] = sheets["protein"][sheets["protein"]["protein"] != "K10001"]
    with pd.ExcelWriter(root / "data.xlsx") as xw:
        for s, df in sheets.items():
            df.to_excel(xw, sheet_name=s, index=False)
    return root


def test_a_kinase_without_data_is_dropped_and_its_sites_go_basal(tmp_path):
    """Owner decision 2026-12-22 (V29's rule for kinases): default drop with a report; its sites without any kinase
    left fall back to the basal rate (N32); kinase_data_fallback = "error" stops."""
    from phoskintime.networkmodel.run import api

    root = _without_kinase_data(write_study(tmp_path / "s"))
    p = api.problem(materialize(load(root), tmp_path / "run"), work_dir=tmp_path / "w")
    rec = p.net.report["kinases_without_data"]
    assert rec["kinases"] == ["K10001"] and rec["dropped_edges"] and rec["sites_without_any_kinase"]
    idx = p.net.idx
    assert "K10001" not in idx.kinases
    assert {tuple(x) for x in rec["sites_without_any_kinase"]} <= set(idx.no_kinase_sites)
    assert any(str(n).startswith("k_basal[") for n in p.parameter_names)
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("[networkmodel]\n",
                                                           '[networkmodel]\nkinase_data_fallback = "error"\n', 1),
                   encoding="utf-8")
    with pytest.raises(Exception, match="no protein data and no declared input"):
        api.problem(materialize(load(root), tmp_path / "run2"), work_dir=tmp_path / "w2")


def _no_redistribution(root, storage=None, build=None):
    import re

    man = root / "network" / "manifest.json"
    m = json.loads(man.read_text())
    m["licences"] = {"no_redistribution": True, "non_commercial": False}
    man.write_text(json.dumps(m))
    cfg = root / "config.toml"
    text = cfg.read_text(encoding="utf-8")
    extra = "".join(f"{k} = {json.dumps(v)}\n" for k, v in (("network_storage", storage), ("network_build", build))
                    if v is not None)
    cfg.write_text(re.sub(r"(?m)^\[study\]\n", "[study]\n" + extra, text, count=1), encoding="utf-8")
    return root


def test_a_no_redistribution_network_is_stored_by_reference(tmp_path):
    """Owner decision 2026-12-22: the run's copy (and the bundle) holds the network's manifest, sha256s and build
    command, not its edges; the copy runs again only after the command rebuilt the same files."""
    import shutil
    import sys

    from tests.study_synthetic import write_network

    root = write_study(tmp_path / "s", network=False)
    shutil.rmtree(root / "network", ignore_errors=True)
    write_network(root / "network", csv=True)
    (root / "config.toml").write_text((root / "config.toml").read_text().replace('network = "none"\n', ""))
    with pytest.raises(StudyError, match="no_redistribution"):
        load(_no_redistribution(root))
    script = tmp_path / "build_net.py"  # stands in for `ptmweave build ... -o network`
    script.write_text("import json, sys\nsys.path.insert(0, sys.argv[1])\nfrom pathlib import Path\n"
                      "from tests.study_synthetic import write_network\nwrite_network(Path('network'), csv=True)\n"
                      "m = Path('network/manifest.json'); d = json.loads(m.read_text())\n"
                      "d['licences'] = {'no_redistribution': True, 'non_commercial': False}\n"
                      "m.write_text(json.dumps(d))\n")
    from pathlib import Path as _P

    repo = _P(__file__).resolve().parents[1]
    build = f"{sys.executable} {script} {repo}"
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text().replace("[study]\n", f"[study]\nnetwork_storage = \"reference\"\n"
                                                        f"network_build = {json.dumps(build)}\n", 1))
    st = load(root)
    assert st.network_record["storage"] == "reference"
    materialize(st, tmp_path / "run")
    copy = tmp_path / "run" / "study" / "folder"
    assert sorted(p.name for p in (copy / "network").iterdir()) == ["manifest.json", "network_reference.json"]
    ref = json.loads((copy / "network" / "network_reference.json").read_text())
    assert set(ref["files_sha256"]) == {"manifest.json", "nodes.csv", "edges.csv"} and ref["build"] == build
    # a recipient of the copy: no tables; the command runs only when asked, and must give the same files
    got = tmp_path / "got"
    shutil.copytree(copy, got)
    with pytest.raises(StudyError, match="stored by reference"):
        load(got)
    again = load(got, rebuild_network=True)
    assert again.network_record["reference"]["files_sha256"] == ref["files_sha256"]
    (got / "network" / "edges.csv").write_text((got / "network" / "edges.csv").read_text() + "\n")
    with pytest.raises(StudyError, match="differ from network_reference.json"):
        load(got)


def test_kinopt_and_tfopt_are_study_inputs(tmp_path):
    """[study] kinopt / tfopt name the tools' workbooks (or run bundles) in the folder; the run config gets them."""
    import shutil

    from phoskintime.networkmodel.run import api

    ex = api.write_example(tmp_path / "ex", n_starts=1, cores=1)
    exdir = ex if ex.is_dir() else ex.parent
    root = write_study(tmp_path / "s")
    shutil.copy(exdir / "data" / "kinopt_results.xlsx", root / "kinopt_results.xlsx")
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text().replace("[study]\n", '[study]\nkinopt = "kinopt_results.xlsx"\n', 1))
    st = load(root)
    assert st.record()["tools"] == {"kinopt": "kinopt_results.xlsx"}
    conf = materialize(st, tmp_path / "run")
    nm = tomllib.loads(conf.read_text())["networkmodel"]
    assert nm["kinopt"] == str(root / "kinopt_results.xlsx") and nm["tfopt"] == ""
    cfg.write_text(cfg.read_text().replace('kinopt = "kinopt_results.xlsx"', 'kinopt = "missing.xlsx"'))
    with pytest.raises(StudyError, match="kinopt"):
        load(root)


def test_a_bundle_of_a_network_by_reference_holds_no_edges(tmp_path):
    import re
    import sys

    from phoskintime.common.bundle import check_bundle
    from phoskintime.networkmodel.run.api import bundle_path
    from phoskintime.study import run

    root = write_study(tmp_path / "s")
    cfg = root / "config.toml"
    cfg.write_text(re.sub(r"(?m)^\[study\]\n", '[study]\nnetwork_storage = "reference"\n'
                          f'network_build = {json.dumps(sys.executable + " -c pass")}\n', cfg.read_text(), count=1))
    out = run(root, output_dir=tmp_path / "run", log=tmp_path / "run.log")
    bundle = bundle_path(out)
    assert check_bundle(bundle).ok
    with zipfile.ZipFile(bundle) as z:
        names = [n.split("/", 1)[1] for n in z.namelist()]
        man = json.loads(z.read(next(n for n in z.namelist() if n.endswith("/manifest.json"))))
    study_files = sorted(n for n in names if n.startswith("provenance/study/"))
    assert "provenance/study/folder/network/network_reference.json" in study_files
    assert "provenance/study/folder/network/manifest.json" in study_files
    assert not any(re.search(r"network/(edges|nodes)\.|inputs/(kinase_net|tf_net|tf_signs)\.csv", n)
                   for n in study_files), study_files
    # nor under provenance/inputs/ (ecosystem log conflict 4): the run's edge inputs are listed by sha256, not copied
    input_files = sorted(n for n in names if n.startswith("provenance/inputs/"))
    assert not any(re.search(r"(kinase_net|tf_net|tf_signs)\.csv$", n) for n in input_files), input_files
    edge = [e for e in man["inputs"] if re.search(r"(kinase_net|tf_net|tf_signs)\.csv$", e["name"])]
    assert edge and all(not e["copied"] and e["sha256"] for e in edge), edge
    assert any(w["code"] == "input_by_reference" for w in man["warnings"])
    assert man["study"]["network_storage"] == "reference"


def test_symbols_with_dash_underscore_or_blank_are_mapped_not_dropped(tmp_path):
    """Owner decision 2026-12-22: gene symbols are display only; NKX3-1 and the other symbols with '-', '_' or a blank
    go through ptmweave map unchanged and come back with canonical ids (before, they were left out as not ids)."""
    from phoskintime.study import map_ids

    odd = ("NKX3-1", "HLA_A", "ZNF 7")

    def more(df):
        x = df[df["gene"] == "GENEB"]
        return pd.concat([x.assign(gene=g) for g in odd], ignore_index=True)

    root, cmd = _symbol_study(tmp_path, more)
    rec = map_ids(root, command=cmd)
    ids = pd.read_csv(root / "ids.csv", dtype=str, keep_default_na=False)
    assert set(ids.loc[ids["input"].isin(odd), "status"]) == {"ok"}
    assert set(odd) <= set(ids["input"])
    st = load(root)
    assert not st.unmapped and st.record()["ids"]["unmapped"] == []
    prot = set(st.layers["protein"].rows["id"])
    assert {"Q99801", "P04439", "P17097"} <= prot
    assert dict(zip(st.layers["protein"].rows["id"], st.layers["protein"].rows["gene"]))["Q99801"] == "NKX3-1"
    assert rec is not None


def test_no_effect_parameters_are_removed_and_recorded(tmp_path):
    """V73 (2): a parameter with no structural effect (tf_scale without TF edges, c_k without kinases) is not in theta;
    it is held at its start value and listed in metadata.json and the bundle manifest (removed_parameters)."""
    from phoskintime.networkmodel.run.api import bundle_path
    from phoskintime.study import run

    root = write_study(tmp_path / "s", network=False)
    out = run(root, output_dir=tmp_path / "run", log=tmp_path / "run.log")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    removed = meta["removed_parameters"]
    assert {"c_k", "tf_scale"} <= set(removed), removed
    status = pd.read_csv(out / "parameter_status.csv")
    assert not status["group"].isin(["c_k", "tf_scale"]).any()
    with zipfile.ZipFile(bundle_path(out)) as z:
        man = json.loads(z.read(next(n for n in z.namelist() if n.endswith("/manifest.json"))))
    assert set(man["removed_parameters"]) == set(removed)


def test_a_network_without_tf_edges_gets_an_empty_sign_table(tmp_path):
    """tf_sign_source = "network" with no TF edge in the network: nothing to sign, no CollecTRI file asked for."""
    import dataclasses

    from phoskintime.networkmodel.data.io import read_collectri_signs
    from phoskintime.study.materialize import write_inputs

    s = load(write_study(tmp_path / "s"))
    s = dataclasses.replace(s, tf_edges=s.tf_edges.iloc[0:0]) if dataclasses.is_dataclass(s) else s
    if len(s.tf_edges):  # a Study that is not a dataclass: set the attribute
        s.tf_edges = s.tf_edges.iloc[0:0]
    out = write_inputs(s, tmp_path / "inputs")["files"]
    assert out["collectri"] and read_collectri_signs(out["collectri"]) == {}
