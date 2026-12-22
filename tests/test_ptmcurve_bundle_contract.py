"""The ptmcurve bundle and ptmweave id contract (docs/ecosystem/CONTRACTS.md), tested on files the real tools wrote:
a format 2 bundle of ptmcurve 0.4.0, a format 3 bundle of ptmcurve 0.5.0 and ``ptmweave map --key site_id`` output of
ptmweave 0.2.1 (tests/fixtures/ptmcurve_bundles/README.md). Neither tool is imported or run here."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.study import mapping, sources

FIX = Path(__file__).parent / "fixtures" / "ptmcurve_bundles"
IDS = {"S0": "Q9ZZA1-S-3-phospho", "S1": "Q9ZZA1-T-4-phospho", "S2": "Q9ZZA1-S-8-phospho",
       "S3": "Q9ZZB2-S-3-phospho", "S4": "Q9ZZB2-S-8-phospho"}
KEY = ["id", "condition", "replicate", "time"]


def _copy(tmp_path, name, ids_csv=False):
    b = tmp_path / name
    shutil.copytree(FIX / name, b)
    if ids_csv:
        shutil.copy(FIX / "ids_ptmweave_v021.csv", b / "ids.csv")
    return b


def test_format_3_joins_on_ptm_id_and_lists_the_site_without_one():
    unmapped = []
    out, decl, rec = sources.read_ptmcurve(FIX / "format3_v050", site=True, unmapped=unmapped)
    assert rec["format_version"] == 3 and rec["package_version"] == "0.5.0" and rec["ids_from"] == "ptm_id"
    assert sorted(out["id"].unique()) == sorted(IDS.values())
    assert set(out["protein"]) == {"Q9ZZA1", "Q9ZZB2"} and decl["time_unit"] == "min"
    assert rec["site_ids_without_id"] == ["S5"] and rec["rows_without_id"] == 16 == len(unmapped)
    assert {u["entity"] for u in unmapped} == {"S5"} and "residue_mismatch 1" in unmapped[0]["reason"]


def test_format_2_has_no_ptm_id_so_its_site_ids_must_be_canonical_or_mapped(tmp_path):
    with pytest.raises(sources.SourceError, match="format 2 bundle has no ptm_id: put ids.csv"):
        sources.read_ptmcurve(FIX / "format2_v040", site=True)


def test_format_2_with_ptmweave_ids_reads_as_format_3(tmp_path):
    """ids.csv = ptmweave 0.2.1 map --key site_id: the same ids, rows and values as the 0.5.0 bundle of that input."""
    unmapped = []
    two, _, rec = sources.read_ptmcurve(_copy(tmp_path, "format2_v040", ids_csv=True), site=True, unmapped=unmapped)
    three, _, _ = sources.read_ptmcurve(FIX / "format3_v050", site=True)
    assert rec["format_version"] == 2 and rec["ids_from"] == "ids.csv"
    assert {u["status"] for u in unmapped} == {"residue_mismatch"} and {u["entity"] for u in unmapped} == {"S5"}
    a, b = (d.sort_values(KEY).reset_index(drop=True)[KEY + ["value"]] for d in (two, three))
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("edit, message", [
    (lambda t: t.assign(status=t["status"].replace("residue_mismatch", "mapped_from_isoform")), "contract change"),
    (lambda t: t.iloc[1:], "1 missing"),
    (lambda t: pd.concat([t, t.iloc[:1]]), "1 repeated"),
    (lambda t: t.drop(columns="site_id"), "map --key site_id"),
])
def test_a_bad_ids_csv_is_refused(tmp_path, edit, message):
    b = _copy(tmp_path, "format2_v040", ids_csv=True)
    edit(pd.read_csv(b / "ids.csv", dtype=str, keep_default_na=False)).to_csv(b / "ids.csv", index=False)
    with pytest.raises(sources.SourceError, match=message):
        sources.read_ptmcurve(b, site=True)


def test_two_site_ids_with_one_ptm_id_are_an_error(tmp_path):
    b = _copy(tmp_path, "format3_v050")
    obs = pd.read_csv(b / "observations.csv", dtype=str, keep_default_na=False)
    obs.loc[obs["site_id"] == "S1", "ptm_id"] = IDS["S0"]
    obs.to_csv(b / "observations.csv", index=False)
    with pytest.raises(sources.SourceError, match="share ptm_id 'Q9ZZA1-S-3-phospho'"):
        sources.read_ptmcurve(b, site=True)


@pytest.mark.parametrize("fmt", [1, 4, None])
def test_an_unknown_bundle_format_is_refused(tmp_path, fmt):
    b = _copy(tmp_path, "format3_v050")
    meta = json.loads((b / "metadata.json").read_text(encoding="utf-8"))
    meta["format_version"] = fmt
    (b / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(sources.SourceError, match="reads ptmcurve bundle formats 2, 3"):
        sources.read_ptmcurve(b, site=True)


def test_ptmweave_statuses_are_the_contract():
    """ptmweave 0.2.1 ``idmap.STATUSES``; a new one (an isoform status, say) is refused until it is added."""
    assert mapping.STATUSES == ("ok", "unknown", "isoform", "ambiguous_gene", "residue_mismatch")
    t = pd.read_csv(FIX / "ids_ptmweave_v021.csv", dtype=str, keep_default_na=False)
    mapping.check_statuses(t["status"], "fixture")
    with pytest.raises(mapping.MappingError, match="'mapped_from_isoform' is not part of the id contract"):
        mapping.check_statuses(["ok", "mapped_from_isoform"], "ids.csv")


def test_study_ids_csv_from_map_with_a_key_column_is_read(tmp_path):
    """``ptmweave map --key`` (0.2.1) puts the key first; study.mapping reads the table either way."""
    ent = [("", "KINA", "S", "3", "phospho"), ("", "SUBB", "S", "8", "phospho")]
    mapping.write_input(tmp_path, ent)
    t = pd.read_csv(FIX / "ids_ptmweave_v021.csv", dtype=str, keep_default_na=False)
    t = t[t["site_id"].isin(["S0", "S4"])].assign(input_row=["1", "2"]).rename(columns={"site_id": "row_key"})
    t.to_csv(tmp_path / mapping.IDS, index=False)
    got = mapping.read(tmp_path, ent)
    assert {k: v["id"] for k, v in got.items()} == {ent[0]: IDS["S0"], ent[1]: IDS["S4"]}
    t.assign(status="mapped_from_isoform").to_csv(tmp_path / mapping.IDS, index=False)
    with pytest.raises(mapping.MappingError, match="contract change"):
        mapping.read(tmp_path, ent)


def test_per_series_reference_times_are_looked_up_by_the_canonical_id(tmp_path):
    """contrasts.csv keys its ref_time by site_id (here S0..S5, not canonical); the conversion by canonical id. Series
    with different reference times kept every series only after the keys were mapped (ECOSYSTEM_LOG conflict 1)."""
    from phoskintime.study import convert

    b = _copy(tmp_path, "format3_v050")
    con = pd.read_csv(b / "contrasts.csv", dtype=str, keep_default_na=False)
    con.loc[con["site_id"] == "S1", "ref_time"] = "5.0"
    con.to_csv(b / "contrasts.csv", index=False)
    out, decl, _ = sources.read_ptmcurve(b, site=True)
    assert isinstance(decl["baseline"], dict) and set(k[0] for k in decl["baseline"]) == set(IDS.values())
    assert decl["baseline"][(IDS["S1"], "ctrl")] == 5.0 and decl["baseline"][(IDS["S0"], "ctrl")] == 0.0
    fc, rec = convert.apply(out, {**decl, "declared_by": "bundle"}, "bundle")
    assert set(fc["id"]) == set(IDS.values()) and not rec["series_without_baseline"]
    s1 = fc[fc["id"] == IDS["S1"]]
    assert np.allclose(s1.loc[s1["time"] == 5.0, "value"], 1.0)


def test_two_site_ids_of_one_id_with_different_reference_times_are_an_error():
    with pytest.raises(sources.SourceError, match="different ref_time"):
        sources._reference_by_id({("a", "c"): 0.0, ("b", "c"): 5.0}, {"a": "P1", "b": "P1"}, "bundle")


@pytest.mark.parametrize("text, iso", [
    ("P04637-1 S15 phospho", "P04637-1"), ("P04637-2 S15 phospho", "P04637-2"), ("P04637 S15 phospho", None),
    ("KINA S3 phospho", None), ("sp|P04637-1|P53_HUMAN S15 phospho", "P04637-1"),
    ("A0A024R161-1|DNJC5_HUMAN S10 phospho", "A0A024R161-1"), ("P04637-S-15-phospho", None), ("", None),
])
def test_numbered_isoform(text, iso):
    assert sources.numbered_isoform(text) == iso


def test_a_site_on_acc_1_is_unresolved_even_when_ptmweave_says_ok(tmp_path):
    """Owner decision 2026-12-22 (ECOSYSTEM_LOG conflict 2, option a): format 2 + ids.csv reads as format 3 also for
    ACC-1 sites: ptmcurve 0.5.0 leaves their ptm_id empty, so PhosKinTime leaves them unresolved."""
    b = _copy(tmp_path, "format2_v040", ids_csv=True)
    t = pd.read_csv(b / "ids.csv", dtype=str, keep_default_na=False)
    t.loc[t["site_id"] == "S0", "input"] = "Q9ZZA1-1 S3 phospho"
    t.to_csv(b / "ids.csv", index=False)
    unmapped = []
    out, _, rec = sources.read_ptmcurve(b, site=True, unmapped=unmapped)
    assert IDS["S0"] not in set(out["id"]) and "S0" in rec["site_ids_without_id"]
    assert {u["status"] for u in unmapped if u["entity"] == "S0"} == {"isoform"}
    t.drop(columns="input").to_csv(b / "ids.csv", index=False)
    with pytest.raises(sources.SourceError, match="lacks the column input"):
        sources.read_ptmcurve(b, site=True)


def test_ptmweave_0_3_0_isoform_status_leaves_the_site_out_with_its_reason(tmp_path):
    """ids.csv = ptmweave 0.3.0 map --key site_id of entities_isoform.csv (S0 on Q9ZZA1-1): 0.3.0 answers `isoform`
    for an ACC-1 site; the site is listed as missing with ptmweave's status and reason, the other ids are as before."""
    b = _copy(tmp_path, "format2_v040")
    shutil.copy(FIX / "ids_ptmweave_v030_isoform.csv", b / "ids.csv")
    unmapped = []
    out, _, rec = sources.read_ptmcurve(b, site=True, unmapped=unmapped)
    assert set(out["id"]) == {IDS[s] for s in ("S1", "S2", "S3", "S4")}
    by = {(u["entity"], u["status"]) for u in unmapped}
    assert by == {("S0", "isoform"), ("S5", "residue_mismatch")}
    assert all("Q9ZZA1-1" in u["reason"] for u in unmapped if u["entity"] == "S0")
