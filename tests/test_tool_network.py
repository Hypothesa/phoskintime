"""A KinOpt or TFOpt result fitted on another network is refused (owner decision 2026-12-22; study.tool_network).

The tools' record (KinOpt a80b965, TFOpt 00ef0ae, bundle contract 1.1): ``network_provenance.edges_sha256`` = the
sha256 of the bytes of the network's edges.parquet (else edges.csv), ``edges_file`` its name; a workbook carries
``network_edges_sha256`` (and ``network_edges_file``) in its Metadata sheet. Invented files only."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from phoskintime.study import StudyError, load
from phoskintime.study import tool_network as T
from tests.study_synthetic import write_study


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _bundle(path: Path, prov: dict | None) -> Path:
    """A minimal tool bundle: <root>/manifest.json with network_provenance (None: contract 1.0, no record)."""
    man = {"bundle_schema": "1.1" if prov else "1.0", **({"network_provenance": prov} if prov else {})}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("run/manifest.json", json.dumps(man))
    return path


def _workbook(path: Path, meta: dict) -> Path:
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame({"a": [1]}).to_excel(xw, sheet_name="Alpha Values", index=False)
        pd.DataFrame(list(meta.items()), columns=["key", "value"]).to_excel(xw, sheet_name="Metadata", index=False)
    return path


def _study(tmp_path, tool: str, result: Path, allow: str = "") -> Path:
    root = write_study(tmp_path / "s")
    dest = root / result.name
    dest.write_bytes(result.read_bytes())
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text().replace("[study]\n", f'[study]\n{tool} = "{dest.name}"\n{allow}', 1))
    return root


def test_a_bundle_fitted_on_the_studys_network_is_used(tmp_path):
    root = write_study(tmp_path / "probe")
    sha = _sha(root / "network" / "edges.parquet")
    b = _bundle(tmp_path / "run.kinopt.zip", {"edges_sha256": sha, "edges_file": "edges.parquet"})
    st = load(_study(tmp_path, "kinopt", b))
    rec = st.record()["tool_networks"]["kinopt"]
    assert rec["status"] == "match" and rec["study_edges_file"] == "edges.parquet" and rec["study_edges_sha256"] == sha
    assert not any("network_" in w for w in st.warnings)


def test_a_bundle_fitted_on_another_network_is_refused_and_named(tmp_path):
    b = _bundle(tmp_path / "run.tfopt.zip", {"edges_sha256": "0" * 64, "edges_file": "edges.parquet"})
    with pytest.raises(StudyError, match=r"tfopt result run\.tfopt\.zip was fitted on another network.*"
                                         r"allow_network_mismatch"):
        load(_study(tmp_path, "tfopt", b))


def test_the_override_uses_it_and_records_it(tmp_path):
    b = _bundle(tmp_path / "run.kinopt.zip", {"edges_sha256": "0" * 64, "edges_file": "edges.parquet"})
    root = _study(tmp_path, "kinopt", b, allow="allow_network_mismatch = true\n")
    st = load(root)
    assert st.record()["tool_networks"]["kinopt"]["status"] == "mismatch_allowed"
    assert any(w.startswith("network_mismatch_allowed:") for w in st.record()["warnings"])
    # the same through the argument (study run --allow-network-mismatch), the config key left out
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text().replace("allow_network_mismatch = true\n", ""))
    with pytest.raises(StudyError, match="another network"):
        load(root)
    assert load(root, allow_network_mismatch=True).tool_networks["kinopt"]["status"] == "mismatch_allowed"


def test_the_override_must_be_a_boolean(tmp_path):
    b = _bundle(tmp_path / "run.kinopt.zip", None)
    with pytest.raises(StudyError, match="allow_network_mismatch = 'yes': true or false"):
        load(_study(tmp_path, "kinopt", b, allow='allow_network_mismatch = "yes"\n'))


def test_a_workbook_is_compared_by_its_metadata_sheet(tmp_path):
    root = write_study(tmp_path / "probe")
    good = _workbook(tmp_path / "kinopt_results.xlsx", {"network_edges_sha256": _sha(root / "network" / "edges.parquet")})
    assert load(_study(tmp_path / "a", "kinopt", good)).tool_networks["kinopt"]["status"] == "match"
    bad = _workbook(tmp_path / "b.xlsx", {"network_edges_sha256": "f" * 64})
    with pytest.raises(StudyError, match="another network"):
        load(_study(tmp_path / "b", "kinopt", bad))


def test_a_result_without_a_record_is_used_with_a_warning(tmp_path):
    st = load(_study(tmp_path, "kinopt", _bundle(tmp_path / "old.kinopt.zip", None)))
    assert st.tool_networks["kinopt"] == {"status": "not_compared"}
    assert any(w.startswith("network_not_compared:") for w in st.warnings)


def test_a_record_that_is_not_a_sha256_is_an_error(tmp_path):
    b = _bundle(tmp_path / "run.kinopt.zip", {"edges_sha256": "abc", "edges_file": "edges.parquet"})
    with pytest.raises(StudyError, match="not a sha256"):
        load(_study(tmp_path, "kinopt", b))
    b = _bundle(tmp_path / "run2.kinopt.zip", {"edges_sha256": "0" * 64, "edges_file": "nodes.parquet"})
    with pytest.raises(StudyError, match="not an edge table"):
        load(_study(tmp_path / "x", "kinopt", b))


def test_by_reference_the_sha256_of_network_reference_json_is_compared(tmp_path):
    """A network stored by reference: the study's side is network_record.reference.files_sha256, which _network
    takes from network_reference.json (the folder's files must match it)."""
    files = {"manifest.json": "1" * 64, "edges.csv": "2" * 64, "nodes.csv": "3" * 64}
    rec = {"label": "network", "storage": "reference", "reference": {"files_sha256": files}}
    b = _bundle(tmp_path / "run.kinopt.zip", {"edges_sha256": "2" * 64, "edges_file": "edges.csv"})
    out, warns = T.check({"kinopt": b}, rec)
    assert out["kinopt"]["status"] == "match" and out["kinopt"]["study_edges_file"] == "edges.csv" and not warns
    # without edges_file (an older workbook): the tools' rule, edges.parquet if present else edges.csv
    w = _workbook(tmp_path / "w.xlsx", {"network_edges_sha256": "2" * 64})
    assert T.check({"tfopt": w}, rec)[0]["tfopt"]["study_edges_file"] == "edges.csv"
    # the tool read edges.parquet, the study's network has only edges.csv: another network
    b2 = _bundle(tmp_path / "p.kinopt.zip", {"edges_sha256": "2" * 64, "edges_file": "edges.parquet"})
    with pytest.raises(T.NetworkMismatch, match="not in the network folder"):
        T.check({"kinopt": b2}, rec)


def test_a_study_without_a_network_has_nothing_to_compare(tmp_path):
    b = _bundle(tmp_path / "run.kinopt.zip", {"edges_sha256": "0" * 64, "edges_file": "edges.parquet"})
    out, warns = T.check({"kinopt": b, "kinopt_run_dir": tmp_path}, {"label": "no network"})
    assert out == {"kinopt": {"status": "no_network", "edges_sha256": "0" * 64, "edges_file": "edges.parquet"}}
    assert not warns


def test_the_run_bundle_warns_of_an_allowed_mismatch_and_of_a_result_not_compared(tmp_path):
    """build.py adds these to the bundle manifest's warnings from the run's study/study.json; a match adds none."""
    b = _bundle(tmp_path / "run.kinopt.zip", {"edges_sha256": "0" * 64, "edges_file": "edges.parquet"})
    rec = load(_study(tmp_path, "kinopt", b, allow="allow_network_mismatch = true\n"),
               ).record()
    rec["tool_networks"]["tfopt"] = {"status": "not_compared"}
    rec["tool_networks"]["other"] = {"status": "match"}
    codes = [w["code"] for w in T.bundle_warnings(json.loads(json.dumps(rec, default=str)))]
    assert codes == ["network_mismatch_allowed", "network_not_compared"]


def _full_bundle(path: Path, edges: bytes, *, recorded: str | None = None, tamper: bool = False,
                 unlisted: bool = False) -> Path:
    """A tool bundle with provenance/network/edges.parquet and a manifest files list (path, sha256)."""
    members = {"tables/edge_weights.parquet": b"t", "provenance/network/edges.parquet": edges}
    prov = {"edges_sha256": recorded or hashlib.sha256(edges).hexdigest(), "edges_file": "edges.parquet"}
    man = {"bundle_schema": "1.1", "network_provenance": prov,
           "files": [{"path": k, "sha256": hashlib.sha256(v).hexdigest()} for k, v in members.items()]}
    if tamper:
        members["provenance/network/edges.parquet"] = edges + b"x"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("run/manifest.json", json.dumps(man))
        for k, v in members.items():
            z.writestr(f"run/{k}", v)
        if unlisted:
            z.writestr("run/provenance/network/nodes.parquet", b"n")
    return path


def test_a_bundle_whose_enclosed_network_was_changed_is_refused(tmp_path):
    """KinOpt's end-to-end test (2026-12-22): an altered provenance/network/edges.parquet, the manifest untouched, was
    accepted, because the run verifies only the tables it reads. Every listed member is now checked."""
    root = write_study(tmp_path / "probe")
    edges = (root / "network" / "edges.parquet").read_bytes()
    ok = _full_bundle(tmp_path / "ok.kinopt.zip", edges)
    assert load(_study(tmp_path / "a", "kinopt", ok)).tool_networks["kinopt"]["status"] == "match"
    bad = _full_bundle(tmp_path / "bad.kinopt.zip", edges, tamper=True)
    with pytest.raises(StudyError, match=r"member provenance/network/edges\.parquet has sha256 .* changed after"):
        load(_study(tmp_path / "b", "kinopt", bad))
    # the manifest's own files agree, but the enclosed network is not the one network_provenance names
    odd = _full_bundle(tmp_path / "odd.kinopt.zip", edges, recorded=hashlib.sha256(b"other").hexdigest())
    with pytest.raises(StudyError, match="inconsistent"):
        load(_study(tmp_path / "c", "kinopt", odd))
    loose = _full_bundle(tmp_path / "loose.kinopt.zip", edges, unlisted=True)
    with pytest.raises(StudyError, match="not in its manifest's files"):
        load(_study(tmp_path / "d", "kinopt", loose))
