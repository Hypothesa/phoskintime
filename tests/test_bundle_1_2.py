"""Bundle schema 1.2: what it adds for the project kit and the viewer, and that it adds only that.

Each addition is optional: a 1.2 bundle that uses none of them must check as a 1.1 bundle apart from its version.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from phoskintime.common.bundle import check_bundle, make_bundle  # noqa: E402
from phoskintime.common.bundle.synthetic import write_synthetic_run  # noqa: E402

COMMIT = "a" * 40


@pytest.fixture()
def run(tmp_path):
    return write_synthetic_run(tmp_path / "run", git_commit=COMMIT)


def _meta(run: Path) -> dict:
    return json.loads((run / "metadata.json").read_text())


def _set_meta(run: Path, **fields) -> None:
    meta = _meta(run)
    meta.update(fields)
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))


def _manifest(bundle: Path) -> dict:
    return json.loads((bundle / "manifest.json").read_text())


def test_a_bundle_without_the_new_options_is_a_1_1_bundle(run, tmp_path):
    out = make_bundle(run, tmp_path / "b.pkt")
    m = _manifest(out)
    assert m["bundle_schema"] == "1.2"
    assert check_bundle(out).ok, check_bundle(out).errors
    for key in ("provenance", "portable_paths"):
        assert key not in m, f"{key} written although the run did not ask for it"
    m["bundle_schema"] = "1.1"
    (out / "manifest.json").write_text(json.dumps(m))
    assert check_bundle(out).ok, check_bundle(out).errors


# -------------------------------------------------------------------------------- provenance (item 2)

def test_the_provenance_table_is_copied_unchanged(run, tmp_path):
    study = {"study_key": "chronos-0042", "source": "ChronosPTM", "study_id": "CPTM-42",
             "url": "https://example.invalid/study/42", "records_sha256": "b" * 64, "licence": "CC-BY-4.0",
             "attribution": "Doe et al. 2026", "nested": {"kept": [1, 2.5, "as is"]}}
    _set_meta(run, provenance=study)
    out = make_bundle(run, tmp_path / "b.pkt")
    assert _manifest(out)["provenance"] == study
    assert check_bundle(out).ok, check_bundle(out).errors


def test_the_run_reads_the_provenance_table_of_its_config(tmp_path):
    from phoskintime.networkmodel.run.runner import config_provenance

    conf = tmp_path / "config.toml"
    conf.write_text('[networkmodel]\nseed = 1\n\n[provenance]\nstudy_key = "s1"\nrecords_sha256 = "abc"\n'
                    '[provenance.source]\nname = "ChronosPTM"\n')
    assert config_provenance(conf) == {"study_key": "s1", "records_sha256": "abc", "source": {"name": "ChronosPTM"}}
    bare = tmp_path / "bare.toml"
    bare.write_text("[networkmodel]\nseed = 1\n")
    assert config_provenance(bare) is None
    assert config_provenance(tmp_path / "missing.toml") is None
    odd = tmp_path / "odd.toml"
    odd.write_text('provenance = "not a table"\n')
    assert config_provenance(odd) is None


# -------------------------------------------------------------------------------- portable paths (item 3)

def _texts(bundle: Path) -> str:
    return "\n".join(p.read_text(errors="ignore") for p in bundle.rglob("*")
                     if p.is_file() and p.suffix in (".json", ".yaml", ".txt", ".log", ".csv", ".xml"))


def _project_run(tmp_path):
    """A run in a project folder, as a kit writes it: config.toml and data beside it, the run under results/."""
    project = tmp_path / "project"
    run = write_synthetic_run(project / "results" / "run1", git_commit=COMMIT)
    (project / "config.toml").write_text("[networkmodel]\n")
    meta = _meta(run)
    meta.update(resolved_config_path=str(project / "config.toml"), output_directory=str(run),
                supplied_config_path=str(project / "config.toml"))
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))
    (run / "config_resolved.yaml").write_text(f"networkmodel:\n  output_dir: {run}\n  ms: {project}/data/ms.csv\n")
    return project, run


def test_portable_paths_leave_no_folder_name_of_the_machine(tmp_path):
    project, run = _project_run(tmp_path)
    plain = make_bundle(run, tmp_path / "plain.pkt")
    assert str(project) in _texts(plain), "the default bundle keeps the recorded (absolute) paths"

    out = make_bundle(run, tmp_path / "portable.pkt", portable=True)
    text = _texts(out)
    assert str(tmp_path) not in text and str(Path.home()) not in text
    m = _manifest(out)
    assert m["portable_paths"] is True
    meta = json.loads((out / "provenance" / "metadata.json").read_text())
    assert meta["resolved_config_path"] == "config.toml"
    assert meta["output_directory"] == "results/run1"
    assert meta["inputs"][0]["resolved_path"] == "results/run1/inputs/synthetic_ms.csv"
    assert "ms: data/ms.csv" in (out / "provenance" / "config_resolved.yaml").read_text()
    # the inputs are still found and copied: the run folder itself is not rewritten
    assert m["inputs"][0]["copied"] is True
    assert not m["inputs"][0]["source_path"].startswith("/")
    import hashlib
    assert m["config_sha256"] == hashlib.sha256((out / "provenance" / "config_resolved.yaml").read_bytes()).hexdigest()
    assert check_bundle(out).ok, check_bundle(out).errors
    assert check_bundle(plain).ok, check_bundle(plain).errors


def test_the_run_option_decides_when_the_caller_does_not(tmp_path):
    project, run = _project_run(tmp_path)
    meta = _meta(run)
    meta["effective_settings"]["options"]["portable_paths"] = True
    (run / "metadata.json").write_text(json.dumps(meta))
    assert _manifest(make_bundle(run, tmp_path / "b.pkt")).get("portable_paths") is True
    assert "portable_paths" not in _manifest(make_bundle(run, tmp_path / "c.pkt", portable=False))


def test_the_code_folder_is_named_by_package_and_version(tmp_path):
    from phoskintime.common.bundle.build import portable_roots, portable_text

    meta = {"code": {"code_root": "/opt/src/phoskintime"}, "package_version": "0.7.1",
            "resolved_config_path": "/work/study/config.toml"}
    roots = portable_roots(meta, Path("/work/study/results/r1"))
    assert portable_text("/opt/src/phoskintime/phoskintime/x.py", roots) == "phoskintime==0.7.1/phoskintime/x.py"
    assert portable_text("/work/study/data/ms.csv and /work/study", roots) == "data/ms.csv and ."
    # a config inside the checkout reads its relative paths from the code root, so that is the project folder
    inside = portable_roots({**meta, "resolved_config_path": "/opt/src/phoskintime/configs/config.toml"},
                            Path("/opt/src/phoskintime/results_x"))
    assert portable_text("/opt/src/phoskintime/data/input1.csv", inside) == "data/input1.csv"
