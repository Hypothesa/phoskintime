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
    for key in ("provenance",):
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
