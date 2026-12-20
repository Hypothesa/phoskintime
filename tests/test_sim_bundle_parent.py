"""sim.bundle._parent: the run bundle a model was read from, for absolute and relative model paths."""
import json
import os

from phoskintime.networkmodel.sim import bundle as B


def _layout(tmp_path):
    root = tmp_path / "bundle"
    (root / "network" / "model").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"bundle_id": "b-1", "bundle_schema": "1.3"}))
    xml = root / "network" / "model" / "model.xml"
    xml.write_text("<sbml/>")
    return root, xml


def test_an_absolute_model_path_finds_its_bundle(tmp_path):
    _, xml = _layout(tmp_path)
    assert B._parent(str(xml)) != {}


def test_a_relative_model_path_finds_the_same_bundle(tmp_path):
    root, xml = _layout(tmp_path)
    here = os.getcwd()
    try:
        os.chdir(root / "network")
        assert B._parent("model/model.xml") == B._parent(str(xml))
    finally:
        os.chdir(here)


def test_a_relative_model_path_without_a_bundle_is_none(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "model.xml").write_text("<sbml/>")
    here = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert B._parent("model/model.xml") == {}
    finally:
        os.chdir(here)
