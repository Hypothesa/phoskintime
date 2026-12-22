"""A run that recorded an earlier shipped family file (v0.7.x, or the skeleton-preset file of v0.7.2) rebuilds from the
current file (with the basal-rate group k_basal, N32)
(fit.problem.SHIPPED_FILE_SHA256; the two compile to the same model, tests/test_skeleton_equivalence.py)."""
import hashlib
import shutil
from pathlib import Path

import pytest

from phoskintime.networkmodel.fit import problem as pm

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_new_hashes_are_the_shipped_files():
    # every earlier file (v0.7.x, the skeleton-preset files of v0.7.2) maps to the current one (N32: k_basal added)
    # round 4: and the two activator_repressor examples (they declare [mechanism] initial_condition_policy)
    assert sorted(set(pm.SHIPPED_FILE_SHA256.values())) == sorted(
        [_sha(ROOT / "models" / f"{f}.toml") for f in FAMILIES]
        + [_sha(ROOT / "models" / "examples" / f"{f}.toml") for f in EXAMPLES]
        # V73 (3): the priors files without c_k's waiver
        + [_sha(ROOT / "configs" / f"priors_{f}.toml") for f in ("lognormal", "likelihood")])


def test_the_table_is_the_changelogs():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for old, new in pm.SHIPPED_FILE_SHA256.items():
        assert f"`{old}` | `{new}`" in text


EXAMPLES = ("activator_repressor", "activator_repressor_n2", "fitted_mrna_start")


@pytest.mark.parametrize("name", EXAMPLES)
def test_a_run_with_the_old_example_rebuilds_from_the_new_one(name, tmp_path):
    path = ROOT / "models" / "examples" / f"{name}.toml"
    old = next(o for o, n in pm.SHIPPED_FILE_SHA256.items() if n == _sha(path))
    shutil.copy(path, tmp_path / "mechanism.toml")
    spec = {"inputs": {"mechanism": {"path": "mechanism.toml", "sha256": old}}}
    assert pm.verify_files(spec, tmp_path)["mechanism"] == tmp_path / "mechanism.toml"


def _spec(run: Path, family: str, recorded: str) -> dict:
    shutil.copy(ROOT / "models" / f"{family}.toml", run / "mechanism.toml")
    return {"inputs": {"mechanism": {"path": "mechanism.toml", "sha256": recorded}}}


@pytest.mark.parametrize("family", FAMILIES)
def test_a_run_that_recorded_the_old_file_rebuilds_from_the_new_one(family, tmp_path):
    new = _sha(ROOT / "models" / f"{family}.toml")
    old = next(o for o, n in pm.SHIPPED_FILE_SHA256.items() if n == new)
    assert pm.verify_files(_spec(tmp_path, family, old), tmp_path)["mechanism"] == tmp_path / "mechanism.toml"


def test_any_other_change_is_still_refused(tmp_path):
    old = next(iter(pm.SHIPPED_FILE_SHA256))
    spec = _spec(tmp_path, "distributive", old)
    (tmp_path / "mechanism.toml").write_text((tmp_path / "mechanism.toml").read_text() + "\n# edited\n")
    with pytest.raises(pm.ModelSpecError, match="changed"):
        pm.verify_files(spec, tmp_path)


def test_the_mapping_is_for_the_mechanism_input_only(tmp_path):
    old, _ = next(iter(pm.SHIPPED_FILE_SHA256.items()))
    shutil.copy(ROOT / "models" / "distributive.toml", tmp_path / "ms.csv")
    spec = {"inputs": {"ms": {"path": "ms.csv", "sha256": old}}}
    with pytest.raises(pm.ModelSpecError, match="changed"):
        pm.verify_files(spec, tmp_path)
