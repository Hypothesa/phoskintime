"""Every documented run setting reaches the code that uses it (round 4).

The first B5 pooling run used plain EM although ``empirical_bayes_acceleration = "squarem"`` was set: the
setting was parsed and recorded, but its reader looked in the wrong place of the record and silently took the
default. These tests pin both halves of that path for every option of ``phoskintime.networkmodel.run.options``:

- the round trip: a non-default value set in config.toml (and, separately, by its command-line flag) is what
  ``options.effective`` records and what ``options.from_run`` -- the reader of every analysis and rebuild -- returns;
- a reader exists: the key is used by engine code outside the option table (an option nothing reads is a setting
  that changes nothing).

What a setting then *does* is each feature's own tests (for the empirical-Bayes keys:
``tests/test_empirical_bayes_sbmlsim.py::test_the_runs_recorded_options_reach_the_loop``).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from phoskintime.networkmodel.run import options as O

PACKAGE = ROOT / "phoskintime"

#: values a path/str option is set to in the round trip (any non-default text; nothing is opened)
TEXT_VALUE = "round4_marker"
#: str options with a format of their own
FORMATTED = {"prescribed": "protein:EGFR"}
#: table options (TOML tables; name:value pairs on the command line)
TABLES = {"tf_data_drive_site": {"SMAD3": "S_423"}}


def _non_default(opt):
    """A valid value of ``opt`` other than its default, or None when the option has a single value."""
    if opt.kind == "choice":
        others = [c for c in opt.choices if c != opt.default]
        return others[0] if others else None
    if opt.kind == "bool":
        return not bool(opt.default)
    if opt.kind in ("float", "int"):
        base = float(opt.default)
        for v in (base * 2 if base else 1.0, base + 1, base / 2, (opt.low or 0) + 1, opt.high):
            if v is None or v == base:
                continue
            v = int(v) if opt.kind == "int" else float(v)
            if (opt.low is None or v >= opt.low) and (opt.high is None or v <= opt.high) and v != opt.default:
                return v
        return None
    if opt.key in FORMATTED:
        return FORMATTED[opt.key]
    if opt.key in TABLES:
        return TABLES[opt.key]
    if opt.kind in ("path", "str"):
        return TEXT_VALUE
    return None


def _toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return f'"{value}"'


#: the companion settings a value needs (check_combinations), set together with it in the round trip
COMPANIONS = {
    "kinopt_alpha_source": {"kinopt_run_dir": TEXT_VALUE},
    "weight_smoothing_kin_source": {"kinopt_run_dir": TEXT_VALUE},
}


def _combination_ok(key, value) -> bool:
    try:
        O.check_combinations({**{o.key: o.default for o in O.OPTIONS}, **COMPANIONS.get(key, {}), key: value})
        return True
    except O.OptionError:
        return False


CASES = [(o.key, _non_default(o)) for o in O.OPTIONS]


#: options with one allowed value (kept so that old runs' records still name it): nothing to set
SINGLE_VALUED = {"tf_orphan_policy"}


def test_every_option_has_a_value_to_try():
    assert {k for k, v in CASES if v is None} == SINGLE_VALUED


@pytest.mark.parametrize("key,value", [c for c in CASES if c[1] is not None], ids=[c[0] for c in CASES if c[1] is not None])
def test_a_set_value_is_recorded_and_read_back(key, value):
    """config value -> parse_config -> the run's record (effective) -> from_run: unchanged at every step."""
    from types import SimpleNamespace

    opt = O.BY_KEY[key]
    parsed = {o.key: O.coerce(o, None) for o in O.OPTIONS}
    parsed.update(COMPANIONS.get(key, {}))
    parsed[key] = O.coerce(opt, value)
    assert parsed[key] == value
    if key in GUARDS:  # its only other value is refused, by design (test_every_option_has_a_reader_outside_the_table)
        assert not _combination_ok(key, value)
        return
    if not _combination_ok(key, value):
        pytest.skip(f"{key} = {value!r} needs a companion setting (check_combinations)")
    recorded = O.effective(SimpleNamespace(**parsed))
    assert recorded[key] == value, f"{key}: set {value!r}, recorded {recorded[key]!r}"
    back = O.from_run({"options": recorded})
    assert back[key] == value, f"{key}: recorded {value!r}, read back {back[key]!r} (the B5 bug class)"


@pytest.mark.parametrize("key,value", [c for c in CASES if c[1] is not None], ids=[c[0] for c in CASES if c[1] is not None])
def test_a_flag_value_is_parsed_into_the_record(key, value):
    """The command-line flag of every option sets the recorded value (the runner's own parser)."""
    import argparse

    opt = O.BY_KEY[key]
    parser = argparse.ArgumentParser()
    O.add_arguments(parser, {o.key: o.default for o in O.OPTIONS})
    raw = (("true" if value else "false") if opt.kind == "bool"
           else ",".join(f"{k}:{v}" for k, v in value.items()) if opt.kind == "table" else str(value))
    args = parser.parse_args([opt.flag, raw])
    assert O.coerce(opt, getattr(args, key)) == value
    assert O.from_run({"options": O.effective(args)})[key] == O.coerce(opt, value)


def _engine_sources() -> str:
    """The package's code without the option table (where every key is declared)."""
    skip = {PACKAGE / "networkmodel" / "run" / "options.py"}
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(PACKAGE.rglob("*.py")) if p not in skip)


@pytest.fixture(scope="module")
def engine_text():
    return _engine_sources()


#: options whose reader lives in the option module itself, with the engine code that calls it
READ_THROUGH = {
    "noise_delta_protein": ("noise_delta(", "networkmodel/fit/posterior_objective.py"),
    "noise_delta_mrna": ("noise_delta(", "networkmodel/fit/posterior_objective.py"),
    "noise_delta_phospho": ("noise_delta(", "networkmodel/fit/posterior_objective.py"),
}
#: options whose only non-default value is refused (the setting is a guard: setting it stops the run with a reason)
GUARDS = {"weight_smoothing_tf_source"}


@pytest.mark.parametrize("key", [o.key for o in O.OPTIONS])
def test_every_option_has_a_reader_outside_the_table(key, engine_text):
    """A use of the key in engine code: quoted (``["key"]``, ``get("key")``, ``_opt(args, "key")``, a key tuple)
    or as an attribute (``args.key``)."""
    if key in READ_THROUGH:
        call, module = READ_THROUGH[key]
        assert call in (PACKAGE / module).read_text(encoding="utf-8"), f"{key}: {module} no longer calls {call}"
        return
    if key in GUARDS:
        value = _non_default(O.BY_KEY[key])
        assert not _combination_ok(key, value), f"{key} = {value!r} is no longer refused: give it a reader"
        return
    pattern = re.compile(rf"""(["']{key}["']|\.{key}\b)""")
    assert pattern.search(engine_text), f"{key}: documented, but no engine code reads it"
