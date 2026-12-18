"""T1.1 review M1: readers of raw θ from a run folder use the run's own coordinate, never the current config."""
import json

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _reset():
    import phoskintime.networkmodel.model.parameterisation as P

    yield P
    P.set_mode("softplus")


@pytest.mark.parametrize("recorded, expect", [("log", "log"), ("softplus", "softplus"), (None, "softplus")])
def test_set_mode_from_run(tmp_path, _reset, recorded, expect):
    P = _reset
    eff = {} if recorded is None else {"parameterisation": recorded}
    (tmp_path / "metadata.json").write_text(json.dumps({"effective_settings": eff}))
    P.set_mode("log" if expect == "softplus" else "softplus")  # the opposite of what the run says
    assert P.set_mode_from_run(tmp_path) == expect and P.get_mode() == expect


