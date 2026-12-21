"""Models built from several threads leave the process's locale as it was.

libSBML's writer and roadrunner's constructor set the C locale and restore it. Built in parallel (the thread pool of
``uncertainty.sensitivity``), each could restore the other's "C": the process then decoded every subprocess output as
ASCII (``UnicodeDecodeError`` in later tests) and glibc could abort. ``sim.simulate_sbml`` builds under one lock.
"""
from __future__ import annotations

import locale
from concurrent.futures import ThreadPoolExecutor

import pytest


@pytest.fixture(scope="module")
def systems(tmp_path_factory):
    from phoskintime.networkmodel.run import api

    root = tmp_path_factory.mktemp("locale")
    conf = api.write_example(root / "project", n_starts=2, cores=1)
    return [api.problem(conf, [], work_dir=root / f"w{i}").numpy_objective().sys for i in range(6)]


def test_models_built_in_threads_keep_the_locale(systems):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    before = locale.setlocale(locale.LC_CTYPE)
    for s in systems:
        s._sbml_model = None
    with ThreadPoolExecutor(max_workers=len(systems)) as pool:
        models = list(pool.map(model_of, systems * 3))
    assert locale.setlocale(locale.LC_CTYPE) == before
    assert all(models[i] is models[i % len(systems)] for i in range(len(models)))  # one model per System
