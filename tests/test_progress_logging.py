"""The progress lines of a run without a console reach the run's log (phoskintime.config.progress.monitoring).

sbmlsim's LogReporter writes to the ``sbmlsim.progress`` logger, which has no handler of its own: before the run
logger's handlers were lent to it, its INFO lines were dropped, and a run in a log file showed nothing for the whole
of a long profile walk (14 minutes in the end-to-end runs).
"""
import logging

import pytest
from sbmlsim.progress import activity
from sbmlsim.progress.reporters import LogReporter

from phoskintime.config.progress import PROGRESS_LOGGER, monitoring


@pytest.fixture(autouse=True)
def _clean_progress_logger():
    """The sbmlsim.progress logger as a fresh process has it: earlier tests run the runner's main() in this process,
    and the runner closes its monitoring only at exit. Its propagate flag matters too: pytest attaches its capture
    handlers to every non-propagating logger at the start of each test phase."""
    target = logging.getLogger(PROGRESS_LOGGER)
    saved = (list(target.handlers), target.level, target.propagate, getattr(target, "_phoskintime_lent", None),
             getattr(target, "_phoskintime_before", None))
    for h in list(target.handlers):
        target.removeHandler(h)
    target._phoskintime_lent = []
    if hasattr(target, "_phoskintime_before"):
        del target._phoskintime_before
    target.setLevel(logging.NOTSET)
    target.propagate = True
    yield
    for h in list(target.handlers):
        target.removeHandler(h)
    handlers, target.level, target.propagate, lent, before = saved
    for h in handlers:
        target.addHandler(h)
    target._phoskintime_lent = lent or []
    if before is not None:
        target._phoskintime_before = before


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append((record.name, record.getMessage()))


def test_a_log_run_writes_its_progress_lines_into_the_run_log(tmp_path, monkeypatch):
    run_log = logging.getLogger("test_progress_run")
    run_log.propagate = False
    sink = _Lines()
    run_log.addHandler(sink)
    target = logging.getLogger(PROGRESS_LOGGER)
    assert not target.handlers
    monkeypatch.setattr(LogReporter, "__init__", _fast_init(LogReporter.__init__))
    with monitoring(tmp_path, value="log", log=run_log):
        assert sink in target.handlers
        with activity("profiles", "walk, refits done", total=3) as act:
            for _ in range(3):
                act.advance(1)
    lines = [m for name, m in sink.lines if name == PROGRESS_LOGGER]
    assert any("walk, refits done" in m for m in lines), sink.lines
    assert not target.handlers, "the handlers are given back when the run's monitoring ends"
    assert (tmp_path / "progress.jsonl").is_file()
    run_log.removeHandler(sink)


def test_without_a_run_logger_nothing_changes(tmp_path):
    target = logging.getLogger(PROGRESS_LOGGER)
    with monitoring(tmp_path, value="none"):
        assert not target.handlers


def _fast_init(init):
    """LogReporter with no interval, so the test needs no waiting."""
    def wrapped(self, *a, **kw):
        kw["interval"] = 0.0
        init(self, *a, **kw)
    return wrapped


def test_a_second_run_in_the_process_replaces_what_the_first_lent(tmp_path):
    """The runner closes its monitoring at exit only: a second run in one process must not write into the first's
    log (the CI failure of 7ae959a showed the first run's console.log handler still on the logger)."""
    first, second = logging.getLogger("test_progress_first"), logging.getLogger("test_progress_second")
    a, b = _Lines(), _Lines()
    first.addHandler(a)
    second.addHandler(b)
    target = logging.getLogger(PROGRESS_LOGGER)
    one = monitoring(tmp_path / "one", value="none", log=first)
    one.__enter__()  # left open, as the runner leaves it until exit
    assert target.handlers == [a]
    with monitoring(tmp_path / "two", value="none", log=second):
        assert target.handlers == [b]
    assert not target.handlers
    one.__exit__(None, None, None)  # the first run's late exit undoes nothing of the second's
    assert not target.handlers
    first.removeHandler(a)
    second.removeHandler(b)
