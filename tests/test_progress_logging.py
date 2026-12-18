"""The progress lines of a run without a console reach the run's log (phoskintime.config.progress.monitoring).

sbmlsim's LogReporter writes to the ``sbmlsim.progress`` logger, which has no handler of its own: before the run
logger's handlers were lent to it, its INFO lines were dropped, and a run in a log file showed nothing for the whole
of a long profile walk (14 minutes in the end-to-end runs).
"""
import logging

from sbmlsim.progress import activity
from sbmlsim.progress.reporters import LogReporter

from phoskintime.config.progress import PROGRESS_LOGGER, monitoring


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
