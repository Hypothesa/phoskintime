"""The monitoring of a run: sbmlsim's progress reporters and progressbar2's bars, in one place.

Nothing here renders progress itself. sbmlsim already decides what a run shows and how
(``sbmlsim.progress``), so this module only chooses the setting, puts the reporter and the event recording
around a run, and makes the bars and the logger coexist.

What the library gives, and what is used here:

- ``sbmlsim.progress.resolve(setting, console)`` turns ``auto | bar | log | none`` (or ``True`` / ``False``, or
  ``None`` for the ``SBMLSIM_PROGRESS`` environment variable) into a ``MultiReporter``: a ``BarReporter`` on a
  console, a ``LogReporter`` into a logger without one, and an ``EventReporter`` in every case.
- ``sbmlsim.progress.reporter(target)`` reports the activities which run in the context to that reporter, and
  ``sbmlsim.progress.activity(kind, label, total=, workers=)`` is how a long operation of ours joins them.
- ``sbmlsim.events.recording(path)`` appends the events of the process to a file, which is how the
  ``EventReporter``'s ``progress.jsonl`` is written where the run keeps its results.
- ``progressbar.streams.wrap_stderr()`` then ``wrap_logging()`` make a line logged while a bar is live print
  above it instead of through it. Both are needed and in that order: ``wrap_logging`` only retargets a handler
  onto a stream that is **already** wrapped, so on its own it does nothing -- measured, with the handler left a
  plain ``TextIOWrapper``; after ``wrap_stderr`` the same handler becomes a ``WrappingIO``. Our console handler
  is ``logging.StreamHandler()`` (``logconf.py``), which writes to ``sys.stderr``, hence stderr. The bars'
  ``redirect_stdout`` does not cover logging, because a ``StreamHandler`` holds its own stream.

Attributes:
    SETTINGS (tuple[str, ...]): What ``setting`` accepts, ``sbmlsim.progress.NAMES``.
    EVENTS_FILE (str): The file the events are recorded in, inside the run directory.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path

from sbmlsim.progress import NAMES as SETTINGS

EVENTS_FILE = "progress.jsonl"

logger = logging.getLogger(__name__)


def setting(value: str | bool | None = None) -> str | bool | None:
    """The progress setting of a run, as ``sbmlsim.progress.resolve`` takes it.

    Args:
        value (str | bool | None): What the run asked for (a run setting, a flag, or None for the
            ``SBMLSIM_PROGRESS`` environment variable).

    Returns:
        str | bool | None: The setting, unchanged when it is one sbmlsim knows.

    Raises:
        ValueError: ``value`` is a string which is not one of ``SETTINGS``.
    """
    if isinstance(value, str) and value not in SETTINGS:
        raise ValueError(f"progress must be one of {', '.join(SETTINGS)}, not {value!r}")
    return value


def shown(value: str | bool | None = None) -> bool:
    """Whether a run renders progress for a human, for ``show_progress`` and ``progress`` of the library.

    ``sbmlsim.fit.runner.run_optimization`` takes ``show_progress`` and ``sbmlsim.simulator.Simulator.run``
    takes ``progress``; both are booleans, so the setting is reduced to one here. Only ``none`` is silent: the
    events are recorded in every case.

    Args:
        value (str | bool | None): The setting, see `setting`.

    Returns:
        bool: False for ``none`` (and ``False``), True otherwise.
    """
    value = setting(value)
    if value is None:
        value = os.environ.get("SBMLSIM_PROGRESS")
    if isinstance(value, bool):
        return value
    return value != "none"


#: The logger sbmlsim's ``LogReporter`` writes its lines to (``sbmlsim.progress.reporters.logger``).
PROGRESS_LOGGER = "sbmlsim.progress"


def _lend_handlers(log: logging.Logger | None):
    """Give the ``sbmlsim.progress`` logger the handlers of ``log``, in place of any an earlier run lent it.

    A run in this process that never closed its monitoring (the runner closes it at exit, so a second ``main()`` in
    one process, as the tests run it) would otherwise keep its handlers there, and the next run's lines would go to
    the first run's ``console.log``. Handlers the logger has of its own (not lent) are left alone, and then nothing
    is lent: whoever set them up decides where the lines go.

    Returns:
        tuple | None: What `_return_handlers` needs to undo it, or None when nothing was changed.
    """
    target = logging.getLogger(PROGRESS_LOGGER)
    stale = list(getattr(target, "_phoskintime_lent", ()))
    for h in stale:
        target.removeHandler(h)
    if log is None or target.handlers or not log.handlers:
        target._phoskintime_lent = []
        return None
    before = getattr(target, "_phoskintime_before", (target.level, target.propagate))
    handlers = list(log.handlers)
    for h in handlers:
        target.addHandler(h)
    target.setLevel(logging.INFO)
    target.propagate = False  # the lines are written here; the root logger would repeat them, if it has handlers
    target._phoskintime_lent, target._phoskintime_before = handlers, before
    return target, handlers, before


def _return_handlers(lent) -> None:
    """Undo `_lend_handlers` (if a later run has not replaced what it lent)."""
    if lent is None:
        return
    target, handlers, (level, propagate) = lent
    if getattr(target, "_phoskintime_lent", None) is not handlers:
        return
    for h in handlers:
        target.removeHandler(h)
    target.setLevel(level)
    target.propagate = propagate
    target._phoskintime_lent = []
    del target._phoskintime_before


@contextmanager
def monitoring(run_dir=None, *, value: str | bool | None = None, console=None, log: logging.Logger | None = None):
    """Monitor everything which runs in the context: one reporter, the events, and bars above the log.

    The reporter comes from ``sbmlsim.progress.resolve``, so a run on a console draws bars, a run without one
    (a log file, a pipe, continuous integration) writes a line per activity, and the events are recorded
    whatever is chosen. Our own long operations join it with ``sbmlsim.progress.activity``.

    Args:
        run_dir (str | Path | None): Where ``progress.jsonl`` is written; None records no events to a file.
        value (str | bool | None): The setting, see `setting`.
        console (rich.console.Console | None): The console of the bars, the package's by default.
        log (logging.Logger | None): Where the lines of sbmlsim's ``LogReporter`` go (a run without a console):
            the ``sbmlsim.progress`` logger writes through this logger's handlers while the context is open. Without
            it that logger has no handler of its own, so its INFO lines reach only Python's last-resort handler,
            which drops them: a run in a log file showed nothing for the whole of a long profile walk.

    Yields:
        The reporter of the context.
    """
    from sbmlsim.events import recording
    from sbmlsim.progress import reporter, resolve

    import progressbar

    target = resolve(setting(value), console)
    lent = _lend_handlers(log)             # before wrap_logging, so the lent console handler is retargeted with the rest
    progressbar.streams.wrap_stderr()      # must come first: wrap_logging only retargets onto a wrapped stream
    progressbar.streams.wrap_logging()
    try:
        with reporter(target):
            if run_dir is None:
                yield target
            else:
                path = Path(run_dir) / EVENTS_FILE
                path.parent.mkdir(parents=True, exist_ok=True)
                with recording(path):
                    yield target
    finally:
        progressbar.streams.unwrap_logging()
        progressbar.streams.unwrap_stderr()
        _return_handlers(lent)
