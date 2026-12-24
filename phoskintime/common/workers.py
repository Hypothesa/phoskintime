"""Worker processes that exit when their parent is gone.

A multiprocessing worker whose parent is killed (SIGKILL, an out-of-memory kill, a closed terminal, a CI timeout) is
not told: a forked worker shares the task pipe with its siblings and waits on it for ever, and a worker in the middle
of a long task carries on. Such orphans kept files of the pixi environments open for days.

:func:`install` runs once, when ``phoskintime`` is imported. In a multiprocessing child (a spawned worker, whose
command line carries ``--multiprocessing-fork``, or any process with a multiprocessing parent) and in every child
forked after the import, it starts a daemon thread that checks the parent's process id every
:data:`POLL_SECONDS` seconds and ends the process (``os._exit``) once the parent has changed, i.e. died. Nothing
else changes: a worker whose parent lives runs exactly as before.

Pools that do not import ``phoskintime`` in their workers pass :func:`exit_with_parent` as the pool's
``initializer`` (``tools/build_tutorials.py``).
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
import time

POLL_SECONDS = 2.0
#: The thread counts of the numerical libraries (OpenMP, OpenBLAS, MKL, Accelerate, numexpr, Rayon). PhosKinTime's
#: worker processes run one thread each, so a pool of n workers uses n cores, not n times the machine's.
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")
_THREAD_NAME = "phoskintime-exit-with-parent"
_watching = False


def _watch(parent_pid: int, interval: float) -> None:
    while True:
        time.sleep(interval)
        if os.getppid() != parent_pid:
            os._exit(0)  # the parent is gone: nobody reads this process's results any more


def exit_with_parent(interval: float = POLL_SECONDS) -> bool:
    """Ends this process once its parent has died.

    Starts (once per process) a daemon thread that compares ``os.getppid()`` with the parent's process id at call
    time every ``interval`` seconds and calls ``os._exit(0)`` when it differs.

    Args:
        interval (float): Seconds between two checks; must be positive.

    Returns:
        bool: True if the thread was started, False if this process already has one.

    Raises:
        ValueError: If ``interval`` is not a positive number.
    """
    global _watching
    if not (isinstance(interval, (int, float)) and interval > 0):
        raise ValueError(f"exit_with_parent: interval must be a positive number of seconds, got {interval!r}.")
    if _watching:
        return False
    _watching = True
    threading.Thread(target=_watch, args=(os.getppid(), float(interval)), name=_THREAD_NAME, daemon=True).start()
    return True


def _after_fork_in_child() -> None:
    global _watching
    _watching = False  # the parent's thread is not copied into the child
    exit_with_parent()


def _is_multiprocessing_child() -> bool:
    # A spawned worker, before multiprocessing names its parent: its interpreter's command line carries the flag
    # (sys.argv is already the parent's then; sys.orig_argv is not changed).
    if "--multiprocessing-fork" in getattr(sys, "orig_argv", sys.argv):
        return True
    import multiprocessing

    return multiprocessing.parent_process() is not None


def install() -> None:
    """Makes this process and every child forked from it exit with its parent (see the module docstring)."""
    if _is_multiprocessing_child():
        exit_with_parent()
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork_in_child)


@contextlib.contextmanager
def single_threaded_children():
    """Around the start of a process pool: its workers inherit one thread for each library of `THREAD_VARS`.

    Sets only the variables the user has not set, and removes them again on exit, so this process's environment is
    the same afterwards (issue #115). A variable the user set is kept as it is.
    """
    added = [v for v in THREAD_VARS if v not in os.environ]
    for v in added:
        os.environ[v] = "1"
    try:
        yield
    finally:
        for v in added:
            os.environ.pop(v, None)


def require_importable_main(context: str | None = None) -> None:
    """Refuse to start worker processes the way Python cannot, with a message that says why (P-8).

    The ``spawn`` and ``forkserver`` start methods (``forkserver`` is Python 3.14's default on Linux) start each worker
    by running the parent's main script again. A script read from standard input (``python - < script.py``,
    ``cat script.py | python -``) has no file to run: the workers fail and the parent sees only
    ``ConnectionResetError: [Errno 104] Connection reset by peer``. A Jupyter kernel or the interactive prompt has
    no main file at all and is not affected.

    Args:
        context (str | None): The ``multiprocessing`` start method the caller uses (default: the process default).

    Raises:
        RuntimeError: The main script was read from standard input (``<stdin>``) and the start method would run
            it again.
    """
    import multiprocessing

    method = context or multiprocessing.get_start_method(allow_none=True) or multiprocessing.get_start_method()
    if method == "fork":
        return
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    # "<stdin>" (python -) and the like: no file to run again. A zipapp's "app.pyz/__main__.py" is not a file either,
    # but the start methods run it, so only a pseudo-file name is refused
    if main_file is not None and os.path.basename(str(main_file)).startswith("<"):
        raise RuntimeError(
            f"PhosKinTime starts worker processes here ({method!r} start method), which run the main script again, "
            f"and the main script {main_file!r} is not a file (a script read from standard input). Save the script "
            "as a file and run it with python script.py, its code under if __name__ == \"__main__\":")
