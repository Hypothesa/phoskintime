"""A multiprocessing worker of phoskintime exits once its parent is killed (phoskintime.common.workers)."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from phoskintime.common import workers

pytestmark = pytest.mark.skipif(not Path("/proc").is_dir(), reason="reads process states from /proc (Linux)")

PARENT = textwrap.dedent("""
    import multiprocessing as mp
    import sys
    import time

    import phoskintime  # noqa: F401  (installs the watcher; a spawned child imports this file again)


    def child():
        time.sleep(600)


    if __name__ == "__main__":
        proc = mp.get_context(sys.argv[1]).Process(target=child)
        proc.start()
        print(proc.pid, flush=True)
        time.sleep(600)
""")


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"  # a zombie has exited; init reaps it


@pytest.mark.parametrize("method", ["spawn", "fork"])
def test_a_worker_exits_after_its_parent_is_killed(tmp_path, method):
    script = tmp_path / "parent.py"
    script.write_text(PARENT)
    parent = subprocess.Popen([sys.executable, str(script), method], stdout=subprocess.PIPE, text=True,
                              cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    child = int(parent.stdout.readline())
    try:
        time.sleep(1.0)
        assert _alive(child)
        parent.send_signal(signal.SIGKILL)
        parent.wait(timeout=10)
        deadline = time.monotonic() + 6 * workers.POLL_SECONDS
        while _alive(child) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _alive(child), f"the {method} worker {child} outlived its parent"
    finally:
        if _alive(child):
            os.kill(child, signal.SIGKILL)
        if parent.poll() is None:
            parent.kill()


def test_a_worker_with_a_live_parent_keeps_running(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(PARENT)
    parent = subprocess.Popen([sys.executable, str(script), "spawn"], stdout=subprocess.PIPE, text=True, cwd=tmp_path,
                              env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    child = int(parent.stdout.readline())
    try:
        time.sleep(3 * workers.POLL_SECONDS)
        assert _alive(child)
    finally:
        os.kill(child, signal.SIGKILL)
        parent.kill()
        parent.wait(timeout=10)


@pytest.mark.parametrize("interval", [0, -1, "2", None])
def test_the_interval_must_be_a_positive_number(interval):
    with pytest.raises(ValueError, match="interval must be a positive number"):
        workers.exit_with_parent(interval)
