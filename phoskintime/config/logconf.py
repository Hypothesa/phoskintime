"""Logging setup shared by PhosKinTime: colored console output with an elapsed-time clock and lazily created log files.

Main entry points: ``setup_logger`` (configure a named logger), ``redirect_file_logs`` (move file logs into a run
folder) and ``ColoredFormatter``.
"""
import logging
import os
import sys
import re
from datetime import datetime
from logging.handlers import RotatingFileHandler
from time import monotonic

from phoskintime.config.constants import LOG_DIR
from phoskintime.common.utils.display import format_duration

#: ANSI escape sequences, compiled once: `ColoredFormatter` used to compile this per record.
_ANSI = re.compile('\\x1B\\[[0-?]*[ -/]*[@-~]')

# Color mapping for console output
LOG_COLORS = {
    "DEBUG": "\033[92m",  # Green
    "INFO": "\033[94m",  # Blue
    "WARNING": "\033[93m",  # Yellow
    "ERROR": "\033[91m",  # Red
    "CRITICAL": "\033[95m",  # Magenta
    "ELAPSED": "\033[96m",  # Cyan (right-aligned clock)
    "ENDC": "\033[0m",  # Reset
}


class _LazyDirMixin:
    """Create the log file's directory when the file is first opened, not when the logger is set up.

    Handlers are created with ``delay=True``, so a logger whose file handler is redirected
    (see ``redirect_file_logs``) before its first message never touches its default folder.
    """

    def _open(self):
        os.makedirs(os.path.dirname(self.baseFilename) or ".", exist_ok=True)
        return super()._open()


class LazyFileHandler(_LazyDirMixin, logging.FileHandler):
    """``logging.FileHandler`` that creates the log file's directory on first open."""
    pass


class LazyRotatingFileHandler(_LazyDirMixin, RotatingFileHandler):
    """``RotatingFileHandler`` that creates the log file's directory on first open."""
    pass


# Absolute default log directory -> directory used instead (set by redirect_file_logs).
_LOG_DIR_REDIRECTS: dict[str, str] = {}


def _resolve_log_dir(log_dir):
    """The directory to use instead of ``log_dir`` after ``redirect_file_logs`` (``log_dir`` itself if none)."""
    if not log_dir:
        return log_dir
    return _LOG_DIR_REDIRECTS.get(os.path.abspath(os.fspath(log_dir)), log_dir)


def redirect_file_logs(new_dir, from_dirs):
    """Send file logs that would go to any of ``from_dirs`` to ``new_dir`` instead.

    Retargets the file handlers of loggers that already exist and applies to loggers set up
    later in this process. Runners call this with their run's output folder so that
    concurrent runs do not share (or create) a hard-coded log folder.

    Only ``LazyFileHandler`` and ``LazyRotatingFileHandler`` handlers are replaced; the new handler keeps the file
    name, formatter, level and rotation settings.

    Args:
        new_dir (str | os.PathLike): Directory for the file logs.
        from_dirs (Iterable): Directories to redirect (empty entries are ignored).

    Returns:
        str: ``new_dir`` as a string.
    """
    new_dir = os.fspath(new_dir)
    olds = {os.path.abspath(os.fspath(d)) for d in from_dirs if d}
    for d in olds:
        _LOG_DIR_REDIRECTS[d] = new_dir
    loggers = [logging.getLogger()] + [
        lg for lg in list(logging.Logger.manager.loggerDict.values()) if isinstance(lg, logging.Logger)
    ]
    for lg in loggers:
        for h in list(lg.handlers):
            if not isinstance(h, (LazyFileHandler, LazyRotatingFileHandler)):
                continue
            if os.path.dirname(h.baseFilename) not in olds:
                continue
            target = os.path.join(new_dir, os.path.basename(h.baseFilename))
            if isinstance(h, LazyRotatingFileHandler):
                new = LazyRotatingFileHandler(target, maxBytes=h.maxBytes, backupCount=h.backupCount, delay=True)
            else:
                new = LazyFileHandler(target, delay=True)
            new.setFormatter(h.formatter)
            new.setLevel(h.level)
            lg.removeHandler(h)
            h.close()
            lg.addHandler(new)
    return new_dir


class ColoredFormatter(logging.Formatter):
    """
    Custom formatter to add colors to log messages and elapsed time.
    This formatter uses ANSI escape codes to colorize the log messages based on their severity level.
    It also includes a right-aligned clock that shows the elapsed time since the logger was initialized.
    The elapsed time is displayed in a human-readable format (``format_duration``, e.g., "12.34 sec", "2.50 min",
    "1.20 hr").
    The formatter is designed to be used with a logger that has a console handler.
    The elapsed time is calculated from the time the logger was initialized and is displayed in a right-aligned format.
    The formatter also ensures that the log messages are padded to a specified width, which can be adjusted using the `width` parameter.
    The `remove_ansi` method is used to strip ANSI escape codes from the log message for accurate padding calculation.
    The `format` method is overridden to customize the log message format, including the timestamp, logger name, log level, and message.
    The `setup_logger` function is used to configure the logger with a file handler and a stream handler.
    The file handler writes log messages to a specified log file, while the stream handler outputs log messages to the console.
    The logger is set to the specified logging level, and the log file is created in the specified directory.
    The log file is rotated based on size, and old log files are backed up.

    Attributes:
        start_time (float): ``time.monotonic`` when the formatter was created (the elapsed-time clock;
            monotonic, so a change of the system clock cannot make the elapsed time jump or go backwards).
        width (int): Visible width to which messages are padded before the clock.
    """

    def __init__(self, fmt=None, datefmt=None, width=200):
        """Create the formatter and start its clock.

        Args:
            fmt (str | None): Passed to ``logging.Formatter`` (the output layout is fixed by ``format``).
            datefmt (str | None): Date format of the timestamp.
            width (int): Visible width to which messages are padded before the clock.
        """
        super().__init__(fmt, datefmt)
        self.start_time = monotonic()
        self.width = width

    def format(self, record):
        """
        Format the log record with colors and elapsed time.
        This method overrides the default format method to customize the log message format.
        It includes the timestamp, logger name, log level, and message.

        Args:
            record (logging.LogRecord): Record to format.

        Returns:
            str: ``<time> - <name> - <level> - <message>`` with ANSI colors, padded to ``width`` visible characters,
            followed by the elapsed time.
        """
        elapsed = monotonic() - self.start_time
        elapsed_str = f"{LOG_COLORS['ELAPSED']}⏱ {format_duration(elapsed)}{LOG_COLORS['ENDC']}"

        # Compose colored parts
        color = LOG_COLORS.get(record.levelname, LOG_COLORS["INFO"])
        asctime, name, levelname = self.formatTime(record), record.name, record.levelname
        message = record.getMessage()
        time_str = f"{LOG_COLORS['DEBUG']}{asctime}{LOG_COLORS['ENDC']}"
        name_str = f"{LOG_COLORS['WARNING']}{name}{LOG_COLORS['ENDC']}"
        level_str = f"{color}{levelname}{LOG_COLORS['ENDC']}"
        msg_str = f"{color}{message}{LOG_COLORS['ENDC']}"

        raw_msg = f"{time_str} - {name_str} - {level_str} - {msg_str}"
        # The visible width is the length of the parts plus the three " - " separators: the colours are added
        # here, so there is no need to build the coloured line and strip the codes back out of it again. A
        # message that carries its own escape codes is the one case that still needs the regex.
        visible = len(asctime) + len(name) + len(levelname) + len(message) + 9
        if "\x1b" in message:
            visible = len(_ANSI.sub("", raw_msg))
        return f"{raw_msg}{' ' * max(0, self.width - visible)}{elapsed_str}"

    @staticmethod
    def remove_ansi(s):
        """
        Remove ANSI escape codes from a string.

        Args:
            s (str): Text.

        Returns:
            str: The text without ANSI escape sequences.
        """
        return _ANSI.sub('', s)


def setup_logger(
        name=None,
        log_file=None,
        level=logging.DEBUG,
        log_dir=LOG_DIR,
        rotate=True,
        max_bytes=2 * 1024 * 1024,
        backup_count=5,
        mp_file_logging="main_only",  # off | main_only | per_process
):
    """
    Setup a logger with colored output and file logging.
    This function creates a logger with colored output for console messages

    Existing handlers of the logger are removed, and propagation to the root logger is switched off. The console
    handler always logs at INFO and above; the file handler at ``level``. Log directories are created only when the
    first message is written, after applying ``redirect_file_logs``.

    Args:
        name (str | None): Logger name; ``None`` uses the calling module's name (``phoskintime`` if unknown).
        log_file (str | None): Log file; ``None`` uses ``<log_dir>/<name>_<YYYYMMDD>.log``.
        level (int): Level of the logger and its file handler.
        log_dir (str | os.PathLike | None): Log directory; empty disables file logging.
        rotate (bool): Rotate the file by size (main process only; workers write without rotation).
        max_bytes (int): Rotation size.
        backup_count (int): Number of rotated files kept.
        mp_file_logging (str):
            - "off": disable file logging
            - "main_only": file logging only in main process
            - "per_process": file logging in each process (worker files get ``.pid<pid>`` before the suffix)

    Returns:
        logging.Logger: The configured logger.
    """
    # The directory is created when the first message is written (LazyFileHandler), so a
    # redirected or unused default folder is never created.
    log_dir = _resolve_log_dir(log_dir)

    if name is None:
        # The caller's module name. sys._getframe is what inspect.stack would walk to anyway; inspect.stack
        # builds a FrameInfo for every frame on the stack and reads source files for their context lines, which
        # cost 0.78 ms a call here -- paid at import by each module that takes the default name.
        try:
            name = sys._getframe(1).f_globals.get("__name__") or "phoskintime"
        except (AttributeError, ValueError):  # no frame support, or no caller frame
            name = "phoskintime"

    # Only derive a default log file path when there is a log directory;
    # with no log_dir, file logging is disabled below (enable_file = bool(log_dir)).
    if log_file is None and log_dir:
        timestamp = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # IMPORTANT: do not nuke handlers that might be inherited incorrectly unless you re-add safely
    if logger.hasHandlers():
        logger.handlers.clear()

    # Detect multiprocessing worker
    # (safe even if you don't use multiprocessing in some runs)
    is_worker = False
    try:
        import multiprocessing as mp
        is_worker = (mp.current_process().name != "MainProcess")
    except Exception:
        is_worker = False

    # Decide file logging policy
    enable_file = bool(log_dir)
    if mp_file_logging == "off":
        enable_file = False
    elif mp_file_logging == "main_only" and is_worker:
        enable_file = False
    elif mp_file_logging == "per_process" and is_worker:
        enable_file = True

    # File Handler (ONLY when enabled)
    if enable_file:
        if mp_file_logging == "per_process" and is_worker:
            pid = os.getpid()
            base, ext = os.path.splitext(log_file)
            log_file_use = f"{base}.pid{pid}{ext}"
        else:
            log_file_use = log_file

        # Avoid RotatingFileHandler across processes on NFS.
        # Keep rotation ONLY in the main process.
        if rotate and (not is_worker):
            file_handler = LazyRotatingFileHandler(
                log_file_use, maxBytes=max_bytes, backupCount=backup_count, delay=True
            )
        else:
            file_handler = LazyFileHandler(log_file_use, delay=True)

        file_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_format)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    # Stream Handler (Console) — safe in all processes
    stream_handler = logging.StreamHandler()
    stream_format = ColoredFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    stream_handler.setFormatter(stream_format)
    stream_handler.setLevel(logging.INFO)
    logger.addHandler(stream_handler)

    # Prevent double logging via root handlers
    logger.propagate = False

    return logger
