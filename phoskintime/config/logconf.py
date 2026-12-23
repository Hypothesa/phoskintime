"""Logging setup shared by PhosKinTime: colored console output with an elapsed-time clock and lazily created log files.

Main entry points: ``setup_logger`` (configure a named logger), ``redirect_file_logs`` (move file logs into a run
folder) and ``ColoredFormatter``.

File logs have no folder of their own: a logger set up with the default ``log_dir`` writes its file only once a run
has named its output folder (``redirect_file_logs``), or into ``$PHOSKINTIME_LOG_DIR`` when that is set. Before that
its records reach the console only, so importing a module never writes into the repository or the working directory.
"""
import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler

#: environment variable naming a folder for file logs before (or without) a run folder
LOG_DIR_ENV_VAR = "PHOSKINTIME_LOG_DIR"
#: ``setup_logger``'s default ``log_dir``: the run's folder once known (see the module docstring)
RUN_FOLDER = "<the run's output folder>"


# Color mapping for console output
LOG_COLORS = {
    # Muted 256-colour tones, chosen to be read rather than noticed: the bright 90-97 set was the harsh part.
    # The message itself is never coloured, so a line reads as ordinary text on a light or a dark background.
    "TIME": "\033[38;5;245m",      # grey, the timestamp recedes
    "NAME": "\033[38;5;109m",      # soft slate, the logger name
    "DEBUG": "\033[38;5;244m",     # grey, quieter than info
    "INFO": "\033[38;5;110m",      # soft blue
    "WARNING": "\033[38;5;179m",   # soft amber
    "ERROR": "\033[38;5;167m",     # soft red
    "CRITICAL": "\033[1;38;5;132m",  # muted purple, bold: the only bold level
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


class PendingFileHandler(logging.Handler):
    """The file handler of a logger whose folder is not known yet (``log_dir = RUN_FOLDER``): it writes nothing.

    ``redirect_file_logs`` replaces it with a ``LazyFileHandler`` (or ``LazyRotatingFileHandler``) in the run's
    folder, keeping the file name, level, formatter and rotation settings.
    """

    def __init__(self, filename: str, *, rotate: bool, max_bytes: int, backup_count: int):
        super().__init__()
        self.filename, self.rotate, self.max_bytes, self.backup_count = filename, rotate, max_bytes, backup_count

    def emit(self, record):  # no folder yet: the console handler has the record
        return


# Absolute default log directory -> directory used instead (set by redirect_file_logs); RUN_FOLDER -> the run's.
_LOG_DIR_REDIRECTS: dict[str, str] = {}


def _resolve_log_dir(log_dir):
    """The directory to use instead of ``log_dir`` after ``redirect_file_logs`` (``log_dir`` itself if none).

    ``RUN_FOLDER`` resolves to the run's folder once ``redirect_file_logs`` named one, else to
    ``$PHOSKINTIME_LOG_DIR`` when set, else stays ``RUN_FOLDER`` (a ``PendingFileHandler``).
    """
    if not log_dir:
        return log_dir
    if log_dir == RUN_FOLDER:
        return _LOG_DIR_REDIRECTS.get(RUN_FOLDER) or os.environ.get(LOG_DIR_ENV_VAR) or RUN_FOLDER
    return _LOG_DIR_REDIRECTS.get(os.path.abspath(os.fspath(log_dir)), log_dir)


def redirect_file_logs(new_dir, from_dirs):
    """Send file logs that would go to any of ``from_dirs`` to ``new_dir`` instead.

    Retargets the file handlers of loggers that already exist and applies to loggers set up
    later in this process. Runners call this with their run's output folder so that
    concurrent runs do not share (or create) a hard-coded log folder. Every logger still waiting for a run folder
    (``PendingFileHandler``, the default) is given ``new_dir`` too.

    Only ``LazyFileHandler``, ``LazyRotatingFileHandler`` and ``PendingFileHandler`` handlers are replaced; the new
    handler keeps the file name, formatter, level and rotation settings.

    Args:
        new_dir (str | os.PathLike): Directory for the file logs.
        from_dirs (Iterable): Further directories to redirect (empty entries are ignored).

    Returns:
        str: ``new_dir`` as a string.
    """
    new_dir = os.fspath(new_dir)
    olds = {os.path.abspath(os.fspath(d)) for d in from_dirs if d}
    for d in olds:
        _LOG_DIR_REDIRECTS[d] = new_dir
    _LOG_DIR_REDIRECTS[RUN_FOLDER] = new_dir
    loggers = [logging.getLogger()] + [
        lg for lg in list(logging.Logger.manager.loggerDict.values()) if isinstance(lg, logging.Logger)
    ]
    for lg in loggers:
        for h in list(lg.handlers):
            if isinstance(h, PendingFileHandler):
                target = os.path.join(new_dir, h.filename)
                rotating = h.rotate
                max_bytes, backup_count = h.max_bytes, h.backup_count
            elif isinstance(h, (LazyFileHandler, LazyRotatingFileHandler)):
                if os.path.dirname(h.baseFilename) not in olds:
                    continue
                target = os.path.join(new_dir, os.path.basename(h.baseFilename))
                rotating = isinstance(h, LazyRotatingFileHandler)
                max_bytes, backup_count = getattr(h, "maxBytes", 0), getattr(h, "backupCount", 0)
            else:
                continue
            if rotating:
                new = LazyRotatingFileHandler(target, maxBytes=max_bytes, backupCount=backup_count, delay=True)
            else:
                new = LazyFileHandler(target, delay=True)
            new.setFormatter(h.formatter)
            new.setLevel(h.level)
            lg.removeHandler(h)
            h.close()
            lg.addHandler(new)
    return new_dir


class ColoredFormatter(logging.Formatter):
    """Colour the console line by level, leaving the message itself in the terminal's own colour.

    The line is ``<time> - <name> - <level> - <message>``. Only the first three parts are coloured, and in muted
    tones: the message carries no colour at all, so it reads as ordinary text and stays legible on a light or a
    dark background. The palette is `LOG_COLORS`.

    Colour is used only when the error stream is a terminal (see ``colour``), so a piped or redirected
    console reads as plain text rather than escape codes.

    The file handler uses a plain ``logging.Formatter``, so nothing here reaches the log file.
    """

    def __init__(self, fmt=None, datefmt=None, colour=None):
        """Create the formatter.

        Args:
            fmt (str | None): Passed to ``logging.Formatter`` (the output layout is fixed by ``format``).
            datefmt (str | None): Date format of the timestamp.
            colour (bool | None): Whether to colour at all; None asks the error stream whether it is a terminal,
                so a redirected console (a pipe, a file, continuous integration) gets plain text instead of
                escape codes, which are harder to read than no colour at all.
        """
        super().__init__(fmt, datefmt)
        if colour is None:
            isatty = getattr(sys.stderr, "isatty", None)   # a wrapped stream may not have one
            try:
                colour = bool(isatty()) if callable(isatty) else False
            except (ValueError, OSError):                  # a closed or detached stream
                colour = False
        self.colour = bool(colour)

    def format(self, record):
        """Format the record as a coloured console line.

        Args:
            record (logging.LogRecord): Record to format.

        Returns:
            str: ``<time> - <name> - <level> - <message>``, the message in the terminal's own colour.
        """
        if not self.colour:
            return f"{self.formatTime(record)} - {record.name} - {record.levelname} - {record.getMessage()}"
        end = LOG_COLORS["ENDC"]
        level = LOG_COLORS.get(record.levelname, LOG_COLORS["INFO"])
        return (f'{LOG_COLORS["TIME"]}{self.formatTime(record)}{end} - '
                f'{LOG_COLORS["NAME"]}{record.name}{end} - '
                f'{level}{record.levelname}{end} - {record.getMessage()}')


def setup_logger(
        name=None,
        log_file=None,
        level=logging.DEBUG,
        log_dir=RUN_FOLDER,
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
        log_dir (str | os.PathLike | None): Log directory; empty disables file logging. The default,
            ``RUN_FOLDER``, is the run's output folder once ``redirect_file_logs`` named it (or
            ``$PHOSKINTIME_LOG_DIR``); until then the file handler writes nothing.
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
    pending = log_file is None and log_dir == RUN_FOLDER  # no run folder yet: a PendingFileHandler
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
        if pending:
            file_handler = PendingFileHandler(os.path.basename(log_file_use), rotate=bool(rotate and not is_worker),
                                              max_bytes=max_bytes, backup_count=backup_count)
        elif rotate and (not is_worker):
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
