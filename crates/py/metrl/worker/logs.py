import logging

from metrl import _core


class TracingHandler(logging.Handler):
    """Forwards Python log records, an engine's and its libraries', to the
    worker's Rust log subscriber, so they share its filter (`METRL_LOG`, target
    `python`) and format (`METRL_LOG_FORMAT`)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _core.log(record.levelno, record.name, self.format(record))
        except Exception:
            self.handleError(record)


def forward_logs(level: int) -> None:
    """Sends every record at `level` or above to Rust, in place of Python's
    own handlers, and Python warnings with them."""
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    root.addHandler(TracingHandler())
    root.setLevel(level)
    logging.captureWarnings(True)
