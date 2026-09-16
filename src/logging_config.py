"""Structured logging configuration for the API and Dash entrypoints.

Without this, ``logging.getLogger(__name__).info(...)`` calls throughout
``src`` (e.g. ``src.pipeline``) are silently dropped - Python's logging
module only shows WARNING and above until something configures a handler.
Call ``configure_logging()`` once, at process startup, before anything logs.
"""

import logging

DEFAULT_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    # force=True: guarantees this takes effect even if something else (a
    # library, a test runner) already attached a handler to the root logger,
    # so calling this is always a reliable way to (re)establish known config.
    logging.basicConfig(level=level, format=DEFAULT_FORMAT, force=True)
