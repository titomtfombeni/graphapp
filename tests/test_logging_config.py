import logging

import pytest

from src.logging_config import configure_logging


@pytest.fixture
def restore_root_logger():
    """configure_logging() mutates process-wide logging state (force=True) -
    restore it afterwards so this test doesn't change other tests' output."""
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    try:
        yield
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in original_handlers:
            root.addHandler(handler)
        root.setLevel(original_level)


def test_configure_logging_sets_root_logger_level(restore_root_logger):
    configure_logging(level=logging.WARNING)
    assert logging.getLogger().level == logging.WARNING

    configure_logging(level=logging.INFO)
    assert logging.getLogger().level == logging.INFO


def test_configure_logging_installs_a_formatted_handler(restore_root_logger):
    configure_logging(level=logging.INFO)
    root = logging.getLogger()

    assert len(root.handlers) >= 1
    formatter = root.handlers[0].formatter
    assert formatter is not None
    assert "%(levelname)" in formatter._fmt
    assert "%(name)" in formatter._fmt


def test_configure_logging_takes_effect_even_if_a_handler_already_exists(restore_root_logger):
    """force=True: without it, basicConfig silently no-ops when the root
    logger already has a handler (e.g. installed by a test runner or an
    already-imported library) - exactly the scenario this guards against."""
    root = logging.getLogger()
    root.addHandler(logging.NullHandler())

    configure_logging(level=logging.INFO)

    assert logging.getLogger().level == logging.INFO
