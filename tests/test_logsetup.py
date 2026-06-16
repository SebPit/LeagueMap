"""Tests for logging setup: a buffer/callback handler + a log file."""
import logging

from leaguemap.logsetup import get_logger, setup_logging


def test_callback_handler_buffers_and_forwards(tmp_path):
    received = []
    handler = setup_logging(level=logging.DEBUG, log_file=tmp_path / "x.log", gui_callback=received.append)

    get_logger("test").info("hello world")

    assert any("hello world" in m for m in handler.records)
    assert any("hello world" in m for m in received)


def test_setup_writes_to_file(tmp_path):
    log_file = tmp_path / "lm.log"
    setup_logging(level=logging.INFO, log_file=log_file)

    get_logger().warning("disk almost full")

    assert "disk almost full" in log_file.read_text()
