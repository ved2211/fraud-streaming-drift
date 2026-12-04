"""Tests for JSON logging and the timing decorator."""

from fraud.utils.logging import JsonFormatter, timing


def test_json_formatter_includes_structured_message() -> None:
    import logging

    record = logging.LogRecord("test", logging.INFO, __file__, 1, "completed", (), None)
    record.extra_fields = {"duration_ms": 12.5}

    payload = JsonFormatter().format(record)

    assert '"message": "completed"' in payload
    assert '"duration_ms": 12.5' in payload


def test_timing_decorator_returns_value(capsys) -> None:
    @timing("unit_operation")
    def add(left: int, right: int) -> int:
        return left + right

    assert add(2, 3) == 5
    assert "" == capsys.readouterr().out
