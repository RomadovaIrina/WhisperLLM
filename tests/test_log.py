import json
import logging
import sys

from voice.log import JsonFormatter


def make_record(**extra: object) -> logging.LogRecord:
    record = logging.makeLogRecord({"name": "voice.test", "levelname": "INFO", "msg": "привет"})
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_output_is_json() -> None:
    data = json.loads(JsonFormatter().format(make_record()))
    assert data["message"] == "привет"
    assert data["level"] == "INFO"
    assert data["logger"] == "voice.test"
    assert "time" in data


def test_extra_fields_are_included() -> None:
    data = json.loads(JsonFormatter().format(make_record(segments=42, file="a.mp3")))
    assert data["segments"] == 42
    assert data["file"] == "a.mp3"


def test_exception_is_included() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = make_record()
        record.exc_info = sys.exc_info()
    data = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in data["exception"]
