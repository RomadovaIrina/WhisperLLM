"""Структурированные логи в формате JSON (по одной JSON-строке на запись).

Использование в любом модуле:

    import logging
    logger = logging.getLogger(__name__)
    logger.info("transcribed", extra={"segments": 42, "seconds": 3.5})

Поля из extra попадают в JSON как отдельные ключи.
"""

import json
import logging
import sys
from datetime import UTC, datetime

# атрибуты, которые есть у любой LogRecord; всё остальное пришло через extra
_STANDARD_ATTRS = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS:
                data[key] = value
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Настроить корневой логгер: JSON в stderr. Вызывается один раз при старте приложения."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
