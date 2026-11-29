"""One JSON line per prediction on stdout, without patient inputs."""

from datetime import datetime, timezone
import json
import logging
import sys


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            "prediction": record.prediction,
            "latency_ms": record.latency_ms,
        }, allow_nan=False)


def prediction_logger() -> logging.Logger:
    logger = logging.getLogger("opd.predictions")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    # App factories and test clients can be recreated within the same process.
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger
