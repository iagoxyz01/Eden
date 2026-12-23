"""Structured logs, counters and correlation ids, without tying anyone to a provider.

``GET /v1/metrics`` speaks the Prometheus text format, and each log line is one JSON object
when ``SPRITEFORGE_JSON_LOGS`` is on, so any collector can read both.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

log = logging.getLogger("spriteforge.trace")
correlation: ContextVar[str] = ContextVar("correlation", default="")
Key = tuple[str, tuple[tuple[str, str], ...]]


class Metrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.counters: dict[Key, float] = {}
        self.sums: dict[Key, tuple[int, float]] = {}

    def count(self, name: str, amount: float = 1, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self.lock:
            self.counters[key] = self.counters.get(key, 0) + amount

    def observe(self, name: str, value: float, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self.lock:
            n, total = self.sums.get(key, (0, 0.0))
            self.sums[key] = (n + 1, total + value)

    def text(self) -> str:
        def series(name: str, labels: tuple[tuple[str, str], ...]) -> str:
            inside = ",".join(f"{k}={json.dumps(v)}" for k, v in labels)
            return f"{name}{{{inside}}}" if inside else name

        with self.lock:
            lines = []
            for name in sorted({k[0] for k in self.counters}):
                lines.append(f"# TYPE {name} counter")
                lines += [f"{series(n, x)} {v:g}" for (n, x), v in sorted(self.counters.items())
                          if n == name]
            for name in sorted({k[0] for k in self.sums}):
                lines.append(f"# TYPE {name} summary")
                for (n, x), (count, total) in sorted(self.sums.items()):
                    if n == name:
                        lines += [f"{series(n + '_count', x)} {count}",
                                  f"{series(n + '_sum', x)} {total:.4f}"]
        return "\n".join(lines) + "\n"


METRICS = Metrics()


@contextmanager
def span(name: str, **facts: object) -> Iterator[None]:
    """Time a step. The line carries the correlation id of the request or job around it."""
    started = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - started
        METRICS.observe("spriteforge_step_seconds", seconds, step=name)
        log.info("%s", name, extra={"facts": {**facts, "seconds": round(seconds, 4)}})


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(), "level": record.levelname,
            "logger": record.name, "message": record.getMessage(),
            "correlation_id": correlation.get(), **getattr(record, "facts", {})}
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


def use_json_logs(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
