# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured JSON logging with OpenTelemetry trace correlation and PII redaction."""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
from typing import Any

from opentelemetry import trace as otel_trace

from app.app_utils.pii_redaction import redact_pii, redact_structure

LOGGER_NAMESPACE = "travel_flight_agent"

_STANDARD_LOG_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def _extract_otel_trace_fields() -> dict[str, Any]:
    """Read active OpenTelemetry span context for Cloud Logging correlation."""
    span = otel_trace.get_current_span()
    if span is None:
        return {}
    span_context = span.get_span_context()
    if span_context is None or not span_context.is_valid:
        return {}

    trace_id_hex = f"{span_context.trace_id:032x}"
    span_id_hex = f"{span_context.span_id:016x}"
    sampled = bool(span_context.trace_flags.sampled)

    fields: dict[str, Any] = {
        "trace_id": trace_id_hex,
        "span_id": span_id_hex,
        "trace_sampled": sampled,
    }

    project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    if project_id and project_id != "your-gcp-project-id":
        fields["logging.googleapis.com/trace"] = (
            f"projects/{project_id}/traces/{trace_id_hex}"
        )
        fields["logging.googleapis.com/spanId"] = span_id_hex
        fields["logging.googleapis.com/trace_sampled"] = sampled

    return fields


class StructuredJsonFormatter(logging.Formatter):
    """Formats LogRecords as Cloud-Logging-compatible JSON with PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.datetime.fromtimestamp(
            record.created, tz=datetime.timezone.utc
        ).isoformat(timespec="milliseconds").replace("+00:00", "Z")

        raw_message = record.getMessage()
        msg_redaction = redact_pii(raw_message)
        total_log_redactions: dict[str, int] = dict(msg_redaction.counts)

        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "severity": record.levelname,
            "logger": record.name,
            "message": msg_redaction.text,
        }

        event_type = getattr(record, "event_type", None)
        if event_type:
            payload["event_type"] = str(event_type)

        # Merge explicit structured fields dict if provided via extra={"fields": {...}}
        extra_fields = getattr(record, "fields", None)
        if isinstance(extra_fields, dict):
            redacted_fields, field_counts = redact_structure(extra_fields)
            for k, v in redacted_fields.items():
                payload[k] = v
            for cat, count in field_counts.items():
                total_log_redactions[cat] = total_log_redactions.get(cat, 0) + count

        # Also capture any other custom LogRecord attributes
        for attr, val in record.__dict__.items():
            if attr in _STANDARD_LOG_RECORD_ATTRS or attr in ("event_type", "fields"):
                continue
            redacted_val, sub_counts = redact_structure(val)
            payload[attr] = redacted_val
            for cat, count in sub_counts.items():
                total_log_redactions[cat] = total_log_redactions.get(cat, 0) + count

        if total_log_redactions:
            payload["log_pii_redactions"] = total_log_redactions

        payload.update(_extract_otel_trace_fields())

        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            exc_redacted = redact_pii(exc_text)
            payload["exception"] = exc_redacted.text

        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_structured_logging(
    *,
    level: str | None = None,
    logger_name: str = LOGGER_NAMESPACE,
    stream: Any | None = None,
) -> logging.Logger:
    """Configure idempotent structured JSON logging for the travel-flight-agent logger."""
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    logger = logging.getLogger(logger_name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    target_stream = stream if stream is not None else sys.stdout

    # Reuse existing StructuredJsonFormatter handler if already attached.
    for existing in logger.handlers:
        if isinstance(existing, logging.StreamHandler) and isinstance(
            existing.formatter, StructuredJsonFormatter
        ):
            existing.setLevel(resolved_level)
            if stream is not None:
                existing.setStream(target_stream)
            return logger

    handler = logging.StreamHandler(target_stream)
    handler.setLevel(resolved_level)
    handler.setFormatter(StructuredJsonFormatter())
    logger.addHandler(handler)
    return logger


def get_structured_logger(name: str = LOGGER_NAMESPACE) -> logging.Logger:
    """Return a child logger under the structured travel_flight_agent namespace."""
    configure_structured_logging()
    if name == LOGGER_NAMESPACE or name.startswith(f"{LOGGER_NAMESPACE}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAMESPACE}.{name}")


def log_structured(
    logger: logging.Logger,
    level: int,
    message: str,
    *,
    event_type: str,
    **fields: Any,
) -> None:
    """Emit a structured JSON log record with an explicit event_type and fields."""
    logger.log(
        level,
        message,
        extra={"event_type": event_type, "fields": fields},
    )
