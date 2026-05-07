"""
handover/audit_log.py — Structured Handover Audit Log

Responsibility:
    Write a structured JSON audit record for every handover event that occurs
    in the system. Audit records are append-only, written to a JSON-lines file
    (one JSON object per line) for easy ingestion by log aggregators.

    Every record includes: handover_id, trace_id, conversation_id, timestamp,
    source_agent, target_agent, reason, priority, sentiment, and full context.

    The audit log is the source of truth for compliance, debugging, and
    post-incident analysis of agent handover chains.
"""

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

from handover.protocol import HandoverPayload

log: structlog.BoundLogger = structlog.get_logger().bind(module="audit_log")

_DEFAULT_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_AUDIT_LOG_FILENAME = "handover_audit.jsonl"
_ENCODING = "utf-8"

# Thread lock for safe concurrent writes (replace with queue in production)
_write_lock = threading.Lock()


# ---------------------------------------------------------------------------
# AuditLogger
# ---------------------------------------------------------------------------


class AuditLogger:
    """
    Append-only structured audit logger for handover events.

    Writes one JSON object per line (JSONL format) to a persistent file.
    Safe for multi-threaded use via a module-level write lock.

    In production: swap the file writer for a call to a log aggregation
    service (CloudWatch Logs, Datadog, Elasticsearch) while keeping the
    same interface.
    """

    def __init__(self, log_dir: str | Path | None = None) -> None:
        self.log_dir: Path = Path(
            log_dir or os.getenv("LOG_DIR", str(_DEFAULT_LOG_DIR))
        )
        self.log_file: Path = self.log_dir / _AUDIT_LOG_FILENAME

        # Ensure log directory exists
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.error(
                "audit_log_dir_creation_failed",
                path=str(self.log_dir),
                error=str(exc),
            )
            raise

        log.info(
            "audit_logger_initialized",
            log_file=str(self.log_file),
        )

    def log_handover(self, payload: HandoverPayload) -> None:
        """
        Write a HandoverPayload to the audit log.

        Serialises the payload via HandoverPayload.to_audit_dict() and appends
        it as a single JSON line. Thread-safe via _write_lock.

        Args:
            payload: The HandoverPayload to audit.

        Raises:
            AuditLogWriteError: If the file write fails (critical — logged and raised).
        """
        record = payload.to_audit_dict()
        record["log_type"] = "handover"
        self._write_record(record)

        log.info(
            "handover_audited",
            handover_id=record["handover_id"],
            trace_id=record["trace_id"],
            conversation_id=record["conversation_id"],
            source_agent=record["source_agent"],
            target_agent=record["target_agent"],
            reason=record["reason"],
            priority=record["priority"],
        )

    def log_escalation(
        self,
        trace_id: str,
        conversation_id: str,
        ticket_id: str,
        priority: str,
        reason: str,
        sentiment: str,
        context_snapshot: str,
        extracted_entities: dict[str, Any],
        history_length: int,
    ) -> None:
        """
        Write a standalone escalation event record (when escalation does not
        originate from a standard agent-to-agent handover).

        Args:
            trace_id: Conversation trace ID.
            conversation_id: Session ID.
            ticket_id: Generated support ticket ID.
            priority: Escalation priority level.
            reason: Escalation reason code.
            sentiment: Customer sentiment.
            context_snapshot: Summary for human agent.
            extracted_entities: All captured entities.
            history_length: Number of turns in conversation at escalation time.
        """
        record: dict[str, Any] = {
            "log_type": "escalation",
            "trace_id": trace_id,
            "conversation_id": conversation_id,
            "ticket_id": ticket_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "priority": priority,
            "reason": reason,
            "sentiment": sentiment,
            "context_snapshot": context_snapshot,
            "extracted_entities": extracted_entities,
            "history_length": history_length,
        }
        self._write_record(record)

        log.info(
            "escalation_audited",
            trace_id=trace_id,
            conversation_id=conversation_id,
            ticket_id=ticket_id,
            priority=priority,
            reason=reason,
        )

    def log_state_transition(
        self,
        trace_id: str,
        conversation_id: str,
        from_state: str,
        to_state: str,
        from_agent: str,
        to_agent: str,
        reason: str,
    ) -> None:
        """
        Write a state machine transition event to the audit log.
        Provides a full trail of every state the conversation passed through.
        """
        record: dict[str, Any] = {
            "log_type": "state_transition",
            "trace_id": trace_id,
            "conversation_id": conversation_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "from_state": from_state,
            "to_state": to_state,
            "from_agent": from_agent,
            "to_agent": to_agent,
            "reason": reason,
        }
        self._write_record(record)

        log.debug(
            "state_transition_audited",
            trace_id=trace_id,
            from_state=from_state,
            to_state=to_state,
            from_agent=from_agent,
            to_agent=to_agent,
        )

    def log_session_event(
        self,
        event_type: str,
        trace_id: str,
        conversation_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Write a generic session lifecycle event (created, expired, resolved).

        Args:
            event_type: e.g. 'session_created', 'session_resolved', 'session_expired'
            trace_id: Conversation trace ID.
            conversation_id: Session ID.
            metadata: Optional additional context.
        """
        record: dict[str, Any] = {
            "log_type": "session_event",
            "event_type": event_type,
            "trace_id": trace_id,
            "conversation_id": conversation_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **(metadata or {}),
        }
        self._write_record(record)

    # ------------------------------------------------------------------
    # Internal write
    # ------------------------------------------------------------------

    def _write_record(self, record: dict[str, Any]) -> None:
        """
        Append a single JSON record as one line to the audit log file.
        Thread-safe, raises AuditLogWriteError on failure.
        """
        try:
            json_line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        except (TypeError, ValueError) as exc:
            log.error(
                "audit_record_serialisation_failed",
                error=str(exc),
                record_keys=list(record.keys()),
            )
            raise AuditLogWriteError(f"Failed to serialise audit record: {exc}") from exc

        with _write_lock:
            try:
                with open(self.log_file, "a", encoding=_ENCODING) as f:
                    f.write(json_line)
            except OSError as exc:
                log.error(
                    "audit_log_write_failed",
                    path=str(self.log_file),
                    error=str(exc),
                )
                raise AuditLogWriteError(
                    f"Failed to write audit record to {self.log_file}: {exc}"
                ) from exc

    # ------------------------------------------------------------------
    # Read helpers (for testing and admin tooling)
    # ------------------------------------------------------------------

    def read_all(self) -> list[dict[str, Any]]:
        """
        Read and parse all records from the audit log file.
        Returns an empty list if the file doesn't exist yet.
        Useful for tests and admin inspection.
        """
        if not self.log_file.exists():
            return []

        records: list[dict[str, Any]] = []
        try:
            with open(self.log_file, "r", encoding=_ENCODING) as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        log.warning(
                            "audit_log_parse_error",
                            line_num=line_num,
                            error=str(exc),
                        )
        except OSError as exc:
            log.error("audit_log_read_failed", path=str(self.log_file), error=str(exc))

        return records

    def read_by_trace_id(self, trace_id: str) -> list[dict[str, Any]]:
        """Return all audit records for a specific trace_id (conversation)."""
        return [r for r in self.read_all() if r.get("trace_id") == trace_id]

    def read_by_type(self, log_type: str) -> list[dict[str, Any]]:
        """Return all audit records of a specific log_type."""
        return [r for r in self.read_all() if r.get("log_type") == log_type]


# ---------------------------------------------------------------------------
# Module-level singleton (shared across the application)
# ---------------------------------------------------------------------------

# Lazy singleton — initialised on first import, reused everywhere
_default_audit_logger: AuditLogger | None = None


def get_audit_logger(log_dir: str | Path | None = None) -> AuditLogger:
    """
    Return the shared AuditLogger singleton.
    Pass log_dir on first call to configure the path; subsequent calls
    return the existing instance regardless of log_dir.
    """
    global _default_audit_logger
    if _default_audit_logger is None:
        _default_audit_logger = AuditLogger(log_dir=log_dir)
    return _default_audit_logger


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AuditLogWriteError(Exception):
    """Raised when writing to the audit log fails. Treat as critical."""
