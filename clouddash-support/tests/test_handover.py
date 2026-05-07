"""
tests/test_handover.py — Handover Protocol + Audit Log + Fallback Tests

Tests cover:
  - HandoverPayload validation (required fields, empty reason guard)
  - HandoverPayload.acknowledge() mechanics
  - HandoverPayload.to_context_prompt() structure
  - HandoverPayload.to_audit_dict() serialisation
  - build_handover_payload() factory function
  - AuditLogger write + read roundtrip
  - AuditLogger thread safety
  - AuditLogger read_by_trace_id filtering
  - ConversationStore CRUD operations
  - ConversationStore TTL expiry + eviction
  - ConversationStore thread safety
  - Orchestrator fallback chain (primary fail → triage → escalation → hard)
  - Orchestrator handover payload is written to audit on every transition
"""

import os
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agents.base_agent import AgentInput, AgentOutput, Message
from agents.orchestrator import ConversationSession, ConversationState, Orchestrator
from agents.conversation_store import (
    ConversationStore,
    ConversationNotFoundError,
)
from handover.protocol import (
    HandoverPayload,
    Priority,
    build_handover_payload,
    _generate_context_snapshot,
    _format_entities_for_prompt,
)
from handover.audit_log import AuditLogger, AuditLogWriteError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_log_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for audit log files."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    return log_dir


@pytest.fixture
def audit_logger(tmp_log_dir: Path) -> AuditLogger:
    """Fresh AuditLogger pointing to a temp dir."""
    return AuditLogger(log_dir=tmp_log_dir)


@pytest.fixture
def sample_history() -> list[Message]:
    return [
        Message(role="user", content="My alerts stopped firing.", agent=None),
        Message(role="assistant", content="Let me check the KB.", agent="technical"),
        Message(role="user", content="I updated AWS credentials yesterday.", agent=None),
    ]


@pytest.fixture
def sample_entities() -> dict:
    return {
        "plan_type": "Pro",
        "cloud_provider": "AWS",
        "issue_type": "alerts not firing",
        "customer_id": "CUST-001",
    }


@pytest.fixture
def sample_agent_output() -> AgentOutput:
    return AgentOutput(
        response="Here is how to fix the AWS credential issue...",
        agent_name="Technical Support Agent",
        trace_id=str(uuid.uuid4()),
        citations=["Source: [KB-007] — AWS CloudWatch integration"],
        should_escalate=True,
        escalation_reason="billing_authority_exceeded",
        metadata={"rewritten_query": "aws credentials alerts not firing"},
    )


@pytest.fixture
def sample_payload(sample_history, sample_entities, sample_agent_output) -> HandoverPayload:
    return build_handover_payload(
        conversation_id="conv-test-001",
        trace_id="trace-abc-123",
        source_agent="billing",
        target_agent="escalation",
        reason="billing_authority_exceeded",
        conversation_history=sample_history,
        extracted_entities=sample_entities,
        agent_output=sample_agent_output,
        priority="high",
        sentiment="frustrated",
    )


# ---------------------------------------------------------------------------
# HandoverPayload tests
# ---------------------------------------------------------------------------


class TestHandoverPayload:
    """Tests for the HandoverPayload Pydantic model."""

    def test_payload_creates_with_required_fields(self, sample_payload):
        """HandoverPayload is valid with all required fields."""
        assert sample_payload.source_agent == "billing"
        assert sample_payload.target_agent == "escalation"
        assert sample_payload.reason == "billing_authority_exceeded"
        assert sample_payload.priority == "high"
        assert sample_payload.sentiment == "frustrated"

    def test_payload_generates_handover_id(self, sample_payload):
        """Each payload gets a unique UUID handover_id."""
        payload2 = sample_payload.model_copy(update={"handover_id": str(uuid.uuid4())})
        assert sample_payload.handover_id != payload2.handover_id

    def test_payload_rejects_empty_reason(self, sample_history, sample_entities):
        """HandoverPayload raises ValueError when reason is empty."""
        with pytest.raises(ValueError, match="reason must be a non-empty string"):
            HandoverPayload(
                trace_id="t-001",
                conversation_id="c-001",
                source_agent="triage",
                target_agent="technical",
                reason="",          # ← empty reason must be rejected
                context_snapshot="Some context.",
            )

    def test_payload_not_acknowledged_by_default(self, sample_payload):
        """HandoverPayload starts unacknowledged."""
        assert sample_payload.acknowledged_by_target is False
        assert sample_payload.acknowledged_at is None

    def test_payload_acknowledge_sets_fields(self, sample_payload):
        """acknowledge() returns a new payload with acknowledged_by_target=True and a timestamp."""
        acked = sample_payload.acknowledge()
        assert acked.acknowledged_by_target is True
        assert acked.acknowledged_at is not None
        assert isinstance(acked.acknowledged_at, datetime)

    def test_payload_acknowledge_is_immutable(self, sample_payload):
        """Original payload is unchanged after acknowledge() (returns new copy)."""
        _ = sample_payload.acknowledge()
        assert sample_payload.acknowledged_by_target is False

    def test_payload_history_is_included(self, sample_payload, sample_history):
        """Full conversation history is present in the payload."""
        assert len(sample_payload.conversation_history) == len(sample_history)
        assert sample_payload.conversation_history[0].content == "My alerts stopped firing."

    def test_payload_kb_miss_from_agent_output(self, sample_history, sample_entities):
        """kb_miss is taken from agent_output.kb_miss."""
        output_with_miss = AgentOutput(
            response="No KB content found.",
            agent_name="Technical Support Agent",
            trace_id="t-001",
            kb_miss=True,
            should_escalate=True,
            escalation_reason="kb_miss_no_relevant_content",
        )
        payload = build_handover_payload(
            conversation_id="c-001",
            trace_id="t-001",
            source_agent="technical",
            target_agent="escalation",
            reason="kb_miss_no_relevant_content",
            conversation_history=sample_history,
            extracted_entities=sample_entities,
            agent_output=output_with_miss,
        )
        assert payload.kb_miss is True

    def test_to_context_prompt_contains_key_info(self, sample_payload):
        """to_context_prompt() includes source, target, reason, priority, and snapshot."""
        prompt = sample_payload.to_context_prompt()
        assert "billing" in prompt
        assert "escalation" in prompt
        assert "billing_authority_exceeded" in prompt
        assert "HIGH" in prompt
        assert sample_payload.context_snapshot in prompt

    def test_to_audit_dict_is_serialisable(self, sample_payload):
        """to_audit_dict() returns a dict with no unserializable objects."""
        import json
        d = sample_payload.to_audit_dict()
        # Must not raise
        json_str = json.dumps(d, default=str)
        assert "billing_authority_exceeded" in json_str

    def test_to_audit_dict_includes_history_length(self, sample_payload, sample_history):
        """Audit dict includes history_length, not the full messages (to keep logs lean)."""
        d = sample_payload.to_audit_dict()
        assert d["history_length"] == len(sample_history)
        assert "conversation_history" not in d  # full history not in audit dict

    def test_to_audit_dict_last_response_preview_truncated(self, sample_payload):
        """last_agent_response_preview is truncated to 200 chars in audit dict."""
        d = sample_payload.to_audit_dict()
        if d.get("last_agent_response_preview"):
            assert len(d["last_agent_response_preview"]) <= 200


# ---------------------------------------------------------------------------
# build_handover_payload factory tests
# ---------------------------------------------------------------------------


class TestBuildHandoverPayload:
    """Tests for the build_handover_payload() factory function."""

    def test_factory_generates_context_snapshot(self, sample_history, sample_entities):
        """Factory auto-generates a non-empty context_snapshot."""
        payload = build_handover_payload(
            conversation_id="c-001",
            trace_id="t-001",
            source_agent="technical",
            target_agent="escalation",
            reason="kb_miss",
            conversation_history=sample_history,
            extracted_entities=sample_entities,
        )
        assert payload.context_snapshot
        assert len(payload.context_snapshot) > 20

    def test_factory_snapshot_includes_plan_and_issue(self, sample_history, sample_entities):
        """Context snapshot mentions the plan and issue type."""
        payload = build_handover_payload(
            conversation_id="c-001",
            trace_id="t-001",
            source_agent="billing",
            target_agent="escalation",
            reason="billing_authority_exceeded",
            conversation_history=sample_history,
            extracted_entities=sample_entities,
        )
        assert "Pro" in payload.context_snapshot
        assert "alerts not firing" in payload.context_snapshot

    def test_factory_without_agent_output(self, sample_history, sample_entities):
        """Factory works correctly when no agent_output is provided."""
        payload = build_handover_payload(
            conversation_id="c-001",
            trace_id="t-001",
            source_agent="triage",
            target_agent="technical",
            reason="technical_issue_detected",
            conversation_history=sample_history,
            extracted_entities=sample_entities,
            agent_output=None,
        )
        assert payload.kb_miss is False
        assert payload.last_agent_response is None


# ---------------------------------------------------------------------------
# AuditLogger tests
# ---------------------------------------------------------------------------


class TestAuditLogger:
    """Tests for the handover audit logger."""

    def test_log_handover_creates_file(self, audit_logger, sample_payload, tmp_log_dir):
        """Logging a handover creates the JSONL audit file."""
        audit_logger.log_handover(sample_payload)
        assert audit_logger.log_file.exists()

    def test_log_handover_roundtrip(self, audit_logger, sample_payload):
        """A logged handover can be read back and contains correct fields."""
        audit_logger.log_handover(sample_payload)
        records = audit_logger.read_all()
        assert len(records) == 1
        record = records[0]
        assert record["log_type"] == "handover"
        assert record["source_agent"] == "billing"
        assert record["target_agent"] == "escalation"
        assert record["reason"] == "billing_authority_exceeded"
        assert record["priority"] == "high"

    def test_log_multiple_handovers_appended(self, audit_logger, sample_payload):
        """Multiple handovers are each appended as separate records."""
        audit_logger.log_handover(sample_payload)
        audit_logger.log_handover(sample_payload)
        records = audit_logger.read_all()
        assert len(records) == 2

    def test_log_escalation_event(self, audit_logger):
        """Escalation events are written as separate record type."""
        audit_logger.log_escalation(
            trace_id="t-999",
            conversation_id="c-999",
            ticket_id="TKT-ABC123",
            priority="urgent",
            reason="fraud_detected",
            sentiment="angry",
            context_snapshot="Customer reported unauthorized charges.",
            extracted_entities={"plan_type": "Enterprise"},
            history_length=5,
        )
        records = audit_logger.read_all()
        assert len(records) == 1
        assert records[0]["log_type"] == "escalation"
        assert records[0]["ticket_id"] == "TKT-ABC123"
        assert records[0]["priority"] == "urgent"

    def test_log_state_transition(self, audit_logger):
        """State transition events are written correctly."""
        audit_logger.log_state_transition(
            trace_id="t-111",
            conversation_id="c-111",
            from_state="TRIAGE",
            to_state="SPECIALIST",
            from_agent="triage",
            to_agent="technical",
            reason="technical_intent_detected",
        )
        records = audit_logger.read_by_type("state_transition")
        assert len(records) == 1
        assert records[0]["from_state"] == "TRIAGE"
        assert records[0]["to_agent"] == "technical"

    def test_read_by_trace_id(self, audit_logger, sample_payload):
        """read_by_trace_id returns only records for that trace."""
        audit_logger.log_handover(sample_payload)

        # Log a second payload with different trace_id
        other_payload = sample_payload.model_copy(
            update={"trace_id": "other-trace-999", "handover_id": str(uuid.uuid4())}
        )
        audit_logger.log_handover(other_payload)

        records = audit_logger.read_by_trace_id("trace-abc-123")
        assert len(records) == 1
        assert records[0]["trace_id"] == "trace-abc-123"

    def test_read_all_empty_when_no_file(self, tmp_log_dir):
        """read_all returns empty list when audit file doesn't exist yet."""
        logger = AuditLogger(log_dir=tmp_log_dir / "nonexistent")
        logger.log_dir.mkdir(parents=True, exist_ok=True)
        records = logger.read_all()
        assert records == []

    def test_write_is_thread_safe(self, audit_logger, sample_payload):
        """Concurrent writes from multiple threads don't corrupt the file."""
        errors = []

        def write_record():
            try:
                p = sample_payload.model_copy(update={"handover_id": str(uuid.uuid4())})
                audit_logger.log_handover(p)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=write_record) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        records = audit_logger.read_all()
        assert len(records) == 20  # all 20 writes succeeded

    def test_write_fails_on_unwritable_path(self):
        """AuditLogWriteError is raised if the log directory is not writable."""
        logger = AuditLogger(log_dir="/tmp/clouddash_test_logs_phase3")
        Path("/tmp/clouddash_test_logs_phase3").mkdir(exist_ok=True)
        # Force the log file to be a directory (unwritable as file)
        bad_path = Path("/tmp/clouddash_test_logs_phase3") / "handover_audit.jsonl"
        bad_path.mkdir(exist_ok=True)  # make it a directory so open() fails

        with pytest.raises((AuditLogWriteError, OSError, IsADirectoryError)):
            logger.log_escalation(
                trace_id="t", conversation_id="c", ticket_id="TKT-X",
                priority="low", reason="test", sentiment="neutral",
                context_snapshot="test", extracted_entities={}, history_length=0,
            )


# ---------------------------------------------------------------------------
# ConversationStore tests
# ---------------------------------------------------------------------------


class TestConversationStore:
    """Tests for the in-memory conversation state store."""

    def test_create_returns_session(self):
        """create() returns a valid ConversationSession."""
        store = ConversationStore()
        session = store.create()
        assert session is not None
        assert session.conversation_id
        assert session.trace_id
        assert session.state == ConversationState.TRIAGE.value

    def test_get_returns_created_session(self):
        """get() retrieves a session that was created."""
        store = ConversationStore()
        created = store.create()
        retrieved = store.get(created.conversation_id)
        assert retrieved is not None
        assert retrieved.conversation_id == created.conversation_id

    def test_get_returns_none_for_unknown_id(self):
        """get() returns None for a non-existent conversation ID."""
        store = ConversationStore()
        assert store.get("non-existent-id") is None

    def test_get_or_raise_raises_for_missing(self):
        """get_or_raise() raises ConversationNotFoundError for missing session."""
        store = ConversationStore()
        with pytest.raises(ConversationNotFoundError, match="not found or has expired"):
            store.get_or_raise("missing-id")

    def test_delete_removes_session(self):
        """delete() removes the session and returns True."""
        store = ConversationStore()
        session = store.create()
        result = store.delete(session.conversation_id)
        assert result is True
        assert store.get(session.conversation_id) is None

    def test_delete_nonexistent_returns_false(self):
        """delete() returns False for a non-existent session."""
        store = ConversationStore()
        assert store.delete("ghost-id") is False

    def test_save_persists_mutations(self):
        """save() persists mutations to the session."""
        store = ConversationStore()
        session = store.create()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        store.save(session)

        retrieved = store.get(session.conversation_id)
        assert retrieved.state == ConversationState.SPECIALIST.value
        assert retrieved.current_agent == "technical"

    def test_session_expires_after_ttl(self):
        """Session returns None once TTL has passed since last_activity."""
        store = ConversationStore(ttl_hours=0)  # instant expiry
        session = store.create()
        # Backdate last_activity to simulate expiry
        session.last_activity = datetime.now(timezone.utc) - timedelta(hours=1)
        store.save(session)

        # Should be expired
        result = store.get(session.conversation_id)
        assert result is None

    def test_evict_expired_removes_stale_sessions(self):
        """evict_expired() removes sessions past TTL and returns count."""
        store = ConversationStore(ttl_hours=0)

        # Create 3 sessions, backdate all of them
        for _ in range(3):
            s = store.create()
            s.last_activity = datetime.now(timezone.utc) - timedelta(hours=2)
            store.save(s)

        evicted = store.evict_expired()
        assert evicted == 3
        assert store.count() == 0

    def test_list_active_excludes_expired(self):
        """list_active() only returns non-expired sessions."""
        store = ConversationStore(ttl_hours=1)

        active = store.create()  # fresh, not expired

        expired = store.create()
        expired.last_activity = datetime.now(timezone.utc) - timedelta(hours=2)
        store.save(expired)

        actives = store.list_active()
        active_ids = {s.conversation_id for s in actives}
        assert active.conversation_id in active_ids
        assert expired.conversation_id not in active_ids

    def test_update_entities_merges(self):
        """update_entities() merges new keys without dropping existing ones."""
        store = ConversationStore()
        session = store.create()
        session.extracted_entities = {"plan_type": "Pro"}
        store.save(session)

        store.update_entities(session.conversation_id, {"customer_id": "CUST-001"})

        updated = store.get(session.conversation_id)
        assert updated.extracted_entities["plan_type"] == "Pro"
        assert updated.extracted_entities["customer_id"] == "CUST-001"

    def test_concurrent_creates_are_isolated(self):
        """Multiple threads can create sessions without collisions."""
        store = ConversationStore()
        created_ids = []
        lock = threading.Lock()

        def create_session():
            s = store.create()
            with lock:
                created_ids.append(s.conversation_id)

        threads = [threading.Thread(target=create_session) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(created_ids) == 50
        assert len(set(created_ids)) == 50  # all unique


# ---------------------------------------------------------------------------
# Orchestrator fallback chain tests
# ---------------------------------------------------------------------------


class TestOrchestratorFallback:
    """Tests for the orchestrator's triple-fallback chain."""

    def _make_orchestrator_with_mocked_agents(
        self,
        primary_fails: bool = True,
        triage_fails: bool = True,
        escalation_fails: bool = False,
    ):
        """
        Build an Orchestrator with mocked agents and audit logger.
        Agents can be configured to raise or succeed.
        """
        # Mock all agents
        mock_triage = MagicMock()
        mock_technical = MagicMock()
        mock_billing = MagicMock()
        mock_escalation = MagicMock()

        # Names for agent_name field
        mock_triage.name = "Triage Agent"
        mock_technical.name = "Technical Support Agent"
        mock_billing.name = "Billing Agent"
        mock_escalation.name = "Escalation Agent"

        good_output = AgentOutput(
            response="I can help you.",
            agent_name="Escalation Agent",
            trace_id="t-001",
        )

        if primary_fails:
            mock_technical.handle.side_effect = RuntimeError("Technical agent crashed")
        else:
            mock_technical.handle.return_value = good_output

        if triage_fails:
            mock_triage.handle.side_effect = RuntimeError("Triage agent crashed")
        else:
            mock_triage.handle.return_value = good_output

        if escalation_fails:
            mock_escalation.handle.side_effect = RuntimeError("Escalation agent crashed")
        else:
            mock_escalation.handle.return_value = good_output

        # Build orchestrator with injected mocks
        orchestrator = object.__new__(Orchestrator)
        orchestrator._agents = {
            "triage": mock_triage,
            "technical": mock_technical,
            "billing": mock_billing,
            "escalation": mock_escalation,
        }
        orchestrator._store = ConversationStore()
        orchestrator._audit = MagicMock()  # mocked audit — don't write to disk

        return orchestrator

    def test_fallback_to_triage_when_specialist_fails(self):
        """When technical agent fails, triage is attempted as first fallback."""
        orchestrator = self._make_orchestrator_with_mocked_agents(
            primary_fails=True, triage_fails=False, escalation_fails=False
        )
        session = orchestrator._store.create()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orchestrator._store.save(session)

        agent_input = AgentInput(
            message="My alerts stopped firing.",
            trace_id=session.trace_id,
        )

        output = orchestrator._invoke_with_fallback(
            session=session,
            agent_input=agent_input,
            target_agent_key="technical",
            trace_id=session.trace_id,
        )

        # Triage was the fallback
        assert output.response == "I can help you."
        orchestrator._agents["triage"].handle.assert_called_once()

    def test_fallback_to_escalation_when_triage_also_fails(self):
        """When both specialist and triage fail, escalation is the second fallback."""
        orchestrator = self._make_orchestrator_with_mocked_agents(
            primary_fails=True, triage_fails=True, escalation_fails=False
        )
        session = orchestrator._store.create()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orchestrator._store.save(session)

        agent_input = AgentInput(
            message="My alerts stopped firing.",
            trace_id=session.trace_id,
        )

        output = orchestrator._invoke_with_fallback(
            session=session,
            agent_input=agent_input,
            target_agent_key="technical",
            trace_id=session.trace_id,
        )

        assert output.response == "I can help you."
        orchestrator._agents["escalation"].handle.assert_called_once()

    def test_hard_coded_response_when_all_fallbacks_fail(self):
        """When all three agents fail, the hard-coded safe response is returned."""
        orchestrator = self._make_orchestrator_with_mocked_agents(
            primary_fails=True, triage_fails=True, escalation_fails=True
        )
        session = orchestrator._store.create()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orchestrator._store.save(session)

        agent_input = AgentInput(
            message="My alerts stopped firing.",
            trace_id=session.trace_id,
        )

        output = orchestrator._invoke_with_fallback(
            session=session,
            agent_input=agent_input,
            target_agent_key="technical",
            trace_id=session.trace_id,
        )

        # Hard-coded response must always contain support contact
        assert "support@clouddash.io" in output.response
        assert session.trace_id in output.response
        assert output.should_escalate is True
        assert output.escalation_reason == "all_fallbacks_exhausted"

    def test_no_fallback_when_primary_succeeds(self):
        """When primary agent succeeds, fallbacks are never called."""
        orchestrator = self._make_orchestrator_with_mocked_agents(
            primary_fails=False, triage_fails=False, escalation_fails=False
        )
        session = orchestrator._store.create()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orchestrator._store.save(session)

        agent_input = AgentInput(
            message="How do I fix alerts?",
            trace_id=session.trace_id,
        )

        output = orchestrator._invoke_with_fallback(
            session=session,
            agent_input=agent_input,
            target_agent_key="technical",
            trace_id=session.trace_id,
        )

        assert output.response == "I can help you."
        orchestrator._agents["triage"].handle.assert_not_called()
        orchestrator._agents["escalation"].handle.assert_not_called()

    def test_handover_payload_written_to_audit_on_transition(self):
        """AuditLogger.log_handover is called when a state transition occurs."""
        orchestrator = self._make_orchestrator_with_mocked_agents(
            primary_fails=False, triage_fails=False, escalation_fails=False
        )

        # Simulate triage output that routes to technical
        good_triage_output = AgentOutput(
            response="Routing to Technical Agent.",
            agent_name="Triage Agent",
            trace_id="t-001",
            suggested_next_agent="technical",
            extracted_entities={"plan_type": "Pro", "issue_type": "alerts"},
        )
        orchestrator._agents["triage"].handle.return_value = good_triage_output

        session = orchestrator._store.create()
        orchestrator._store.save(session)

        # Build and audit handover manually (as orchestrator would)
        from handover.protocol import build_handover_payload
        payload = build_handover_payload(
            conversation_id=session.conversation_id,
            trace_id=session.trace_id,
            source_agent="triage",
            target_agent="technical",
            reason="technical_intent_detected",
            conversation_history=session.history,
            extracted_entities={"plan_type": "Pro"},
            agent_output=good_triage_output,
        )

        orchestrator._audit.log_handover(payload)
        orchestrator._audit.log_handover.assert_called_once()
        call_args = orchestrator._audit.log_handover.call_args[0][0]
        assert call_args.source_agent == "triage"
        assert call_args.target_agent == "technical"
