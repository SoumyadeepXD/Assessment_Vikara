"""
handover/protocol.py — HandoverPayload Model + Packaging Logic

Responsibility:
    Define the canonical HandoverPayload Pydantic model used whenever context
    is transferred between agents (Triage→Specialist, Specialist→Escalation,
    Specialist→Specialist for multi-intent). Also provides the factory function
    that builds a HandoverPayload from a ConversationSession + AgentOutput.

    Rules enforced here:
    - Receiving agent must acknowledge handover before responding to customer
    - Customer should never need to repeat information
    - Every handover is serialisable to JSON for audit_log.py
    - If target agent rejects → fallback chain lives in orchestrator.py
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from agents.base_agent import AgentOutput, Message


# ---------------------------------------------------------------------------
# Priority type alias — shared across protocol, escalation agent, audit log
# ---------------------------------------------------------------------------

Priority = Literal["low", "medium", "high", "urgent"]
Sentiment = Literal["neutral", "satisfied", "frustrated", "angry", "urgent"]


# ---------------------------------------------------------------------------
# HandoverPayload — the canonical inter-agent context transfer object
# ---------------------------------------------------------------------------


class HandoverPayload(BaseModel):
    """
    The complete context package passed from one agent to another.

    Every field is required to ensure no context is silently lost during
    agent transitions. The orchestrator builds this via build_handover_payload()
    and passes it to the receiving agent's AgentInput.handover_context field
    (serialised as a context_snapshot string for the LLM prompt).

    The full payload is always written to the audit log.
    """

    # Identity
    handover_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique ID for this specific handover event",
    )
    trace_id: str = Field(..., description="Conversation-level trace ID (UUID4)")
    conversation_id: str = Field(..., description="Conversation session ID")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when handover was initiated",
    )

    # Routing
    source_agent: str = Field(
        ...,
        description="Agent key that is handing over (e.g. 'billing')",
    )
    target_agent: str = Field(
        ...,
        description="Agent key that should receive this handover (e.g. 'escalation')",
    )
    reason: str = Field(
        ...,
        description="Machine-readable reason for handover (e.g. 'billing_authority_exceeded')",
    )

    # Conversation context
    conversation_history: list[Message] = Field(
        default_factory=list,
        description="Full conversation history at handover time",
    )
    extracted_entities: dict[str, Any] = Field(
        default_factory=dict,
        description="All entities extracted during the conversation so far",
    )
    context_snapshot: str = Field(
        ...,
        description="2-3 sentence human-readable summary for the receiving agent",
    )

    # Classification
    priority: Priority = Field(
        default="medium",
        description="Support priority level: low / medium / high / urgent",
    )
    sentiment: Sentiment = Field(
        default="neutral",
        description="Detected customer sentiment at handover time",
    )

    # Optional enrichment
    ticket_id: str | None = Field(
        default=None,
        description="Support ticket ID if already created (Escalation Agent sets this)",
    )
    kb_miss: bool = Field(
        default=False,
        description="True if the source agent could not find KB content for the query",
    )
    last_agent_response: str | None = Field(
        default=None,
        description="The last response the source agent gave to the customer",
    )

    # Acknowledgement tracking
    acknowledged_by_target: bool = Field(
        default=False,
        description="Set to True once the target agent has loaded and acknowledged this payload",
    )
    acknowledged_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when target agent acknowledged the handover",
    )

    @model_validator(mode="after")
    def validate_reason_not_empty(self) -> "HandoverPayload":
        """Reason must be a non-empty string — prevents silent, unexplained handovers."""
        if not self.reason or not self.reason.strip():
            raise ValueError("HandoverPayload.reason must be a non-empty string.")
        return self

    def acknowledge(self) -> "HandoverPayload":
        """
        Mark this handover as acknowledged by the target agent.
        Call this at the start of the receiving agent's handle() method.
        Returns self for chaining.
        """
        return self.model_copy(
            update={
                "acknowledged_by_target": True,
                "acknowledged_at": datetime.now(timezone.utc),
            }
        )

    def to_context_prompt(self) -> str:
        """
        Render the handover as a structured string for injection into an LLM prompt.
        This is what gets passed as handover_context to receiving agents.
        """
        entities_text = _format_entities_for_prompt(self.extracted_entities)
        history_preview = _format_history_preview(self.conversation_history)

        return (
            f"[HANDOVER FROM: {self.source_agent} → TO: {self.target_agent}]\n"
            f"Reason: {self.reason}\n"
            f"Priority: {self.priority.upper()} | Sentiment: {self.sentiment}\n"
            f"Summary: {self.context_snapshot}\n"
            f"Known entities: {entities_text}\n"
            f"Conversation preview:\n{history_preview}"
        )

    def to_audit_dict(self) -> dict[str, Any]:
        """Serialise to a flat dict suitable for JSON audit log writing."""
        return {
            "handover_id": self.handover_id,
            "trace_id": self.trace_id,
            "conversation_id": self.conversation_id,
            "timestamp": self.timestamp.isoformat(),
            "source_agent": self.source_agent,
            "target_agent": self.target_agent,
            "reason": self.reason,
            "priority": self.priority,
            "sentiment": self.sentiment,
            "context_snapshot": self.context_snapshot,
            "extracted_entities": self.extracted_entities,
            "kb_miss": self.kb_miss,
            "ticket_id": self.ticket_id,
            "acknowledged_by_target": self.acknowledged_by_target,
            "acknowledged_at": self.acknowledged_at.isoformat() if self.acknowledged_at else None,
            "history_length": len(self.conversation_history),
            "last_agent_response_preview": (
                self.last_agent_response[:200] if self.last_agent_response else None
            ),
        }


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def build_handover_payload(
    conversation_id: str,
    trace_id: str,
    source_agent: str,
    target_agent: str,
    reason: str,
    conversation_history: list[Message],
    extracted_entities: dict[str, Any],
    agent_output: AgentOutput | None = None,
    priority: Priority = "medium",
    sentiment: Sentiment = "neutral",
    ticket_id: str | None = None,
) -> HandoverPayload:
    """
    Factory function for building HandoverPayload from orchestrator state.

    Generates the context_snapshot automatically from extracted entities and
    the agent output. This is the primary entry point — all agent code should
    use this function rather than constructing HandoverPayload directly.

    Args:
        conversation_id: Active session conversation ID.
        trace_id: Conversation-level trace ID.
        source_agent: Key of the agent initiating the handover.
        target_agent: Key of the agent receiving the handover.
        reason: Machine-readable escalation/handover reason.
        conversation_history: Full message history at handover time.
        extracted_entities: All entities gathered in this conversation.
        agent_output: The source agent's last AgentOutput (for context snapshot).
        priority: Urgency level.
        sentiment: Customer sentiment.
        ticket_id: Support ticket ID if already created.

    Returns:
        A fully populated HandoverPayload ready for audit logging and agent injection.
    """
    context_snapshot = _generate_context_snapshot(
        source_agent=source_agent,
        target_agent=target_agent,
        reason=reason,
        extracted_entities=extracted_entities,
        agent_output=agent_output,
        priority=priority,
    )

    last_response = agent_output.response if agent_output else None

    return HandoverPayload(
        trace_id=trace_id,
        conversation_id=conversation_id,
        source_agent=source_agent,
        target_agent=target_agent,
        reason=reason,
        conversation_history=conversation_history,
        extracted_entities=extracted_entities,
        context_snapshot=context_snapshot,
        priority=priority,
        sentiment=sentiment,
        ticket_id=ticket_id,
        kb_miss=agent_output.kb_miss if agent_output else False,
        last_agent_response=last_response,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _generate_context_snapshot(
    source_agent: str,
    target_agent: str,
    reason: str,
    extracted_entities: dict[str, Any],
    agent_output: AgentOutput | None,
    priority: str,
) -> str:
    """
    Auto-generate a 2-3 sentence context summary for the receiving agent.
    Written to be human-readable by both LLMs and human support agents.
    """
    plan = extracted_entities.get("plan_type", "unknown plan")
    issue = extracted_entities.get("issue_type", "a support issue")
    cloud = extracted_entities.get("cloud_provider", "")
    customer_id = extracted_entities.get("customer_id", "")

    cloud_part = f" on {cloud}" if cloud else ""
    customer_part = f" (Customer ID: {customer_id})" if customer_id else ""

    sentence1 = (
        f"Customer{customer_part} on the {plan} plan reported {issue}{cloud_part}."
    )
    sentence2 = (
        f"Handover from {source_agent} to {target_agent} — reason: {reason}."
    )
    sentence3 = f"Priority assessed as {priority.upper()}."

    return f"{sentence1} {sentence2} {sentence3}"


def _format_entities_for_prompt(entities: dict[str, Any]) -> str:
    """Format entities dict as a compact inline string for LLM context."""
    if not entities:
        return "none captured"
    parts = [f"{k}={v}" for k, v in entities.items() if v is not None]
    return ", ".join(parts) if parts else "none captured"


def _format_history_preview(history: list[Message], max_turns: int = 4) -> str:
    """Format last N turns of history as a readable block."""
    if not history:
        return "  (no prior messages)"
    recent = history[-max_turns:]
    lines = [f"  {m.role.upper()}: {m.content[:150]}{'...' if len(m.content) > 150 else ''}"
             for m in recent]
    return "\n".join(lines)
