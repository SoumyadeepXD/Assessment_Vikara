"""
api/models.py — Pydantic Request/Response Schemas

Responsibility:
    Define all Pydantic v2 models for the FastAPI layer.
    No dicts, no Any at API boundaries — every field is typed and validated.
    These models are the contract between API consumers and the system.

    Separation: these are API-layer DTOs only. Internal agent models
    (AgentInput, AgentOutput, HandoverPayload) live in their own modules.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------


class CloudDashBaseModel(BaseModel):
    """Base model with consistent config for all API models."""

    model_config = {"populate_by_name": True, "str_strip_whitespace": True}


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class StartConversationRequest(CloudDashBaseModel):
    """
    POST /conversation/start

    Optionally pass customer_id at session start so the billing and
    escalation agents can pre-load account context.
    """

    customer_id: str | None = Field(
        default=None,
        description="Optional CloudDash customer ID (e.g. CUST-001) for account pre-loading",
        examples=["CUST-001"],
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Optional arbitrary key-value metadata (e.g. source channel, SDK version)",
    )


class SendMessageRequest(CloudDashBaseModel):
    """
    POST /conversation/message

    The core message payload. conversation_id ties this message to an
    existing session created via /conversation/start.
    """

    conversation_id: str = Field(
        ...,
        description="Active conversation session ID returned by /conversation/start",
        min_length=1,
    )
    message: str = Field(
        ...,
        description="The customer's message text",
        min_length=1,
        max_length=4000,
    )

    @field_validator("message")
    @classmethod
    def message_not_whitespace_only(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Message cannot be empty or whitespace only.")
        return v


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class ConversationStartResponse(CloudDashBaseModel):
    """
    Response to POST /conversation/start.
    Returns the session identifiers needed for all subsequent calls.
    """

    conversation_id: str = Field(..., description="Unique conversation session ID")
    trace_id: str = Field(..., description="Trace ID for log correlation — include in support tickets")
    state: str = Field(default="TRIAGE", description="Initial conversation state")
    created_at: datetime = Field(..., description="UTC timestamp of session creation")
    message: str = Field(
        default="Hello! I'm the CloudDash support assistant. How can I help you today?",
        description="Greeting message from the system",
    )


class CitationModel(CloudDashBaseModel):
    """A single KB article citation included in agent responses."""

    article_id: str = Field(..., description="KB article ID, e.g. KB-007")
    title: str = Field(..., description="Full article title")
    citation_text: str = Field(..., description="Formatted citation string: 'Source: [KB-007] — Title'")


class GuardrailFlagModel(CloudDashBaseModel):
    """Details of a guardrail that was triggered on this message."""

    guard_type: Literal["input", "output"] = Field(..., description="Whether input or output guard triggered")
    guard_name: str = Field(..., description="Name of the specific guard (e.g. 'prompt_injection', 'pii_redaction')")
    action_taken: str = Field(..., description="What the guard did (e.g. 'flagged', 'redacted', 'stripped')")
    details: str = Field(default="", description="Optional details about what was detected")


class MessageResponse(CloudDashBaseModel):
    """
    Response to POST /conversation/message.
    The primary API response — includes the agent's reply plus full metadata.
    """

    conversation_id: str
    trace_id: str
    response: str = Field(..., description="The agent's natural language response to the customer")
    agent_name: str = Field(..., description="Which agent generated this response")
    state: str = Field(..., description="Current conversation state after processing")
    citations: list[CitationModel] = Field(
        default_factory=list,
        description="KB articles cited in this response",
    )
    kb_miss: bool = Field(
        default=False,
        description="True when KB had no relevant content for this query",
    )
    ticket_id: str | None = Field(
        default=None,
        description="Support ticket ID if escalation was triggered",
    )
    guardrail_flags: list[GuardrailFlagModel] = Field(
        default_factory=list,
        description="Any guardrails that triggered on this message exchange",
    )
    processing_time_ms: int = Field(
        default=0,
        description="Total processing time for this message in milliseconds",
    )
    timestamp: datetime = Field(..., description="UTC timestamp of this response")


class HistoryMessageModel(CloudDashBaseModel):
    """A single message in the conversation history response."""

    role: Literal["user", "assistant"] = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message content")
    agent: str | None = Field(default=None, description="Agent name if role is assistant")
    timestamp: str | None = Field(default=None, description="ISO timestamp if available")


class ConversationHistoryResponse(CloudDashBaseModel):
    """
    Response to GET /conversation/{id}/history.
    Returns full message history plus session metadata.
    """

    conversation_id: str
    trace_id: str
    state: str
    current_agent: str
    history: list[HistoryMessageModel]
    ticket_id: str | None = None
    total_messages: int
    state_transitions: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Full audit trail of state machine transitions",
    )
    handover_count: int = Field(
        default=0,
        description="Number of agent handovers that occurred in this conversation",
    )


# ---------------------------------------------------------------------------
# Error response models
# ---------------------------------------------------------------------------


class ErrorDetail(CloudDashBaseModel):
    """Structured error detail for 4xx/5xx responses."""

    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error description")
    trace_id: str | None = Field(default=None, description="Trace ID for log correlation")
    field: str | None = Field(default=None, description="Field name if this is a validation error")


class ErrorResponse(CloudDashBaseModel):
    """Standard error envelope for all API error responses."""

    error: ErrorDetail
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


class HealthResponse(CloudDashBaseModel):
    """Response to GET /health."""

    status: Literal["ok", "degraded", "unhealthy"]
    version: str = Field(default="1.0.0")
    components: dict[str, str] = Field(
        default_factory=dict,
        description="Per-component health: 'ok' or 'error: <reason>'",
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)
