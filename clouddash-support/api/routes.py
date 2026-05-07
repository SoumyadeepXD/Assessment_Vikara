"""
api/routes.py — FastAPI Route Handlers

Responsibility:
    Define the three API endpoints and wire them to the Orchestrator.
    The API layer's only job: validate input → call orchestrator → shape output.
    No business logic lives here. No direct agent calls. No KB access.

    Endpoints:
    - POST /conversation/start    → create session, return conversation_id + trace_id
    - POST /conversation/message  → send message, get agent response with citations
    - GET  /conversation/{id}/history → full history + state transitions

    Guardrails run inside this layer (before orchestrator for input,
    after orchestrator for output) to keep the orchestrator pure.
"""

import time
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status

from agents.orchestrator import Orchestrator
from agents.conversation_store import ConversationNotFoundError
from api.models import (
    CitationModel,
    ConversationHistoryResponse,
    ConversationStartResponse,
    ErrorResponse,
    ErrorDetail,
    GuardrailFlagModel,
    HistoryMessageModel,
    MessageResponse,
    SendMessageRequest,
    StartConversationRequest,
)
from guardrails.input_guard import InputGuard
from guardrails.output_guard import OutputGuard

log: structlog.BoundLogger = structlog.get_logger().bind(module="routes")

router = APIRouter()


# ---------------------------------------------------------------------------
# Dependency: shared orchestrator instance (set by main.py lifespan)
# ---------------------------------------------------------------------------

_orchestrator: Orchestrator | None = None
_input_guard: InputGuard | None = None
_output_guard: OutputGuard | None = None


def get_orchestrator() -> Orchestrator:
    """FastAPI dependency that returns the singleton Orchestrator."""
    if _orchestrator is None:
        raise RuntimeError("Orchestrator not initialised. Check lifespan startup.")
    return _orchestrator


def get_input_guard() -> InputGuard:
    if _input_guard is None:
        raise RuntimeError("InputGuard not initialised.")
    return _input_guard


def get_output_guard() -> OutputGuard:
    if _output_guard is None:
        raise RuntimeError("OutputGuard not initialised.")
    return _output_guard


def set_dependencies(
    orchestrator: Orchestrator,
    input_guard: InputGuard,
    output_guard: OutputGuard,
) -> None:
    """Called by main.py lifespan to inject singletons."""
    global _orchestrator, _input_guard, _output_guard
    _orchestrator = orchestrator
    _input_guard = input_guard
    _output_guard = output_guard


# ---------------------------------------------------------------------------
# POST /conversation/start
# ---------------------------------------------------------------------------


@router.post(
    "/start",
    response_model=ConversationStartResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a new support conversation",
    description=(
        "Creates a new conversation session. Returns a `conversation_id` and `trace_id` "
        "that must be included in all subsequent `/conversation/message` calls."
    ),
)
async def start_conversation(
    request: Request,
    body: StartConversationRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> ConversationStartResponse:
    """Create a new conversation session."""
    session = orchestrator.create_session()
    trace_id = session.trace_id

    # Store optional customer_id in session entities for billing agent
    if body.customer_id:
        session.extracted_entities["customer_id"] = body.customer_id
        orchestrator._store.save(session)

    log.info(
        "conversation_started",
        conversation_id=session.conversation_id,
        trace_id=trace_id,
        customer_id=body.customer_id,
    )

    return ConversationStartResponse(
        conversation_id=session.conversation_id,
        trace_id=trace_id,
        state=session.state,
        created_at=session.created_at,
    )


# ---------------------------------------------------------------------------
# POST /conversation/message
# ---------------------------------------------------------------------------


@router.post(
    "/message",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a message in an existing conversation",
    description=(
        "Send a customer message to the active conversation. The system runs input "
        "guardrails, routes through the appropriate agent(s), applies output guardrails, "
        "and returns the agent response with citations and metadata."
    ),
)
async def send_message(
    request: Request,
    body: SendMessageRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
    input_guard: InputGuard = Depends(get_input_guard),
    output_guard: OutputGuard = Depends(get_output_guard),
) -> MessageResponse:
    """Process a customer message through the agent pipeline."""
    start_time = time.monotonic()
    guardrail_flags: list[GuardrailFlagModel] = []

    # Retrieve session to get trace_id for logging
    session = orchestrator.get_session(body.conversation_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "CONVERSATION_NOT_FOUND",
                "message": f"Conversation '{body.conversation_id}' not found or has expired.",
            },
        )
    trace_id = session.trace_id

    log.info(
        "message_request",
        conversation_id=body.conversation_id,
        trace_id=trace_id,
        message_preview=body.message[:80],
    )

    # ------------------------------------------------------------------
    # Input guardrail
    # ------------------------------------------------------------------
    input_result = input_guard.check(message=body.message, trace_id=trace_id)

    if not input_result.is_safe:
        # Hard block (prompt injection) — return 400 without calling agents
        log.warning(
            "input_guard_hard_block",
            trace_id=trace_id,
            flags=input_result.flags,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INPUT_BLOCKED",
                "message": input_result.block_reason,
                "trace_id": trace_id,
            },
        )

    if input_result.warning_flag:
        for flag in input_result.flags:
            guardrail_flags.append(GuardrailFlagModel(
                guard_type="input",
                guard_name=flag,
                action_taken="flagged_and_forwarded",
                details="Message forwarded to triage with warning annotation",
            ))

    # ------------------------------------------------------------------
    # Process through orchestrator (state machine + agents)
    # ------------------------------------------------------------------
    try:
        result = orchestrator.process_message(
            conversation_id=body.conversation_id,
            user_message=body.message,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "CONVERSATION_NOT_FOUND", "message": str(exc), "trace_id": trace_id},
        ) from exc
    except Exception as exc:
        log.error(
            "orchestrator_error",
            trace_id=trace_id,
            conversation_id=body.conversation_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred. Please try again.",
                "trace_id": trace_id,
            },
        ) from exc

    raw_response: str = result["response"]

    # ------------------------------------------------------------------
    # Output guardrail
    # ------------------------------------------------------------------
    # Collect chunk texts from metadata for hallucination check
    chunk_texts: list[str] = result.get("metadata", {}).get("chunk_texts", [])
    output_result = output_guard.check(
        response=raw_response,
        retrieved_chunks=chunk_texts,
        trace_id=trace_id,
    )

    for flag in output_result.flags:
        action = next(
            (m for m in output_result.modifications if flag.replace("_", " ") in m.lower()),
            "applied",
        )
        guardrail_flags.append(GuardrailFlagModel(
            guard_type="output",
            guard_name=flag,
            action_taken=action,
        ))

    # ------------------------------------------------------------------
    # Build response
    # ------------------------------------------------------------------
    citations = _build_citation_models(result.get("citations", []))
    elapsed_ms = int((time.monotonic() - start_time) * 1000)

    log.info(
        "message_response_sent",
        conversation_id=body.conversation_id,
        trace_id=trace_id,
        agent=result["agent_name"],
        state=result["state"],
        citations_count=len(citations),
        kb_miss=result.get("kb_miss", False),
        guardrail_flags_count=len(guardrail_flags),
        processing_ms=elapsed_ms,
    )

    return MessageResponse(
        conversation_id=body.conversation_id,
        trace_id=trace_id,
        response=output_result.clean_response,
        agent_name=result["agent_name"],
        state=result["state"],
        citations=citations,
        kb_miss=result.get("kb_miss", False),
        ticket_id=result.get("ticket_id"),
        guardrail_flags=guardrail_flags,
        processing_time_ms=elapsed_ms,
        timestamp=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------------
# GET /conversation/{id}/history
# ---------------------------------------------------------------------------


@router.get(
    "/{conversation_id}/history",
    response_model=ConversationHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get full conversation history",
    description="Returns the complete message history, state, and transition audit trail.",
)
async def get_history(
    conversation_id: str,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> ConversationHistoryResponse:
    """Return the full history and metadata for a conversation session."""
    session = orchestrator.get_session(conversation_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "CONVERSATION_NOT_FOUND",
                "message": f"Conversation '{conversation_id}' not found or has expired.",
            },
        )

    history_items = [
        HistoryMessageModel(
            role=msg.role,          # type: ignore[arg-type]
            content=msg.content,
            agent=msg.agent,
        )
        for msg in session.history
    ]

    handover_count = len(session.handover_payloads)

    log.info(
        "history_requested",
        conversation_id=conversation_id,
        trace_id=session.trace_id,
        message_count=len(history_items),
    )

    return ConversationHistoryResponse(
        conversation_id=conversation_id,
        trace_id=session.trace_id,
        state=session.state,
        current_agent=session.current_agent,
        history=history_items,
        ticket_id=session.ticket_id,
        total_messages=len(history_items),
        state_transitions=session.state_transitions,
        handover_count=handover_count,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_citation_models(raw_citations: list[str]) -> list[CitationModel]:
    """
    Convert raw citation strings (e.g. 'Source: [KB-007] — Title') to CitationModel objects.
    Parses the article_id and title from the citation string format.
    """
    models: list[CitationModel] = []
    for citation_str in raw_citations:
        # Expected format: "Source: [KB-007] — Article Title"
        import re
        match = re.match(r"Source:\s*\[([^\]]+)\]\s*[—\-]+\s*(.+)", citation_str)
        if match:
            models.append(CitationModel(
                article_id=match.group(1).strip(),
                title=match.group(2).strip(),
                citation_text=citation_str,
            ))
        else:
            # Fallback: can't parse, store as-is
            models.append(CitationModel(
                article_id="UNKNOWN",
                title=citation_str,
                citation_text=citation_str,
            ))
    return models
