"""
agents/orchestrator.py — State Machine Orchestrator (Phase 3 — full integration)

Responsibility:
    Manage the full conversation lifecycle using a typed state machine.
    States: TRIAGE → SPECIALIST → HANDOVER → ESCALATED → RESOLVED

    Phase 3 additions vs Phase 2 skeleton:
    - Uses ConversationStore for session persistence (Redis-swappable)
    - Uses build_handover_payload() from handover/protocol.py for proper
      HandoverPayload construction on every agent transition
    - Writes every handover, escalation, and state transition to AuditLogger
    - Receiving agent gets to_context_prompt() injected as handover_context
    - Receiving agent acknowledges handover before processing customer message
    - Triple fallback chain: primary → Triage → Escalation → hard-coded safe response

    Rules:
    - Every state transition logged with reason + trace_id
    - HandoverPayload written to audit_log on every handover
    - Entities merged cumulatively — customer never repeats themselves
    - Each conversation has a unique trace_id (UUID4) set at session start
"""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import structlog
from pydantic import BaseModel, Field

from agents.base_agent import AgentInput, AgentOutput, Message
from agents.triage_agent import TriageAgent
from agents.technical_agent import TechnicalAgent
from agents.billing_agent import BillingAgent
from agents.escalation_agent import EscalationAgent
from agents.conversation_store import ConversationStore, get_conversation_store, ConversationNotFoundError
from handover.protocol import HandoverPayload, build_handover_payload
from handover.audit_log import AuditLogger, get_audit_logger
from retrieval.retriever import Retriever
from retrieval.embedder import OllamaEmbedder
from retrieval.vector_store import VectorStore

log: structlog.BoundLogger = structlog.get_logger().bind(module="orchestrator")


# ---------------------------------------------------------------------------
# State machine states
# ---------------------------------------------------------------------------


class ConversationState(str, Enum):
    """All valid states in the conversation state machine."""
    TRIAGE = "TRIAGE"
    SPECIALIST = "SPECIALIST"
    HANDOVER = "HANDOVER"
    ESCALATED = "ESCALATED"
    RESOLVED = "RESOLVED"


# ---------------------------------------------------------------------------
# ConversationSession model (the store's unit of persistence)
# ---------------------------------------------------------------------------


class ConversationSession(BaseModel):
    """
    Full mutable state of an active conversation.
    Held in ConversationStore; orchestrator reads/writes via store methods.
    """
    conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    state: str = ConversationState.TRIAGE.value
    current_agent: str = "triage"
    history: list[Message] = Field(default_factory=list)
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    handover_context: str | None = None
    ticket_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_activity: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    state_transitions: list[dict[str, Any]] = Field(default_factory=list)
    handover_payloads: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Serialised HandoverPayloads for this conversation (audit trail)",
    )

    class Config:
        use_enum_values = True


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """
    State machine orchestrator — routes messages between agents, manages
    session persistence, builds handover payloads, and audits everything.

    Adding a new agent (Open/Closed principle):
    1. Add entry in config/agents.yaml
    2. Create agents/your_agent.py extending BaseAgent
    3. Register in _build_agent_registry()
    No other changes needed.
    """

    def __init__(
        self,
        store: ConversationStore | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        # Build shared retrieval infrastructure once (expensive to re-init)
        embedder = OllamaEmbedder()
        vector_store = VectorStore()
        shared_retriever = Retriever(embedder=embedder, vector_store=vector_store)

        # Agent registry
        self._agents: dict[str, Any] = self._build_agent_registry(shared_retriever)

        # Dependency-injected or singleton store + audit logger
        self._store: ConversationStore = store or get_conversation_store()
        self._audit: AuditLogger = audit_logger or get_audit_logger()

        log.info(
            "orchestrator_initialized",
            agents=list(self._agents.keys()),
        )

    def _build_agent_registry(self, retriever: Retriever) -> dict[str, Any]:
        """Instantiate all agents with shared retriever."""
        return {
            "triage": TriageAgent(retriever=retriever),
            "technical": TechnicalAgent(retriever=retriever),
            "billing": BillingAgent(retriever=retriever),
            "escalation": EscalationAgent(retriever=retriever),
        }

    # ------------------------------------------------------------------
    # Session management (delegates to ConversationStore)
    # ------------------------------------------------------------------

    def create_session(self) -> ConversationSession:
        """Create a new conversation session and return it."""
        session = ConversationSession()
        self._store.create(
            conversation_id=session.conversation_id,
            trace_id=session.trace_id,
        )
        # Overwrite the store's default with our typed session
        self._store.save(session)

        self._audit.log_session_event(
            event_type="session_created",
            trace_id=session.trace_id,
            conversation_id=session.conversation_id,
        )

        log.info(
            "session_created",
            conversation_id=session.conversation_id,
            trace_id=session.trace_id,
        )
        return session

    def get_session(self, conversation_id: str) -> ConversationSession | None:
        """Retrieve an existing session by ID."""
        return self._store.get(conversation_id)  # type: ignore[return-value]

    def get_history(self, conversation_id: str) -> list[Message]:
        """Return the full conversation history for a session."""
        return self._store.get_history(conversation_id)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process_message(
        self,
        conversation_id: str,
        user_message: str,
    ) -> dict[str, Any]:
        """
        Process a customer message through the state machine.

        Complete flow:
        1. Load and validate session
        2. Append user message to history
        3. Determine target agent from current state
        4. Build AgentInput (with handover_context if applicable)
        5. Invoke agent with triple-fallback chain
        6. If handover needed: build HandoverPayload + write to audit log
        7. Transition state machine + log transition
        8. Append agent response to history
        9. Return typed response dict

        Args:
            conversation_id: ID of the active conversation session.
            user_message: The customer's latest message.

        Returns:
            Dict with response, ticket_id, state, agent_name, trace_id, citations.

        Raises:
            ConversationNotFoundError: If conversation_id is not found.
        """
        session: ConversationSession = self._store.get_or_raise(conversation_id)  # type: ignore
        trace_id = session.trace_id

        log.info(
            "message_received",
            conversation_id=conversation_id,
            trace_id=trace_id,
            state=session.state,
            current_agent=session.current_agent,
            message_preview=user_message[:100],
        )

        # Step 1: Append user message to history
        user_msg = Message(role="user", content=user_message, agent=None)
        session.history.append(user_msg)

        # Step 2: Build agent input
        agent_input = AgentInput(
            message=user_message,
            conversation_history=session.history[:-1],  # history before this message
            extracted_entities=session.extracted_entities.copy(),
            trace_id=trace_id,
            handover_context=session.handover_context,
            customer_id=session.extracted_entities.get("customer_id"),
        )

        # Step 3: Invoke agent with fallback
        target_agent_key = self._determine_agent_key(session)
        agent_output = self._invoke_with_fallback(
            session=session,
            agent_input=agent_input,
            target_agent_key=target_agent_key,
            trace_id=trace_id,
        )

        # Step 4: Merge extracted entities
        if agent_output.extracted_entities:
            session.extracted_entities.update(agent_output.extracted_entities)

        # Step 5: Ticket ID capture
        ticket_id_from_output = agent_output.metadata.get("ticket_id")
        if ticket_id_from_output and not session.ticket_id:
            session.ticket_id = ticket_id_from_output

        # Step 6: Determine transition + build HandoverPayload if needed
        old_state = session.state
        old_agent = session.current_agent
        new_state, new_agent = self._compute_next_state(session, agent_output)

        if new_agent != old_agent or new_state != old_state:
            payload = self._build_and_audit_handover(
                session=session,
                agent_output=agent_output,
                source_agent=old_agent,
                target_agent=new_agent,
                new_state=new_state,
                trace_id=trace_id,
            )
            # Inject the handover context into session for the receiving agent
            session.handover_context = payload.to_context_prompt()
        else:
            # Same agent continues — clear one-shot handover context
            session.handover_context = None

        # Step 7: Apply state transition
        self._apply_state_transition(
            session=session,
            old_state=old_state,
            new_state=new_state,
            old_agent=old_agent,
            new_agent=new_agent,
            reason=agent_output.escalation_reason or agent_output.suggested_next_agent or "normal_flow",
            trace_id=trace_id,
        )

        # Step 8: Append agent response to history
        session.history.append(
            Message(
                role="assistant",
                content=agent_output.response,
                agent=agent_output.agent_name,
            )
        )

        # Step 9: Persist updated session
        self._store.save(session)

        log.info(
            "message_processed",
            conversation_id=conversation_id,
            trace_id=trace_id,
            new_state=new_state,
            new_agent=new_agent,
            kb_miss=agent_output.kb_miss,
            should_escalate=agent_output.should_escalate,
            ticket_id=session.ticket_id,
        )

        return {
            "response": agent_output.response,
            "agent_name": agent_output.agent_name,
            "state": new_state,
            "conversation_id": conversation_id,
            "trace_id": trace_id,
            "citations": agent_output.citations,
            "kb_miss": agent_output.kb_miss,
            "ticket_id": session.ticket_id,
            "metadata": agent_output.metadata,
        }

    # ------------------------------------------------------------------
    # State machine logic
    # ------------------------------------------------------------------

    def _determine_agent_key(self, session: ConversationSession) -> str:
        """Map current session state to the agent key that should handle next message."""
        state = session.state

        if state == ConversationState.TRIAGE.value:
            return "triage"
        elif state == ConversationState.ESCALATED.value:
            return "escalation"
        elif state in (
            ConversationState.SPECIALIST.value,
            ConversationState.HANDOVER.value,
        ):
            return session.current_agent
        else:
            return "triage"

    def _compute_next_state(
        self,
        session: ConversationSession,
        output: AgentOutput,
    ) -> tuple[str, str]:
        """
        Determine (new_state, new_agent_key) from agent output.

        Transition matrix:
        | Source                  | Condition                     | Next state  | Next agent     |
        |-------------------------|-------------------------------|-------------|----------------|
        | triage                  | should_escalate               | ESCALATED   | escalation     |
        | triage                  | suggested_next_agent          | SPECIALIST  | suggested      |
        | triage                  | (no routing)                  | TRIAGE      | triage         |
        | specialist              | should_escalate               | ESCALATED   | escalation     |
        | specialist              | suggested_next_agent ≠ self   | HANDOVER    | suggested      |
        | specialist              | normal flow                   | SPECIALIST  | same           |
        | escalation              | always                        | ESCALATED   | escalation     |
        """
        current_state = session.state
        current_agent = session.current_agent

        # Escalation always stays ESCALATED
        if current_agent == "escalation" or output.agent_name == self._agents["escalation"].name:
            return ConversationState.ESCALATED.value, "escalation"

        # Triage routing
        if current_state == ConversationState.TRIAGE.value:
            if output.should_escalate:
                session.extracted_entities["escalation_reason"] = (
                    output.escalation_reason or "triage_escalation"
                )
                session.extracted_entities["sentiment"] = (
                    output.metadata.get("sentiment", "neutral")
                )
                return ConversationState.ESCALATED.value, "escalation"
            if output.suggested_next_agent and output.suggested_next_agent != "triage":
                return ConversationState.SPECIALIST.value, output.suggested_next_agent
            return ConversationState.TRIAGE.value, "triage"

        # Specialist routing
        if output.should_escalate:
            session.extracted_entities["escalation_reason"] = (
                output.escalation_reason or "specialist_escalation"
            )
            return ConversationState.ESCALATED.value, "escalation"

        if (
            output.suggested_next_agent
            and output.suggested_next_agent != current_agent
            and output.suggested_next_agent in self._agents
        ):
            return ConversationState.HANDOVER.value, output.suggested_next_agent

        return ConversationState.SPECIALIST.value, current_agent

    # ------------------------------------------------------------------
    # Handover payload construction and audit
    # ------------------------------------------------------------------

    def _build_and_audit_handover(
        self,
        session: ConversationSession,
        agent_output: AgentOutput,
        source_agent: str,
        target_agent: str,
        new_state: str,
        trace_id: str,
    ) -> HandoverPayload:
        """
        Build a HandoverPayload, acknowledge it immediately (source side),
        write it to the audit log, and attach it to the session.
        """
        priority = self._infer_priority(session, agent_output)
        sentiment: str = session.extracted_entities.get("sentiment", "neutral")
        reason = (
            agent_output.escalation_reason
            or agent_output.suggested_next_agent
            or "agent_handover"
        )

        payload = build_handover_payload(
            conversation_id=session.conversation_id,
            trace_id=trace_id,
            source_agent=source_agent,
            target_agent=target_agent,
            reason=reason,
            conversation_history=session.history.copy(),
            extracted_entities=session.extracted_entities.copy(),
            agent_output=agent_output,
            priority=priority,  # type: ignore[arg-type]
            sentiment=sentiment,  # type: ignore[arg-type]
            ticket_id=session.ticket_id,
        )

        # Acknowledge from source side (receiving agent will re-acknowledge)
        payload = payload.acknowledge()

        # Write to audit log
        try:
            self._audit.log_handover(payload)
        except Exception as exc:
            # Audit failure is critical but must not block the customer response
            log.error(
                "handover_audit_write_failed",
                trace_id=trace_id,
                handover_id=payload.handover_id,
                error=str(exc),
            )

        # Attach serialised payload to session for complete audit trail
        session.handover_payloads.append(payload.to_audit_dict())

        log.info(
            "handover_payload_built",
            trace_id=trace_id,
            handover_id=payload.handover_id,
            source_agent=source_agent,
            target_agent=target_agent,
            reason=reason,
            priority=priority,
        )

        return payload

    def _infer_priority(
        self,
        session: ConversationSession,
        output: AgentOutput,
    ) -> str:
        """Infer handover priority from agent output metadata and session entities."""
        # If escalation agent set priority in metadata, respect it
        if output.metadata.get("priority"):
            return output.metadata["priority"]

        sentiment = session.extracted_entities.get("sentiment", "neutral")
        reason = output.escalation_reason or ""

        if reason in ("potential_fraud_detected",) or sentiment == "angry":
            return "urgent"
        if reason in ("billing_authority_exceeded", "customer_requested_manager") or sentiment == "frustrated":
            return "high"
        if reason in ("kb_miss_no_relevant_content",):
            return "medium"
        return "medium"

    # ------------------------------------------------------------------
    # State transition application and audit
    # ------------------------------------------------------------------

    def _apply_state_transition(
        self,
        session: ConversationSession,
        old_state: str,
        new_state: str,
        old_agent: str,
        new_agent: str,
        reason: str,
        trace_id: str,
    ) -> None:
        """Apply new state + agent to session and log the transition."""
        session.state = new_state
        session.current_agent = new_agent

        if old_state != new_state or old_agent != new_agent:
            transition = {
                "from_state": old_state,
                "to_state": new_state,
                "from_agent": old_agent,
                "to_agent": new_agent,
                "reason": reason,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": trace_id,
            }
            session.state_transitions.append(transition)

            # Write to audit log
            try:
                self._audit.log_state_transition(
                    trace_id=trace_id,
                    conversation_id=session.conversation_id,
                    from_state=old_state,
                    to_state=new_state,
                    from_agent=old_agent,
                    to_agent=new_agent,
                    reason=reason,
                )
            except Exception as exc:
                log.error("state_transition_audit_failed", trace_id=trace_id, error=str(exc))

            log.info(
                "state_transition",
                trace_id=trace_id,
                conversation_id=session.conversation_id,
                from_state=old_state,
                to_state=new_state,
                from_agent=old_agent,
                to_agent=new_agent,
                reason=reason,
            )

    # ------------------------------------------------------------------
    # Agent invocation with triple-fallback
    # ------------------------------------------------------------------

    def _invoke_with_fallback(
        self,
        session: ConversationSession,
        agent_input: AgentInput,
        target_agent_key: str,
        trace_id: str,
    ) -> AgentOutput:
        """
        Invoke the target agent. On failure, chain: target → Triage → Escalation → hard response.
        """
        # Primary attempt
        try:
            output = self._agents[target_agent_key].handle(agent_input)
            log.info("agent_success", trace_id=trace_id, agent=target_agent_key)
            return output
        except Exception as exc:
            log.error(
                "agent_failed",
                trace_id=trace_id,
                agent=target_agent_key,
                error=str(exc),
            )

        # Fallback 1: Triage (if we weren't already trying triage)
        if target_agent_key != "triage":
            try:
                log.info("fallback_attempting_triage", trace_id=trace_id)
                fallback_input = agent_input.model_copy(
                    update={"handover_context": "Previous agent encountered an error. Rerouting."}
                )
                output = self._agents["triage"].handle(fallback_input)
                log.info("triage_fallback_success", trace_id=trace_id)
                return output
            except Exception as exc:
                log.error("triage_fallback_failed", trace_id=trace_id, error=str(exc))

        # Fallback 2: Escalation
        try:
            log.info("fallback_attempting_escalation", trace_id=trace_id)
            esc_entities = {
                **agent_input.extracted_entities,
                "escalation_reason": "system_error_automatic_fallback",
                "sentiment": "frustrated",
            }
            esc_input = agent_input.model_copy(
                update={
                    "extracted_entities": esc_entities,
                    "handover_context": (
                        "The support system encountered a technical error and "
                        "has automatically escalated to ensure you receive help."
                    ),
                }
            )
            output = self._agents["escalation"].handle(esc_input)
            log.info("escalation_fallback_success", trace_id=trace_id)
            return output
        except Exception as exc:
            log.error("escalation_fallback_failed", trace_id=trace_id, error=str(exc))

        # Fallback 3: Hard-coded guaranteed safe response
        log.error(
            "all_fallbacks_exhausted",
            trace_id=trace_id,
            conversation_id=session.conversation_id,
        )
        return AgentOutput(
            response=(
                "I sincerely apologize — our support system encountered an unexpected error. "
                f"Please contact support@clouddash.io directly and mention trace ID: {trace_id}. "
                "Our team will prioritize your case immediately."
            ),
            agent_name="system_fallback",
            trace_id=trace_id,
            should_escalate=True,
            escalation_reason="all_fallbacks_exhausted",
        )
