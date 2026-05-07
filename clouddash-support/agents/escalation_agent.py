"""
agents/escalation_agent.py — Escalation Agent

Responsibility:
    Handle cases that AI cannot resolve, customer explicitly requests a human,
    or billing/technical agents hit authority limits.

    Packages a comprehensive HandoverPayload (defined in handover/protocol.py),
    determines priority (low/medium/high/urgent) from conversation sentiment
    and issue type, simulates ticket creation with a ticket ID, and ensures
    the customer always knows the next step and expected response time.

    Never leaves a customer in limbo.
"""

import os
import random
import string
from datetime import datetime, timezone
from typing import Any

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agents.base_agent import BaseAgent, AgentInput, AgentOutput

log: structlog.BoundLogger = structlog.get_logger().bind(module="escalation_agent")

_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Priority → SLA response time mapping (matches agents.yaml)
_PRIORITY_SLA: dict[str, str] = {
    "urgent": "within 2 hours",
    "high": "within 4 hours",
    "medium": "within 24 hours",
    "low": "within 48 hours",
}

_ESCALATION_SYSTEM_TEMPLATE = """\
{base_prompt}

ESCALATION CONTEXT:
- Reason for escalation: {escalation_reason}
- Determined priority: {priority}
- Customer sentiment: {sentiment}
- Ticket ID: {ticket_id}
- SLA response time: {sla}

CONVERSATION SUMMARY FOR CONTEXT:
{context_snapshot}

FULL CONVERSATION HISTORY:
{history}

ACCOUNT DATA (if available):
{account_data}

RULES:
- Lead with genuine empathy (2-3 sentences). Do NOT be robotic.
- Confirm you have captured the full context of their issue.
- Provide the ticket ID clearly: "Your ticket ID is {ticket_id}"
- State exactly when they will hear back: "{sla}"
- Provide a direct contact if available: support@clouddash.io for non-urgent, dedicated line for urgent.
- End on a reassuring, human note.
- Do NOT promise outcomes you can't guarantee.
"""


class EscalationAgent(BaseAgent):
    """
    Escalation Agent: context packaging, priority classification, ticket creation.

    Key behaviors:
    - Classifies priority from sentiment + escalation reason
    - Generates a unique ticket ID (format: TKT-XXXXXX)
    - Builds a HandoverPayload for the human agent
    - Crafts an empathetic, actionable response with clear next steps
    - Logs every escalation to the audit log
    """

    agent_key = "escalation"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._llm = ChatGoogleGenerativeAI(
            model=_GEMINI_MODEL,
            temperature=0.4,  # slightly more natural for empathetic responses
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )

    def handle(self, agent_input: AgentInput) -> AgentOutput:
        """
        Package context, create ticket, generate empathetic escalation response.
        """
        trace_id = agent_input.trace_id
        self.log.info(
            "escalation_agent_started",
            trace_id=trace_id,
            escalation_reason=agent_input.extracted_entities.get("escalation_reason", "unspecified"),
        )

        # Step 1: Determine priority from metadata
        priority = self._classify_priority(
            message=agent_input.message,
            escalation_reason=agent_input.extracted_entities.get("escalation_reason", ""),
            sentiment=agent_input.extracted_entities.get("sentiment", "neutral"),
        )

        # Step 2: Generate unique ticket ID
        ticket_id = self._generate_ticket_id()

        # Step 3: Build context snapshot (2-3 sentence summary for human agent)
        context_snapshot = self._build_context_snapshot(
            agent_input=agent_input,
            priority=priority,
            ticket_id=ticket_id,
        )

        # Step 4: Package HandoverPayload (for audit and human agent)
        handover_payload = self._package_handover(
            agent_input=agent_input,
            ticket_id=ticket_id,
            priority=priority,
            context_snapshot=context_snapshot,
        )

        # Step 5: Log the escalation event
        self._log_escalation_event(handover_payload, ticket_id, priority, trace_id)

        # Step 6: Generate empathetic response with Gemini
        escalation_reason = agent_input.extracted_entities.get("escalation_reason", "escalation requested")
        sentiment = agent_input.extracted_entities.get("sentiment", "neutral")
        account_data = agent_input.extracted_entities.get("account_data", {})
        sla = _PRIORITY_SLA.get(priority, "within 24 hours")

        system_prompt = _ESCALATION_SYSTEM_TEMPLATE.format(
            base_prompt=self.system_prompt,
            escalation_reason=escalation_reason,
            priority=priority,
            sentiment=sentiment,
            ticket_id=ticket_id,
            sla=sla,
            context_snapshot=context_snapshot,
            history=self._format_history(agent_input.conversation_history),
            account_data=self._format_account_data(account_data),
        )

        handover_prefix = self._format_handover_acknowledgement(agent_input.handover_context)
        user_prompt = (
            f"{handover_prefix}"
            f"Customer message: {agent_input.message}\n\n"
            f"Generate the escalation response now."
        )

        try:
            llm_response = self._llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            response_text = llm_response.content.strip()
        except Exception as exc:
            self.log.error("escalation_llm_failed", trace_id=trace_id, error=str(exc))
            # Fallback — always give customer a ticket ID even if LLM fails
            response_text = self._build_fallback_response(ticket_id, priority, sla)

        self.log.info(
            "escalation_complete",
            trace_id=trace_id,
            ticket_id=ticket_id,
            priority=priority,
        )

        return AgentOutput(
            response=response_text,
            agent_name=self.name,
            trace_id=trace_id,
            extracted_entities=agent_input.extracted_entities,
            metadata={
                "ticket_id": ticket_id,
                "priority": priority,
                "context_snapshot": context_snapshot,
                "handover_payload": handover_payload,
                "escalation_reason": escalation_reason,
            },
        )

    # ------------------------------------------------------------------
    # Priority classification
    # ------------------------------------------------------------------

    def _classify_priority(
        self,
        message: str,
        escalation_reason: str,
        sentiment: str,
    ) -> str:
        """
        Determine priority level based on escalation reason, sentiment, and message content.
        Logic mirrors the agents.yaml priority determination rules.
        """
        message_lower = message.lower()

        # Urgent signals
        urgent_signals = [
            "data loss", "security", "breach", "outage", "completely down",
            "fraud", "immediately", "urgent", "charged twice", "double charge",
        ]
        if any(s in message_lower for s in urgent_signals):
            return "urgent"

        if escalation_reason in ("potential_fraud_detected", "refund_amount_exceeds_authority"):
            return "urgent"

        # High signals
        if sentiment in ("angry", "frustrated") or escalation_reason == "customer_requested_manager":
            return "high"

        high_signals = ["not working", "broken", "failed", "critical", "production"]
        if any(s in message_lower for s in high_signals):
            return "high"

        # Medium signals
        if escalation_reason in ("billing_authority_exceeded", "kb_miss_no_relevant_content"):
            return "medium"

        # Default to medium for AI-escalations without strong signals
        return "medium"

    # ------------------------------------------------------------------
    # Ticket creation (simulated)
    # ------------------------------------------------------------------

    def _generate_ticket_id(self) -> str:
        """Generate a unique support ticket ID in format TKT-XXXXXX."""
        suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
        return f"TKT-{suffix}"

    # ------------------------------------------------------------------
    # Context packaging
    # ------------------------------------------------------------------

    def _build_context_snapshot(
        self,
        agent_input: AgentInput,
        priority: str,
        ticket_id: str,
    ) -> str:
        """
        Build a 2-3 sentence context summary for the receiving human agent.
        Distils the entire conversation into actionable context.
        """
        entities = agent_input.extracted_entities
        plan = entities.get("plan_type", "unknown plan")
        issue_type = entities.get("issue_type", "support issue")
        cloud = entities.get("cloud_provider", "")
        escalation_reason = entities.get("escalation_reason", "")

        cloud_text = f" on {cloud}" if cloud else ""
        reason_text = f" Escalation reason: {escalation_reason}." if escalation_reason else ""

        return (
            f"Customer on the {plan} plan reported a {issue_type}{cloud_text}. "
            f"The AI support system was unable to fully resolve this and escalated with priority: {priority}.{reason_text} "
            f"Full conversation history attached to ticket {ticket_id}."
        )

    def _package_handover(
        self,
        agent_input: AgentInput,
        ticket_id: str,
        priority: str,
        context_snapshot: str,
    ) -> dict[str, Any]:
        """
        Build the handover payload dict (mirrors HandoverPayload Pydantic model).
        Full model is defined in handover/protocol.py.
        """
        return {
            "trace_id": agent_input.trace_id,
            "ticket_id": ticket_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_agent": "escalation_agent",
            "target_agent": "human_support_agent",
            "reason": agent_input.extracted_entities.get("escalation_reason", "escalation requested"),
            "conversation_history": [m.model_dump() for m in agent_input.conversation_history],
            "extracted_entities": agent_input.extracted_entities,
            "context_snapshot": context_snapshot,
            "priority": priority,
            "sentiment": agent_input.extracted_entities.get("sentiment", "neutral"),
        }

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_escalation_event(
        self,
        payload: dict[str, Any],
        ticket_id: str,
        priority: str,
        trace_id: str,
    ) -> None:
        """Write structured escalation event to the audit log."""
        self.log.info(
            "escalation_ticket_created",
            trace_id=trace_id,
            ticket_id=ticket_id,
            priority=priority,
            reason=payload.get("reason"),
            sentiment=payload.get("sentiment"),
            history_length=len(payload.get("conversation_history", [])),
        )

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    def _format_history(self, history: list) -> str:
        if not history:
            return "No prior conversation."
        return "\n".join(
            f"{m.role.upper()} ({m.agent or 'unknown'}): {m.content}"
            for m in history
        )

    def _format_account_data(self, account: Any) -> str:
        if not account or not isinstance(account, dict):
            return "No account data available."
        return (
            f"Org: {account.get('name', 'N/A')} | "
            f"Plan: {account.get('plan', 'N/A')} | "
            f"Status: {account.get('status', 'N/A')} | "
            f"Last Invoice: ${account.get('last_invoice_amount', 0):.2f} on {account.get('last_invoice_date', 'N/A')}"
        )

    def _build_fallback_response(self, ticket_id: str, priority: str, sla: str) -> str:
        """Guaranteed fallback response if LLM call fails — customer always gets a ticket ID."""
        return (
            f"I sincerely apologize for the difficulty you're experiencing. "
            f"I've escalated your case to our human support team with priority: {priority.upper()}. "
            f"Your support ticket ID is **{ticket_id}**. "
            f"A member of our team will reach out to you {sla}. "
            f"You can also reach us directly at support@clouddash.io, "
            f"referencing your ticket ID for faster service."
        )
