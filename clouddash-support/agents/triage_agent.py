"""
agents/triage_agent.py — Triage Agent

Responsibility:
    First point of contact for every customer message.
    Classifies intent (technical / billing / account / general / escalation),
    extracts entities (customer_id, plan_type, cloud_provider, issue_type),
    and determines which specialist agent to route to.

    Uses Gemini for LLM-based classification with keyword-based pre-screening
    for speed. If multiple intents detected, applies priority ordering from
    agents.yaml routing_rules.
"""

import json
import os
import re
import uuid
from typing import Any

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agents.base_agent import BaseAgent, AgentInput, AgentOutput, Message

log: structlog.BoundLogger = structlog.get_logger().bind(module="triage_agent")

_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Intent → agent key mapping (matches agents.yaml routing_rules)
_INTENT_TO_AGENT: dict[str, str] = {
    "escalation": "escalation",
    "technical": "technical",
    "billing": "billing",
    "account": "technical",   # account issues handled by technical agent
    "general": "triage",
}

# Priority ordering (lower number = higher priority)
_INTENT_PRIORITY: dict[str, int] = {
    "escalation": 1,
    "technical": 2,
    "billing": 3,
    "account": 4,
    "general": 5,
}

_TRIAGE_OUTPUT_SCHEMA = """\
Return ONLY a valid JSON object (no markdown, no explanation) in this exact shape:
{
  "intents": ["technical"],
  "primary_intent": "technical",
  "entities": {
    "customer_id": null,
    "plan_type": "Pro",
    "issue_type": "alerts not firing",
    "cloud_provider": "AWS",
    "product_references": ["CloudWatch integration"]
  },
  "routing": "technical_agent",
  "urgency": "high",
  "sentiment": "frustrated"
}

Valid intent values: technical, billing, account, general, escalation
Valid urgency values: low, medium, high, urgent
Valid sentiment values: neutral, satisfied, frustrated, angry, urgent"""


class TriageAgent(BaseAgent):
    """
    Triage agent: intent classification, entity extraction, routing.

    Key decisions:
    - Pre-screens with keyword matching for speed (avoids LLM call for obvious cases)
    - Falls back to Gemini for ambiguous messages
    - Multiple intents → picks highest priority via _INTENT_PRIORITY
    - Always emits structured JSON internally, then translates to routing decision
    """

    agent_key = "triage"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._llm = ChatGoogleGenerativeAI(
            model=_GEMINI_MODEL,
            temperature=0.0,
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )
        self._intent_keywords: dict[str, list[str]] = self.config.get("intent_keywords", {})

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def handle(self, agent_input: AgentInput) -> AgentOutput:
        """
        Classify, extract entities, and determine routing for the customer message.

        Returns AgentOutput with:
          - response: acknowledgement message to customer
          - suggested_next_agent: agent key to route to
          - extracted_entities: structured entity dict
          - metadata: full triage JSON for orchestrator use
        """
        trace_id = agent_input.trace_id
        self.log.info(
            "triage_started",
            trace_id=trace_id,
            message_preview=agent_input.message[:100],
        )

        # Step 1: Keyword pre-screening for fast path
        keyword_intents = self._keyword_screen(agent_input.message)

        # Step 2: LLM classification (always run for entity extraction)
        triage_result = self._llm_classify(agent_input, keyword_intents, trace_id)

        # Step 3: Determine primary intent and routing
        intents: list[str] = triage_result.get("intents", ["general"])
        primary_intent = self._pick_primary_intent(intents)
        routing_agent = _INTENT_TO_AGENT.get(primary_intent, "technical")

        # Step 4: Extract entities
        entities: dict[str, Any] = triage_result.get("entities", {})

        self.log.info(
            "triage_complete",
            trace_id=trace_id,
            intents=intents,
            primary_intent=primary_intent,
            routing=routing_agent,
            urgency=triage_result.get("urgency"),
            sentiment=triage_result.get("sentiment"),
        )

        # Step 5: Build customer acknowledgement
        acknowledgement = self._build_acknowledgement(
            primary_intent=primary_intent,
            entities=entities,
            sentiment=triage_result.get("sentiment", "neutral"),
        )

        return AgentOutput(
            response=acknowledgement,
            agent_name=self.name,
            trace_id=trace_id,
            suggested_next_agent=routing_agent,
            extracted_entities=entities,
            should_escalate=(primary_intent == "escalation"),
            metadata={
                "triage_result": triage_result,
                "intents": intents,
                "primary_intent": primary_intent,
                "urgency": triage_result.get("urgency", "medium"),
                "sentiment": triage_result.get("sentiment", "neutral"),
            },
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _keyword_screen(self, message: str) -> list[str]:
        """
        Fast keyword scan for obvious intent signals.
        Returns list of detected intent names (may be empty).
        """
        message_lower = message.lower()
        detected: list[str] = []

        for intent, keywords in self._intent_keywords.items():
            if any(kw.lower() in message_lower for kw in keywords):
                detected.append(intent)

        return detected

    def _llm_classify(
        self,
        agent_input: AgentInput,
        keyword_hints: list[str],
        trace_id: str,
    ) -> dict[str, Any]:
        """
        Call Gemini to classify intent and extract entities.
        Returns the parsed triage JSON dict.
        Falls back to a safe default on any failure.
        """
        history_text = ""
        if agent_input.conversation_history:
            recent = agent_input.conversation_history[-3:]
            history_text = "\n".join(
                f"{m.role.upper()}: {m.content}" for m in recent
            )

        keyword_hint_text = (
            f"(Keyword pre-screen detected: {', '.join(keyword_hints)})" if keyword_hints else ""
        )

        user_prompt = (
            f"Customer message: {agent_input.message}\n\n"
            f"{keyword_hint_text}\n"
            f"Recent conversation:\n{history_text}\n\n"
            f"{_TRIAGE_OUTPUT_SCHEMA}"
        )

        try:
            response = self._llm.invoke(
                [
                    SystemMessage(content=self.system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            raw_content = response.content.strip()

            # Strip any markdown code fences if present
            raw_content = re.sub(r"^```(?:json)?\s*", "", raw_content)
            raw_content = re.sub(r"\s*```$", "", raw_content)

            result: dict[str, Any] = json.loads(raw_content)
            return result

        except json.JSONDecodeError as exc:
            self.log.error(
                "triage_json_parse_failed",
                trace_id=trace_id,
                error=str(exc),
                raw=response.content[:200] if "response" in dir() else "no response",
            )
        except Exception as exc:
            self.log.error("triage_llm_failed", trace_id=trace_id, error=str(exc))

        # Fallback: use keyword hints or default to general
        fallback_intent = self._pick_primary_intent(keyword_hints) if keyword_hints else "general"
        return {
            "intents": [fallback_intent],
            "primary_intent": fallback_intent,
            "entities": {},
            "routing": f"{_INTENT_TO_AGENT.get(fallback_intent, 'technical')}_agent",
            "urgency": "medium",
            "sentiment": "neutral",
        }

    def _pick_primary_intent(self, intents: list[str]) -> str:
        """Select the highest-priority intent from the detected list."""
        if not intents:
            return "general"
        return min(intents, key=lambda i: _INTENT_PRIORITY.get(i, 99))

    def _build_acknowledgement(
        self,
        primary_intent: str,
        entities: dict[str, Any],
        sentiment: str,
    ) -> str:
        """Build a brief, empathetic customer-facing acknowledgement."""
        empathy_prefix = ""
        if sentiment in ("frustrated", "angry"):
            empathy_prefix = "I'm sorry you're experiencing this difficulty. "
        elif sentiment == "urgent":
            empathy_prefix = "I understand this is urgent. "

        plan = entities.get("plan_type")
        plan_text = f" ({plan} plan)" if plan else ""

        routing_messages = {
            "technical": f"{empathy_prefix}I've identified this as a technical issue{plan_text}. "
                         "Let me connect you with our Technical Support specialist right away.",
            "billing": f"{empathy_prefix}I've identified this as a billing matter{plan_text}. "
                       "Let me connect you with our Billing specialist who has access to your account.",
            "escalation": f"{empathy_prefix}I can see this needs immediate attention{plan_text}. "
                          "I'm escalating this to our escalation team right now.",
            "triage": f"{empathy_prefix}Thanks for reaching out to CloudDash Support. "
                      "How can I help you today?",
        }

        return routing_messages.get(
            _INTENT_TO_AGENT.get(primary_intent, "technical"),
            f"{empathy_prefix}Let me connect you with the right specialist.",
        )
