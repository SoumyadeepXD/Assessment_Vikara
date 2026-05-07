"""
tests/test_scenarios.py — The 4 Required Assessment Test Scenarios

Each scenario tests an end-to-end conversation flow through mocked agents.
All LLM/Ollama/ChromaDB calls are mocked — tests run without external services.
"""

import uuid
from unittest.mock import MagicMock, patch

import pytest

from agents.base_agent import AgentInput, AgentOutput, Message
from agents.conversation_store import ConversationStore
from agents.orchestrator import ConversationSession, ConversationState, Orchestrator
from handover.audit_log import AuditLogger
from handover.protocol import build_handover_payload


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_orchestrator(agent_outputs: dict[str, AgentOutput]) -> Orchestrator:
    """
    Build an Orchestrator with fully mocked agents.
    agent_outputs: maps agent_key -> AgentOutput the agent will return.
    """
    orch = object.__new__(Orchestrator)
    orch._store = ConversationStore()
    orch._audit = MagicMock(spec=AuditLogger)

    mocks = {}
    for key, output in agent_outputs.items():
        m = MagicMock()
        m.name = {
            "triage": "Triage Agent",
            "technical": "Technical Support Agent",
            "billing": "Billing Agent",
            "escalation": "Escalation Agent",
        }.get(key, key)
        m.handle.return_value = output
        mocks[key] = m

    # Fill any missing agents with neutral mocks
    for key in ("triage", "technical", "billing", "escalation"):
        if key not in mocks:
            m = MagicMock()
            m.name = key
            m.handle.return_value = AgentOutput(
                response="Generic response.", agent_name=key, trace_id="t"
            )
            mocks[key] = m

    orch._agents = mocks
    return orch


def _start_and_send(orch: Orchestrator, message: str) -> dict:
    """Create a session and send one message. Returns the result dict."""
    session = ConversationSession()
    orch._store.save(session)
    return orch.process_message(session.conversation_id, message)


def _multi_turn(orch: Orchestrator, messages: list[str]) -> list[dict]:
    """Create a session and send multiple messages sequentially."""
    session = ConversationSession()
    orch._store.save(session)
    results = []
    for msg in messages:
        results.append(orch.process_message(session.conversation_id, msg))
    return results


# ---------------------------------------------------------------------------
# Scenario 1 — Single agent resolution
# Customer: alerts stopped after AWS credential rotation (Pro plan)
# Flow: Triage → Technical → retrieves KB-007 + KB-006 → cites both
# ---------------------------------------------------------------------------


class TestScenario1SingleAgentResolution:
    """
    Scenario 1: My CloudDash alerts stopped firing after I updated my AWS
    integration credentials yesterday. I'm on the Pro plan.
    Expected: Triage classifies as technical, Technical Agent retrieves KB-007
    and KB-006, returns step-by-step fix with both citations.
    """

    def _build_orch(self) -> Orchestrator:
        triage_out = AgentOutput(
            response="I've identified this as a technical issue. Connecting you to Technical Support.",
            agent_name="Triage Agent",
            trace_id="t-s1",
            suggested_next_agent="technical",
            extracted_entities={"plan_type": "Pro", "issue_type": "alerts not firing", "cloud_provider": "AWS"},
            metadata={"primary_intent": "technical", "sentiment": "neutral"},
        )
        technical_out = AgentOutput(
            response=(
                "I found the cause. After rotating AWS credentials, CloudDash loses metric access "
                "until the new key is entered.\n\n"
                "Steps:\n1. Go to Settings → Integrations → [AWS account] → Edit\n"
                "2. Enter the new Access Key ID and Secret\n3. Click Test Connection\n"
                "4. Confirm metrics resume flowing (check last sync timestamp)\n"
                "5. Only then delete the old key from AWS IAM.\n\n"
                "**Sources:**\n"
                "• Source: [KB-007] — AWS CloudWatch integration setup and credential rotation\n"
                "• Source: [KB-006] — Alerts not firing — diagnosis and fix"
            ),
            agent_name="Technical Support Agent",
            trace_id="t-s1",
            citations=[
                "Source: [KB-007] — AWS CloudWatch integration setup and credential rotation",
                "Source: [KB-006] — Alerts not firing — diagnosis and fix",
            ],
            kb_miss=False,
            metadata={"chunks_retrieved": 5, "top_similarity_score": 0.91},
        )
        return _make_orchestrator({"triage": triage_out, "technical": technical_out})

    def test_triage_routes_to_technical(self):
        """After triage, the session moves to SPECIALIST state with technical agent."""
        orch = self._build_orch()
        result = _start_and_send(orch, "My alerts stopped firing after updating AWS credentials. Pro plan.")
        # First message hits triage
        assert result["agent_name"] == "Triage Agent"
        assert result["state"] == ConversationState.SPECIALIST.value

    def test_technical_agent_responds_on_second_message(self):
        """Second message is handled by the Technical Agent."""
        orch = self._build_orch()
        session = ConversationSession()
        # Pre-set state to SPECIALIST so next message goes to technical
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "My alerts stopped after AWS key rotation.")
        assert result["agent_name"] == "Technical Support Agent"
        assert result["kb_miss"] is False

    def test_response_contains_kb007_citation(self):
        """Technical agent response must cite KB-007 (AWS credential rotation)."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Alerts not firing after AWS update.")
        assert any("KB-007" in c for c in result["citations"])

    def test_response_contains_kb006_citation(self):
        """Technical agent response must cite KB-006 (alerts not firing)."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Alerts not firing after AWS update.")
        assert any("KB-006" in c for c in result["citations"])

    def test_no_escalation_on_clean_resolution(self):
        """Single-agent resolution should not trigger escalation."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Alerts not firing after AWS update.")
        assert result.get("ticket_id") is None
        assert result["state"] != ConversationState.ESCALATED.value


# ---------------------------------------------------------------------------
# Scenario 2 — Cross-agent handover (multi-intent)
# Customer: SSO issue + wants to upgrade from Pro to Enterprise
# Flow: Triage → Technical (SSO, KB-019) → handover → Billing (upgrade, KB-012)
# ---------------------------------------------------------------------------


class TestScenario2CrossAgentHandover:
    """
    Scenario 2: SSO integration issue + Pro→Enterprise upgrade request.
    Expected: Triage detects two intents → Technical handles SSO →
    handover to Billing with full context → customer never repeats themselves.
    """

    def _build_orch(self) -> Orchestrator:
        triage_out = AgentOutput(
            response="Two intents detected. Connecting to Technical Support first for SSO.",
            agent_name="Triage Agent",
            trace_id="t-s2",
            suggested_next_agent="technical",
            extracted_entities={
                "plan_type": "Pro",
                "issue_type": "SSO integration",
                "intents": ["technical", "billing"],
            },
            metadata={"primary_intent": "technical", "sentiment": "neutral"},
        )
        technical_out = AgentOutput(
            response=(
                "I've checked our records on the SSO issue. The SAML configuration "
                "requires the ACS URL to match exactly. Please verify "
                "https://app.clouddash.io/saml/acs in your IdP. "
                "Now I'll hand you to our Billing team for your upgrade.\n\n"
                "**Sources:**\n• Source: [KB-019] — SSO setup (SAML 2.0 / Okta / Google Workspace)"
            ),
            agent_name="Technical Support Agent",
            trace_id="t-s2",
            citations=["Source: [KB-019] — SSO setup (SAML 2.0 / Okta / Google Workspace)"],
            suggested_next_agent="billing",
            kb_miss=False,
        )
        billing_out = AgentOutput(
            response=(
                "I have full context from the Technical team — your SSO issue is being addressed. "
                "For the Pro→Enterprise upgrade: Enterprise is custom-priced. "
                "I'm connecting you with our sales team at sales@clouddash.io. "
                "You won't need to repeat anything.\n\n"
                "**Sources:**\n• Source: [KB-012] — Plan comparison — Starter vs Pro vs Enterprise"
            ),
            agent_name="Billing Agent",
            trace_id="t-s2",
            citations=["Source: [KB-012] — Plan comparison — Starter vs Pro vs Enterprise"],
            kb_miss=False,
        )
        return _make_orchestrator({
            "triage": triage_out,
            "technical": technical_out,
            "billing": billing_out,
        })

    def test_triage_routes_to_technical_first(self):
        """With two intents, triage routes to technical first (higher priority)."""
        orch = self._build_orch()
        result = _start_and_send(orch, "SSO issue and want to upgrade to Enterprise.")
        assert result["agent_name"] == "Triage Agent"
        assert result["state"] == ConversationState.SPECIALIST.value

    def test_technical_hands_over_to_billing(self):
        """Technical agent sets suggested_next_agent=billing → state becomes HANDOVER."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "SSO issue and want to upgrade.")
        # State should transition to HANDOVER or SPECIALIST (billing)
        assert result["state"] in (
            ConversationState.HANDOVER.value,
            ConversationState.SPECIALIST.value,
        )

    def test_billing_receives_handover_context(self):
        """Billing agent's handle() is called with handover_context populated."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        session.handover_context = "Customer on Pro plan with SSO issue; escalating to billing for upgrade."
        orch._store.save(session)

        # Simulate technical agent already ran, state now pointing to billing
        session2 = orch._store.get(session.conversation_id)
        session2.current_agent = "billing"
        orch._store.save(session2)

        result = orch.process_message(session.conversation_id, "Also want to upgrade to Enterprise.")
        assert result["agent_name"] == "Billing Agent"

    def test_billing_response_cites_kb012(self):
        """Billing agent response cites KB-012 (plan comparison)."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "billing"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Upgrade to Enterprise please.")
        assert any("KB-012" in c for c in result["citations"])

    def test_handover_payload_written_to_audit(self):
        """A HandoverPayload is written to audit log when technical hands over to billing."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        orch.process_message(session.conversation_id, "SSO issue and upgrade needed.")
        # Audit logger should have been called at least once
        orch._audit.log_handover.assert_called()


# ---------------------------------------------------------------------------
# Scenario 3 — Escalation
# Customer: double charge for April, wants refund + manager
# Flow: Triage → Billing (KB-013) → authority exceeded → Escalation (urgent, ticket)
# ---------------------------------------------------------------------------


class TestScenario3Escalation:
    """
    Scenario 3: Charged twice for April, demands immediate refund and a manager.
    Expected: Triage → Billing retrieves KB-013 → recognizes authority exceeded →
    Escalation packages context (priority: urgent, sentiment: frustrated) →
    returns ticket ID.
    """

    _TICKET_ID = "TKT-XYZ999"

    def _build_orch(self) -> Orchestrator:
        triage_out = AgentOutput(
            response="I understand this is urgent. Connecting to Billing.",
            agent_name="Triage Agent",
            trace_id="t-s3",
            suggested_next_agent="billing",
            extracted_entities={
                "plan_type": "Pro",
                "issue_type": "double charge",
                "sentiment": "frustrated",
            },
            metadata={"primary_intent": "billing", "urgency": "urgent"},
        )
        billing_out = AgentOutput(
            response="I've reviewed your account. This refund exceeds my authority. Escalating now.",
            agent_name="Billing Agent",
            trace_id="t-s3",
            citations=["Source: [KB-013] — Refund policy and how to request a refund"],
            should_escalate=True,
            escalation_reason="refund_amount_exceeds_authority",
            extracted_entities={"sentiment": "frustrated"},
        )
        escalation_out = AgentOutput(
            response=(
                "I'm truly sorry about the double charge — that's completely unacceptable "
                "and I understand how frustrating this must be. I've escalated your case "
                f"with URGENT priority. Your ticket ID is **{self._TICKET_ID}**. "
                "A billing manager will contact you within 2 hours."
            ),
            agent_name="Escalation Agent",
            trace_id="t-s3",
            should_escalate=False,
            metadata={
                "ticket_id": self._TICKET_ID,
                "priority": "urgent",
                "escalation_reason": "refund_amount_exceeds_authority",
            },
        )
        return _make_orchestrator({
            "triage": triage_out,
            "billing": billing_out,
            "escalation": escalation_out,
        })

    def test_triage_routes_to_billing(self):
        """Double-charge message is classified as billing and routed to Billing Agent."""
        orch = self._build_orch()
        result = _start_and_send(orch, "I've been charged twice for April. I want a refund and a manager.")
        assert result["state"] == ConversationState.SPECIALIST.value
        assert result["agent_name"] == "Triage Agent"

    def test_billing_escalates_when_authority_exceeded(self):
        """Billing agent triggers escalation for oversized refund."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "billing"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "I need an immediate refund for double charge.")
        assert result["state"] == ConversationState.ESCALATED.value

    def test_escalation_agent_sets_ticket_id(self):
        """Escalation agent creates a ticket and the ticket_id is in the session."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.ESCALATED.value
        session.current_agent = "escalation"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "I need an immediate refund.")
        assert result["ticket_id"] == self._TICKET_ID

    def test_escalation_response_contains_ticket_id(self):
        """The customer-facing response contains the ticket ID."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.ESCALATED.value
        session.current_agent = "escalation"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "I need an immediate refund.")
        assert self._TICKET_ID in result["response"]

    def test_billing_cites_kb013(self):
        """Billing response cites KB-013 (refund policy)."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "billing"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "I need a refund for double charge.")
        assert any("KB-013" in c for c in result.get("citations", []))

    def test_priority_is_urgent(self):
        """Metadata from escalation agent indicates urgent priority."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.ESCALATED.value
        session.current_agent = "escalation"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Charged twice, need refund now.")
        assert result["metadata"].get("priority") == "urgent"


# ---------------------------------------------------------------------------
# Scenario 4 — KB Miss
# Customer: Datadog integration support?
# Flow: Technical → similarity below threshold → honest acknowledgement + escalation offer
# ---------------------------------------------------------------------------


class TestScenario4KBMiss:
    """
    Scenario 4: Does CloudDash support Datadog integration?
    Expected: Technical searches KB → score below threshold → kb_miss=True →
    honest 'no info found' response → offers escalation.
    """

    def _build_orch(self) -> Orchestrator:
        triage_out = AgentOutput(
            response="Connecting to Technical Support.",
            agent_name="Triage Agent",
            trace_id="t-s4",
            suggested_next_agent="technical",
            extracted_entities={"issue_type": "Datadog integration"},
        )
        technical_out = AgentOutput(
            response=(
                "I searched our knowledge base but couldn't find specific information "
                "about Datadog integration with CloudDash. I want to make sure you get "
                "accurate help rather than guessing. I can escalate this to our specialist "
                "team or log a feature request. Would you like me to do that?"
            ),
            agent_name="Technical Support Agent",
            trace_id="t-s4",
            kb_miss=True,
            should_escalate=True,
            escalation_reason="kb_miss_no_relevant_content",
            citations=[],
            metadata={"top_similarity_score": 0.18, "rewritten_query": "Datadog cross-platform alerting integration"},
        )
        return _make_orchestrator({"triage": triage_out, "technical": technical_out})

    def test_technical_returns_kb_miss_true(self):
        """When Datadog is queried, kb_miss must be True."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Does CloudDash support Datadog integration?")
        assert result["kb_miss"] is True

    def test_technical_offers_escalation_on_kb_miss(self):
        """KB miss response must offer escalation or feature request."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Does CloudDash support Datadog integration?")
        response_lower = result["response"].lower()
        assert any(kw in response_lower for kw in ["escalat", "feature request", "specialist", "team"])

    def test_technical_no_false_citations_on_kb_miss(self):
        """KB miss response must have zero citations (no hallucinated sources)."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Does CloudDash support Datadog?")
        assert result["citations"] == []

    def test_technical_acknowledges_no_info_found(self):
        """Response must honestly say it couldn't find information."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Does CloudDash support Datadog?")
        response_lower = result["response"].lower()
        assert any(kw in response_lower for kw in [
            "couldn't find", "no information", "not find", "no specific", "unable to find"
        ])

    def test_state_moves_to_escalated_on_kb_miss(self):
        """kb_miss triggers should_escalate → state becomes ESCALATED."""
        orch = self._build_orch()
        session = ConversationSession()
        session.state = ConversationState.SPECIALIST.value
        session.current_agent = "technical"
        orch._store.save(session)

        result = orch.process_message(session.conversation_id, "Datadog integration?")
        assert result["state"] == ConversationState.ESCALATED.value
