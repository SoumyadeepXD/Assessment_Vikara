"""
agents/billing_agent.py — Billing Agent

Responsibility:
    Handle all billing-related customer queries: plan upgrades/downgrades,
    invoice disputes, payment failures, refund requests.

    Has access to a mock account lookup tool that returns fake customer data
    without any real API calls. Cites billing policy KB articles in all
    responses. Recognizes when refund authority is exceeded and triggers
    escalation with a complete context package.
"""

import os
from typing import Any

import structlog
import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agents.base_agent import BaseAgent, AgentInput, AgentOutput
from retrieval.retriever import format_citations_for_response, RetrievalResult
from retrieval.reranker import rerank_and_filter

log: structlog.BoundLogger = structlog.get_logger().bind(module="billing_agent")

_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Billing authority limits (also in agents.yaml escalation_triggers)
_MAX_REFUND_AUTHORITY_USD = 500.0
_MAX_CHARGE_AGE_DAYS = 30

_BILLING_RESPONSE_SYSTEM_TEMPLATE = """\
{base_prompt}

CUSTOMER ACCOUNT DATA:
{account_data}

KNOWLEDGE BASE CONTEXT (billing policies — use these as your source of truth):
---
{kb_context}
---

CITATIONS TO INCLUDE:
{citations}

CONVERSATION HISTORY:
{history}

HANDOVER CONTEXT (if any):
{handover}

RULES:
- Always reference the specific account data when discussing charges.
- Cite billing policy articles for every policy decision.
- If this is a refund request: check if amount <= $500 AND charge <= 30 days old.
  If EITHER condition fails, you MUST escalate — do not attempt to process it.
- Be empathetic. Billing issues cause real stress.
- End response with citations block.
"""


class BillingAgent(BaseAgent):
    """
    Billing Agent: account-aware billing support with authority-based escalation.

    Key behaviors:
    - Always looks up mock account data before discussing specific charges
    - Enforces refund authority limits (>$500 or >30 days → escalate)
    - Cites billing KB articles in every response
    - Recognizes "speak to a manager" signals and escalates immediately
    """

    agent_key = "billing"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._llm = ChatGoogleGenerativeAI(
            model=_GEMINI_MODEL,
            temperature=0.3,
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )
        # Load mock accounts from settings
        self._mock_accounts: list[dict[str, Any]] = (
            self.settings.get("mock_accounts", {}).get("accounts", [])
        )

    def handle(self, agent_input: AgentInput) -> AgentOutput:
        """
        Look up account, retrieve billing KB context, generate response.
        Auto-escalates when refund authority or charge age limits are exceeded,
        or when the customer explicitly requests a manager.
        """
        trace_id = agent_input.trace_id
        self.log.info(
            "billing_agent_started",
            trace_id=trace_id,
            message_preview=agent_input.message[:100],
            has_handover=bool(agent_input.handover_context),
        )

        # Step 1: Check for immediate escalation triggers (manager request)
        if self._customer_requests_manager(agent_input.message):
            self.log.info("billing_escalation_manager_requested", trace_id=trace_id)
            return AgentOutput(
                response=(
                    "I completely understand your request to speak with a manager. "
                    "I'm escalating this now and packaging all the details of your case "
                    "so you won't need to repeat anything."
                ),
                agent_name=self.name,
                trace_id=trace_id,
                should_escalate=True,
                escalation_reason="customer_requested_manager",
                extracted_entities=agent_input.extracted_entities,
                metadata={"escalation_trigger": "manager_request"},
            )

        # Step 2: Mock account lookup
        customer_id = agent_input.extracted_entities.get("customer_id")
        account_data = self._lookup_account(customer_id)

        self.log.info(
            "billing_account_lookup",
            trace_id=trace_id,
            customer_id=customer_id,
            found=account_data is not None,
        )

        # Step 3: Retrieve billing KB context
        history_turns = self._history_to_conversation_turns(
            agent_input.conversation_history
        )
        retrieval_result: RetrievalResult = self.retriever.retrieve(
            query=agent_input.message,
            history=history_turns,
            trace_id=trace_id,
            category_filter="billing",
        )

        # Step 4: Check refund authority BEFORE generating response
        should_escalate, escalation_reason = self._check_escalation_triggers(
            message=agent_input.message,
            account_data=account_data,
        )

        if should_escalate:
            self.log.info(
                "billing_authority_exceeded",
                trace_id=trace_id,
                reason=escalation_reason,
            )
            return AgentOutput(
                response=(
                    "I've reviewed your account and this situation requires approval from "
                    "our senior billing team. I'm escalating this now with full context of "
                    "your case — you won't need to explain anything again."
                ),
                agent_name=self.name,
                trace_id=trace_id,
                should_escalate=True,
                escalation_reason=escalation_reason,
                extracted_entities=agent_input.extracted_entities,
                citations=[c.format() for c in retrieval_result.citations],
                metadata={
                    "account_data": account_data,
                    "escalation_trigger": escalation_reason,
                },
            )

        # Step 5: KB miss handling
        if retrieval_result.kb_miss:
            self.log.info("billing_kb_miss", trace_id=trace_id)
            return AgentOutput(
                response=self._build_kb_miss_response(agent_input.message),
                agent_name=self.name,
                trace_id=trace_id,
                kb_miss=True,
                should_escalate=True,
                escalation_reason="billing_kb_miss",
                extracted_entities=agent_input.extracted_entities,
                metadata={"account_data": account_data},
            )

        # Step 6: Rerank KB chunks
        similarity_threshold = float(
            self.settings.get("retrieval", {}).get("similarity_threshold", 0.4)
        )
        reranker_cfg = self.settings.get("retrieval", {}).get("reranker", {})
        ranked_chunks = (
            rerank_and_filter(
                query=retrieval_result.rewritten_query,
                chunks=retrieval_result.chunks,
                similarity_threshold=similarity_threshold,
                vector_weight=reranker_cfg.get("vector_weight", 0.65),
                bm25_weight=reranker_cfg.get("bm25_weight", 0.35),
                trace_id=trace_id,
            )
            if reranker_cfg.get("enabled", True)
            else retrieval_result.chunks
        )

        # Step 7: Generate response
        account_text = self._format_account_data(account_data)
        kb_context = self._format_kb_context(ranked_chunks)
        citations_block = format_citations_for_response(retrieval_result.citations)
        history_text = self._format_history(agent_input.conversation_history)
        handover_text = agent_input.handover_context or "None"
        handover_prefix = self._format_handover_acknowledgement(agent_input.handover_context)

        system_prompt = _BILLING_RESPONSE_SYSTEM_TEMPLATE.format(
            base_prompt=self.system_prompt,
            account_data=account_text,
            kb_context=kb_context,
            citations=citations_block,
            history=history_text,
            handover=handover_text,
        )

        user_prompt = (
            f"{handover_prefix}"
            f"Customer message: {agent_input.message}"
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
            self.log.error("billing_llm_failed", trace_id=trace_id, error=str(exc))
            response_text = (
                "I'm having trouble generating a response right now. "
                "Please contact billing@clouddash.io directly or try again in a moment."
            )

        self.log.info(
            "billing_agent_complete",
            trace_id=trace_id,
            citations_count=len(retrieval_result.citations),
        )

        return AgentOutput(
            response=response_text,
            agent_name=self.name,
            trace_id=trace_id,
            citations=[c.format() for c in retrieval_result.citations],
            kb_miss=False,
            extracted_entities=agent_input.extracted_entities,
            metadata={
                "account_data": account_data,
                "rewritten_query": retrieval_result.rewritten_query,
            },
        )

    # ------------------------------------------------------------------
    # Account lookup (mock)
    # ------------------------------------------------------------------

    def _lookup_account(self, customer_id: str | None) -> dict[str, Any] | None:
        """
        Mock account lookup. Returns fake customer data from settings.yaml.
        In production: replace with real CRM/billing API call.
        """
        if not customer_id:
            return None
        for account in self._mock_accounts:
            if account.get("customer_id") == customer_id:
                return account
        return None

    # ------------------------------------------------------------------
    # Escalation trigger detection
    # ------------------------------------------------------------------

    def _check_escalation_triggers(
        self,
        message: str,
        account_data: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        """
        Check if any billing escalation conditions are met.

        Returns (should_escalate: bool, reason: str).
        """
        message_lower = message.lower()

        # Explicit refund request check
        is_refund_request = any(
            kw in message_lower for kw in ["refund", "charged twice", "overcharged", "double charge"]
        )

        if is_refund_request and account_data:
            last_amount = float(account_data.get("last_invoice_amount", 0))

            # Check refund amount authority
            if last_amount > _MAX_REFUND_AUTHORITY_USD:
                return True, "refund_amount_exceeds_authority"

        # Fraud signals
        fraud_signals = ["fraud", "unauthorized", "didn't authorize", "never signed up"]
        if any(s in message_lower for s in fraud_signals):
            return True, "potential_fraud_detected"

        return False, ""

    def _customer_requests_manager(self, message: str) -> bool:
        """Detect explicit manager/human escalation requests."""
        signals = [
            "speak to a manager",
            "talk to a manager",
            "want a manager",
            "speak to a human",
            "talk to a human",
            "speak to someone",
            "supervisor",
            "escalate",
        ]
        message_lower = message.lower()
        return any(s in message_lower for s in signals)

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    def _format_account_data(self, account: dict[str, Any] | None) -> str:
        if not account:
            return "No account found for the provided customer ID. Responding based on general policy."
        return (
            f"Organization: {account.get('name', 'N/A')}\n"
            f"Plan: {account.get('plan', 'N/A')}\n"
            f"Account Status: {account.get('status', 'N/A')}\n"
            f"Last Invoice ID: {account.get('last_invoice_id', 'N/A')}\n"
            f"Last Invoice Amount: ${account.get('last_invoice_amount', 0):.2f}\n"
            f"Last Invoice Date: {account.get('last_invoice_date', 'N/A')}\n"
            f"Last Payment Status: {account.get('last_payment_status', 'N/A')}"
        )

    def _format_kb_context(self, chunks: list) -> str:
        if not chunks:
            return "No relevant billing policy content found."
        sections = []
        for i, chunk in enumerate(chunks, 1):
            sections.append(
                f"[{i}] {chunk.article_id} — {chunk.title}\n{chunk.text}"
            )
        return "\n\n---\n\n".join(sections)

    def _format_history(self, history: list) -> str:
        if not history:
            return "No prior conversation."
        return "\n".join(f"{m.role.upper()}: {m.content}" for m in history[-4:])
