"""
agents/technical_agent.py — Technical Support Agent

Responsibility:
    Handle all technical support queries: alert configuration, AWS/GCP/Azure
    integrations, dashboard issues, API usage, webhook setup, SSO, RBAC.

    Enforces the RAG-first rule: ALWAYS retrieves from KB before generating
    a response. Never answers from model memory alone. Every response cites
    the KB article(s) used. If KB has no relevant content (kb_miss), explicitly
    says so and offers escalation.
"""

import os
from typing import Any

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agents.base_agent import BaseAgent, AgentInput, AgentOutput
from retrieval.retriever import format_citations_for_response, RetrievalResult
from retrieval.reranker import rerank_and_filter

log: structlog.BoundLogger = structlog.get_logger().bind(module="technical_agent")

_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

_RESPONSE_SYSTEM_PROMPT_TEMPLATE = """\
{base_prompt}

KNOWLEDGE BASE CONTEXT (retrieved chunks — use these as your ONLY source of truth):
---
{kb_context}
---

CITATIONS TO INCLUDE (append at the end of your response):
{citations}

CONVERSATION HISTORY (for context):
{history}

HANDOVER CONTEXT (if any):
{handover}

RULES:
- Base your response ONLY on the knowledge base context above.
- If the context doesn't fully answer the question, say so honestly.
- Provide numbered troubleshooting steps where applicable.
- End with the citations block exactly as provided.
- Be concise but complete. Aim for clarity over length.
"""


class TechnicalAgent(BaseAgent):
    """
    Technical Support Agent: RAG-grounded troubleshooting with mandatory citations.

    Flow:
    1. Retrieve relevant KB chunks (with query rewriting using conversation history)
    2. If kb_miss → return honest "no info" response + escalation offer
    3. Apply BM25 reranking for improved precision
    4. Build LLM prompt with retrieved context + citation block
    5. Generate response with Gemini
    6. Return AgentOutput with citations + escalation flag if needed
    """

    agent_key = "technical"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._llm = ChatGoogleGenerativeAI(
            model=_GEMINI_MODEL,
            temperature=0.3,
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )

    def handle(self, agent_input: AgentInput) -> AgentOutput:
        """
        Retrieve KB context, generate a grounded technical response, return with citations.
        """
        trace_id = agent_input.trace_id
        self.log.info(
            "technical_agent_started",
            trace_id=trace_id,
            message_preview=agent_input.message[:100],
            has_handover=bool(agent_input.handover_context),
        )

        # Step 1: Convert history to ConversationTurns for query rewriting
        history_turns = self._history_to_conversation_turns(
            agent_input.conversation_history
        )

        # Step 2: Retrieve from KB (rewrite → embed → search)
        retrieval_result: RetrievalResult = self.retriever.retrieve(
            query=agent_input.message,
            history=history_turns,
            trace_id=trace_id,
        )

        # Step 3: KB miss — honest acknowledgement + escalation offer
        if retrieval_result.kb_miss:
            self.log.info(
                "technical_kb_miss",
                trace_id=trace_id,
                top_score=retrieval_result.top_similarity_score,
                rewritten_query=retrieval_result.rewritten_query,
            )
            return AgentOutput(
                response=self._build_kb_miss_response(agent_input.message),
                agent_name=self.name,
                trace_id=trace_id,
                kb_miss=True,
                should_escalate=True,
                escalation_reason="kb_miss_no_relevant_content",
                metadata={
                    "rewritten_query": retrieval_result.rewritten_query,
                    "top_similarity_score": retrieval_result.top_similarity_score,
                },
            )

        # Step 4: Hybrid reranking for better precision
        similarity_threshold = float(
            self.settings.get("retrieval", {}).get("similarity_threshold", 0.4)
        )
        reranker_cfg = self.settings.get("retrieval", {}).get("reranker", {})
        if reranker_cfg.get("enabled", True):
            ranked_chunks = rerank_and_filter(
                query=retrieval_result.rewritten_query,
                chunks=retrieval_result.chunks,
                similarity_threshold=similarity_threshold,
                vector_weight=reranker_cfg.get("vector_weight", 0.65),
                bm25_weight=reranker_cfg.get("bm25_weight", 0.35),
                trace_id=trace_id,
            )
        else:
            ranked_chunks = retrieval_result.chunks

        # Step 5: Build context string for LLM prompt
        kb_context = self._format_kb_context(ranked_chunks)
        citations_block = format_citations_for_response(retrieval_result.citations)
        history_text = self._format_history(agent_input.conversation_history)
        handover_text = agent_input.handover_context or "None"

        # Step 6: Generate response with Gemini
        system_prompt = _RESPONSE_SYSTEM_PROMPT_TEMPLATE.format(
            base_prompt=self.system_prompt,
            kb_context=kb_context,
            citations=citations_block,
            history=history_text,
            handover=handover_text,
        )

        handover_prefix = self._format_handover_acknowledgement(agent_input.handover_context)

        user_prompt = (
            f"{handover_prefix}"
            f"Customer question: {agent_input.message}"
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
            self.log.error("technical_llm_failed", trace_id=trace_id, error=str(exc))
            response_text = (
                "I retrieved the relevant documentation but encountered an issue generating "
                "your response. Please try again or let me escalate this to our team."
            )

        self.log.info(
            "technical_agent_complete",
            trace_id=trace_id,
            citations_count=len(retrieval_result.citations),
            chunks_used=len(ranked_chunks),
        )

        return AgentOutput(
            response=response_text,
            agent_name=self.name,
            trace_id=trace_id,
            citations=[c.format() for c in retrieval_result.citations],
            kb_miss=False,
            extracted_entities=agent_input.extracted_entities,
            metadata={
                "rewritten_query": retrieval_result.rewritten_query,
                "chunks_retrieved": len(ranked_chunks),
                "top_similarity_score": retrieval_result.top_similarity_score,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _format_kb_context(self, chunks: list) -> str:
        """Format retrieved chunks into a numbered context block for the LLM."""
        if not chunks:
            return "No relevant knowledge base content found."
        sections = []
        for i, chunk in enumerate(chunks, 1):
            sections.append(
                f"[{i}] Source: {chunk.article_id} — {chunk.title}\n"
                f"Similarity: {chunk.similarity_score:.2f}\n"
                f"{chunk.text}"
            )
        return "\n\n---\n\n".join(sections)

    def _format_history(self, history: list) -> str:
        """Format recent conversation history for LLM prompt context."""
        if not history:
            return "No prior conversation."
        recent = history[-4:]
        return "\n".join(f"{m.role.upper()}: {m.content}" for m in recent)
