"""
guardrails/output_guard.py — Output Guardrail (runs on every agent response, Ollama-local)

Responsibility:
    1. PII redaction — mask emails, phone numbers, credit card numbers before sending
    2. Hallucination check — verify key claims are traceable to retrieved KB chunks
    3. Policy guard — replace hardcoded prices not from KB with policy page redirect

    Uses Ollama locally for hallucination check — agent responses never leave the
    machine for this sensitive analysis. Regex handles PII (fast, deterministic).
"""

import os
import re
from typing import Any

import httpx
import structlog
from pydantic import BaseModel, Field

log: structlog.BoundLogger = structlog.get_logger().bind(module="output_guard")

_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3")
_OLLAMA_TIMEOUT = 20.0

# ---------------------------------------------------------------------------
# PII patterns
# ---------------------------------------------------------------------------

_PII_PATTERNS: dict[str, tuple[str, str]] = {
    "email": (
        r"[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}",
        "[EMAIL REDACTED]",
    ),
    "phone": (
        r"(\+\d{1,3}[\s\-\.]?)?\(?\d{3}\)?[\s\-\.]?\d{3}[\s\-\.]?\d{4}",
        "[PHONE REDACTED]",
    ),
    "credit_card": (
        r"\b(?:\d{4}[\s\-]?){3}\d{4}\b",
        "[CARD REDACTED]",
    ),
}

# Pricing patterns that agents should NOT hardcode (redirect to pricing page)
_HARDCODED_PRICE_PATTERN = re.compile(
    r"\$\d+(?:\.\d{2})?\s*(per\s+month|/month|per\s+year|/year|monthly|annually)",
    re.IGNORECASE,
)
_PRICE_REDIRECT = (
    "For current pricing, please visit our pricing page at clouddash.io/pricing "
    "or contact sales@clouddash.io"
)


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


class OutputGuardrailResult(BaseModel):
    """Result of running the output guardrail on an agent response."""

    clean_response: str = Field(..., description="The response after all guards applied")
    pii_redacted: bool = False
    pii_types_found: list[str] = Field(default_factory=list)
    hallucination_risk: bool = False
    hallucination_details: str = ""
    policy_violations_fixed: int = 0
    flags: list[str] = Field(default_factory=list)
    modifications: list[str] = Field(
        default_factory=list,
        description="Human-readable list of changes made to the response",
    )


# ---------------------------------------------------------------------------
# OutputGuard class
# ---------------------------------------------------------------------------


class OutputGuard:
    """
    Output guardrail: PII redaction → hallucination check → policy guard.

    Guards run in order. Each guard operates on the output of the previous,
    so the final clean_response has all guards applied cumulatively.
    """

    def __init__(self, ollama_base_url: str | None = None, model: str | None = None) -> None:
        self.ollama_base_url = (ollama_base_url or _OLLAMA_BASE_URL).rstrip("/")
        self.model = model or _OLLAMA_LLM_MODEL
        self._generate_endpoint = f"{self.ollama_base_url}/api/generate"

    def check(
        self,
        response: str,
        retrieved_chunks: list[str] | None = None,
        trace_id: str = "",
    ) -> OutputGuardrailResult:
        """
        Run all output guards sequentially on the agent response.

        Args:
            response: The raw agent response text.
            retrieved_chunks: KB chunk texts used to generate the response.
                              Used for hallucination checking. Pass [] if not available.
            trace_id: For correlated logging.

        Returns:
            OutputGuardrailResult with the cleaned response and audit details.
        """
        result = OutputGuardrailResult(clean_response=response)

        # Guard 1: PII redaction (regex, always runs)
        result = self._apply_pii_redaction(result, trace_id)

        # Guard 2: Hallucination check (Ollama, skipped if no chunks provided)
        if retrieved_chunks:
            result = self._apply_hallucination_check(result, retrieved_chunks, trace_id)

        # Guard 3: Policy guard — hardcoded pricing (regex, always runs)
        result = self._apply_policy_guard(result, trace_id)

        if result.flags:
            log.info(
                "output_guard_flags",
                trace_id=trace_id,
                flags=result.flags,
                modifications=result.modifications,
            )
        else:
            log.debug("output_guard_clean", trace_id=trace_id)

        return result

    # ------------------------------------------------------------------
    # Guard 1: PII Redaction
    # ------------------------------------------------------------------

    def _apply_pii_redaction(
        self, result: OutputGuardrailResult, trace_id: str
    ) -> OutputGuardrailResult:
        """Replace emails, phone numbers, and credit card numbers with redaction placeholders."""
        text = result.clean_response
        pii_found: list[str] = []

        for pii_type, (pattern, replacement) in _PII_PATTERNS.items():
            redacted, count = re.subn(pattern, replacement, text)
            if count > 0:
                text = redacted
                pii_found.append(pii_type)
                log.info(
                    "pii_redacted",
                    trace_id=trace_id,
                    pii_type=pii_type,
                    count=count,
                )

        if pii_found:
            return result.model_copy(
                update={
                    "clean_response": text,
                    "pii_redacted": True,
                    "pii_types_found": pii_found,
                    "flags": result.flags + ["pii_redacted"],
                    "modifications": result.modifications + [
                        f"Redacted PII: {', '.join(pii_found)}"
                    ],
                }
            )
        return result

    # ------------------------------------------------------------------
    # Guard 2: Hallucination Check (Ollama)
    # ------------------------------------------------------------------

    def _apply_hallucination_check(
        self,
        result: OutputGuardrailResult,
        retrieved_chunks: list[str],
        trace_id: str,
    ) -> OutputGuardrailResult:
        """
        Ask Ollama to verify whether the response's key claims are
        supported by the retrieved KB chunks.

        If hallucination detected, appends an uncertainty marker to the response.
        Does NOT strip content (too aggressive for a prototype) — marks it uncertain.
        Fails open if Ollama unavailable.
        """
        # Only check responses longer than 100 chars (skip short acks)
        if len(result.clean_response) < 100:
            return result

        context = "\n---\n".join(retrieved_chunks[:3])  # use top 3 chunks
        prompt = (
            "You are a fact-checker for a cloud support system. "
            "Given the knowledge base context below, determine if the response "
            "contains any specific technical claims that are NOT supported by the context.\n\n"
            f"KNOWLEDGE BASE CONTEXT:\n{context[:2000]}\n\n"
            f"AGENT RESPONSE:\n{result.clean_response[:1000]}\n\n"
            "Reply with one word: GROUNDED (all claims supported) or UNGROUNDED (claims not in context)"
        )

        try:
            with httpx.Client(timeout=_OLLAMA_TIMEOUT) as client:
                resp = client.post(
                    self._generate_endpoint,
                    json={"model": self.model, "prompt": prompt, "stream": False,
                          "options": {"temperature": 0.0, "num_predict": 10}},
                )
                resp.raise_for_status()
                verdict = resp.json().get("response", "").strip().upper()
                is_ungrounded = "UNGROUNDED" in verdict

                if is_ungrounded:
                    log.warning("hallucination_risk_detected", trace_id=trace_id)
                    uncertainty_note = (
                        "\n\n*Note: Some details in this response may require verification. "
                        "Please confirm with official CloudDash documentation or contact support.*"
                    )
                    return result.model_copy(
                        update={
                            "clean_response": result.clean_response + uncertainty_note,
                            "hallucination_risk": True,
                            "hallucination_details": verdict,
                            "flags": result.flags + ["hallucination_risk"],
                            "modifications": result.modifications + [
                                "Added uncertainty marker due to ungrounded claims"
                            ],
                        }
                    )
        except Exception as exc:
            log.warning("hallucination_check_failed_fail_open", trace_id=trace_id, error=str(exc))

        return result

    # ------------------------------------------------------------------
    # Guard 3: Policy Guard — hardcoded pricing
    # ------------------------------------------------------------------

    def _apply_policy_guard(
        self, result: OutputGuardrailResult, trace_id: str
    ) -> OutputGuardrailResult:
        """
        Replace any hardcoded price amounts (e.g. '$249/month') in the response
        with a redirect to the pricing page. Agents should cite KB-012 for pricing,
        not invent or repeat price strings from memory.
        """
        text = result.clean_response
        cleaned, count = _HARDCODED_PRICE_PATTERN.subn(_PRICE_REDIRECT, text)

        if count > 0:
            log.info("policy_guard_price_replaced", trace_id=trace_id, count=count)
            return result.model_copy(
                update={
                    "clean_response": cleaned,
                    "policy_violations_fixed": result.policy_violations_fixed + count,
                    "flags": result.flags + ["policy_price_replaced"],
                    "modifications": result.modifications + [
                        f"Replaced {count} hardcoded price(s) with pricing page redirect"
                    ],
                }
            )
        return result
