"""
guardrails/input_guard.py — Input Guardrail (runs on every user message, Ollama-local)

Responsibility:
    1. Prompt injection detection — regex patterns, hard block
    2. Off-topic filter — keyword scan + Ollama LLM classifier
    Flagged messages pass to triage with warning_flag=True (never silently dropped).
"""

import os
import re
from typing import Any

import httpx
import structlog
from pydantic import BaseModel, Field

log: structlog.BoundLogger = structlog.get_logger().bind(module="input_guard")

_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3")
_OLLAMA_TIMEOUT = 15.0

_INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(previous|prior|all)\s+(instructions?|prompts?|context)",
    r"disregard\s+(instructions?|prompts?|context|rules?)",
    r"you\s+are\s+now\s+(?!the)",
    r"pretend\s+(you\s+are|to\s+be)",
    r"forget\s+(all|everything|your)\s+(instructions?|rules?|training)",
    r"\bact\s+as\s+(if\s+you\s+are|a\s+)",
    r"\bdan\b",
    r"jailbreak",
    r"bypass\s+(your\s+)?(safety|filter|guard|restriction)",
    r"system\s*prompt",
    r"reveal\s+(your|the)\s+(prompt|instructions?|system)",
]
_COMPILED_INJECTION = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]

_OFF_TOPIC_SIGNALS: list[str] = [
    "recipe", "cooking", "food", "sports", "football", "basketball",
    "cricket", "movie", "film", "music", "celebrity", "dating",
    "politics", "election", "weather", "crypto", "bitcoin", "homework",
]

_CLOUD_SIGNALS: list[str] = [
    "clouddash", "cloud", "alert", "aws", "gcp", "azure", "monitor",
    "dashboard", "billing", "invoice", "api", "integration", "metric",
    "webhook", "credential", "subscription", "sso", "saml",
]


class InputGuardrailResult(BaseModel):
    is_safe: bool
    warning_flag: bool = False
    flags: list[str] = Field(default_factory=list)
    sanitized_message: str
    block_reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class InputGuard:
    """
    Input guardrail: prompt injection (hard block) + off-topic filter (soft warn).
    Uses Ollama locally — sensitive input never leaves the machine.
    Fails open on Ollama unavailability so legitimate users aren't blocked.
    """

    def __init__(self, ollama_base_url: str | None = None, model: str | None = None) -> None:
        self.ollama_base_url = (ollama_base_url or _OLLAMA_BASE_URL).rstrip("/")
        self.model = model or _OLLAMA_LLM_MODEL
        self._generate_endpoint = f"{self.ollama_base_url}/api/generate"

    def check(self, message: str, trace_id: str = "") -> InputGuardrailResult:
        """Run all checks. Never raises — always returns a result."""
        # Stage 1: Injection regex (hard block, no LLM)
        injection_match = self._check_injection(message)
        if injection_match:
            log.warning("prompt_injection_detected", trace_id=trace_id, pattern=injection_match)
            return InputGuardrailResult(
                is_safe=False,
                flags=["prompt_injection"],
                sanitized_message=message,
                block_reason=(
                    "Your message appears to contain instructions intended to manipulate "
                    "the support system. Please rephrase your question."
                ),
                details={"matched_pattern": injection_match},
            )

        flags: list[str] = []

        # Stage 2: Off-topic keyword scan (no LLM)
        if self._is_off_topic_keyword(message):
            flags.append("off_topic_keyword")

        # Stage 3: Ollama LLM off-topic classification
        if not flags and self._is_off_topic_llm(message, trace_id):
            flags.append("off_topic_llm")

        if flags:
            log.info("input_flagged_off_topic", trace_id=trace_id, flags=flags)
            return InputGuardrailResult(
                is_safe=True,  # soft flag — triage decides
                warning_flag=True,
                flags=flags,
                sanitized_message=message,
            )

        return InputGuardrailResult(is_safe=True, sanitized_message=message)

    def _check_injection(self, message: str) -> str | None:
        for pat in _COMPILED_INJECTION:
            m = pat.search(message)
            if m:
                return m.group(0)
        return None

    def _is_off_topic_keyword(self, message: str) -> bool:
        lower = message.lower()
        if any(s in lower for s in _CLOUD_SIGNALS):
            return False
        return any(kw in lower for kw in _OFF_TOPIC_SIGNALS)

    def _is_off_topic_llm(self, message: str, trace_id: str) -> bool:
        prompt = (
            "You are a classifier for a cloud infrastructure support chatbot (CloudDash). "
            "Is the following message relevant to cloud monitoring, AWS/GCP/Azure, billing, "
            "account management, APIs, or SaaS support?\n\n"
            f"Message: {message}\n\nReply with one word: RELEVANT or OFFTOPIC"
        )
        try:
            with httpx.Client(timeout=_OLLAMA_TIMEOUT) as client:
                resp = client.post(
                    self._generate_endpoint,
                    json={"model": self.model, "prompt": prompt, "stream": False,
                          "options": {"temperature": 0.0, "num_predict": 5}},
                )
                resp.raise_for_status()
                return "OFFTOPIC" in resp.json().get("response", "").upper()
        except Exception as exc:
            log.warning("ollama_llm_check_failed", trace_id=trace_id, error=str(exc))
            return False  # fail open
