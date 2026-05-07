"""
agents/base_agent.py — Abstract Base Agent

Responsibility:
    Define the contract all CloudDash agents must fulfill.
    Provides shared infrastructure: config loading, retriever access,
    structured logging with trace_id, and the abstract handle() method.
    All specialist agents inherit from BaseAgent and implement handle().
"""

import os
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import structlog
import yaml
from pydantic import BaseModel, Field

from retrieval.retriever import ConversationTurn, RetrievalResult, Retriever
from retrieval.embedder import OllamaEmbedder
from retrieval.vector_store import VectorStore

log: structlog.BoundLogger = structlog.get_logger().bind(module="base_agent")

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
_AGENTS_CONFIG_PATH = _CONFIG_DIR / "agents.yaml"
_SETTINGS_CONFIG_PATH = _CONFIG_DIR / "settings.yaml"


# ---------------------------------------------------------------------------
# Shared message/context models
# ---------------------------------------------------------------------------


class Message(BaseModel):
    """A single conversation message."""

    role: str = Field(..., description="'user' or 'assistant'")
    content: str
    agent: str | None = Field(default=None, description="Which agent produced this message")


class AgentInput(BaseModel):
    """Standardised input passed to every agent's handle() method."""

    message: str = Field(..., description="The current user message")
    conversation_history: list[Message] = Field(default_factory=list)
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    handover_context: str | None = Field(
        default=None,
        description="2-3 sentence context summary from the previous agent (if handed over)",
    )
    customer_id: str | None = None


class AgentOutput(BaseModel):
    """Standardised output returned by every agent's handle() method."""

    response: str = Field(..., description="The natural language response to send to the customer")
    agent_name: str
    trace_id: str
    citations: list[str] = Field(default_factory=list, description="List of citation strings")
    suggested_next_agent: str | None = Field(
        default=None,
        description="If set, the orchestrator should route to this agent next",
    )
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    kb_miss: bool = False
    should_escalate: bool = Field(
        default=False,
        description="True when this agent determines escalation is needed",
    )
    escalation_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML config file and return its contents as a dict."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError as exc:
        raise RuntimeError(f"Config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise RuntimeError(f"Invalid YAML in {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# BaseAgent
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """
    Abstract base class for all CloudDash support agents.

    Subclasses must:
      1. Set `agent_key` class variable matching the key in agents.yaml
      2. Implement `handle(agent_input: AgentInput) -> AgentOutput`

    Provides:
      - self.config: agent-specific config dict from agents.yaml
      - self.settings: full settings.yaml dict
      - self.retriever: pre-built Retriever instance (shared across agents)
      - self.log: structlog logger pre-bound with agent name
    """

    agent_key: str = ""  # Override in subclasses, e.g. "technical"

    def __init__(
        self,
        retriever: Retriever | None = None,
        embedder: OllamaEmbedder | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        if not self.agent_key:
            raise ValueError(f"{self.__class__.__name__} must define agent_key.")

        self._agents_config = _load_yaml(_AGENTS_CONFIG_PATH)
        self.settings = _load_yaml(_SETTINGS_CONFIG_PATH)

        agents_map: dict[str, Any] = self._agents_config.get("agents", {})
        if self.agent_key not in agents_map:
            raise ValueError(
                f"Agent key '{self.agent_key}' not found in agents.yaml. "
                f"Available keys: {list(agents_map.keys())}"
            )

        self.config: dict[str, Any] = agents_map[self.agent_key]
        self.name: str = self.config["name"]
        self.system_prompt: str = self.config["system_prompt"].strip()

        # Retriever is shared — expensive to re-initialise per agent
        if retriever is not None:
            self.retriever = retriever
        else:
            _embedder = embedder or OllamaEmbedder()
            _vector_store = vector_store or VectorStore()
            retrieval_cfg = self.settings.get("retrieval", {})
            self.retriever = Retriever(
                embedder=_embedder,
                vector_store=_vector_store,
                top_k=retrieval_cfg.get("top_k", 5),
                similarity_threshold=retrieval_cfg.get("similarity_threshold", 0.4),
            )

        self.log: structlog.BoundLogger = structlog.get_logger().bind(
            agent=self.agent_key,
            agent_name=self.name,
        )
        self.log.info("agent_initialized", agent_key=self.agent_key)

    @abstractmethod
    def handle(self, agent_input: AgentInput) -> AgentOutput:
        """
        Process the customer's message and return a response.

        Args:
            agent_input: Standardised input containing message, history, entities, trace_id.

        Returns:
            AgentOutput with response text, citations, routing hints, and metadata.
        """
        ...

    # ------------------------------------------------------------------
    # Shared helpers available to all subclasses
    # ------------------------------------------------------------------

    def _history_to_conversation_turns(
        self, history: list[Message]
    ) -> list[ConversationTurn]:
        """Convert Message list to ConversationTurn list for the retriever."""
        return [
            ConversationTurn(role=m.role, content=m.content)
            for m in history
            if m.role in ("user", "assistant")
        ]

    def _format_handover_acknowledgement(self, handover_context: str | None) -> str:
        """
        Build an acknowledgement prefix when this agent received a handover.
        Ensures the customer never needs to repeat themselves.
        """
        if not handover_context:
            return ""
        return (
            f"I have full context from my colleague who was helping you: {handover_context} "
            "You won't need to repeat any of that. "
        )

    def _build_kb_miss_response(self, query: str) -> str:
        """Standard response when the knowledge base has no relevant content."""
        return (
            f"I searched our knowledge base but couldn't find specific information "
            f"about your question: \"{query}\". "
            "I want to make sure you get accurate help rather than guessing. "
            "I can escalate this to our specialist team who can provide a definitive answer, "
            "or log a feature request if this is about functionality we don't currently support. "
            "Would you like me to do that?"
        )
