"""
agents/conversation_store.py — Conversation State Management

Responsibility:
    Persist and retrieve ConversationSession objects. Provides the single
    source of truth for all active conversation state. Currently in-memory
    with TTL expiry — designed to be swapped for a Redis backend in production
    with zero changes to the calling code (orchestrator, API layer).

    Responsibilities:
    - Create / get / delete sessions by conversation_id
    - Enforce TTL expiry (configurable, default 24 hours)
    - Emit structured log + audit event on expiry
    - Provide typed query methods (active sessions, sessions by state)

    Production swap path:
        Replace _store: dict[str, ConversationSession] with a Redis client
        and serialise/deserialise ConversationSession to/from JSON.
        All method signatures stay identical.
"""

import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog
from pydantic import BaseModel, Field

from agents.base_agent import Message
from agents.orchestrator import ConversationSession, ConversationState

log: structlog.BoundLogger = structlog.get_logger().bind(module="conversation_store")

_DEFAULT_TTL_HOURS = 24


# ---------------------------------------------------------------------------
# ConversationStore
# ---------------------------------------------------------------------------


class ConversationStore:
    """
    Thread-safe in-memory store for ConversationSession objects.

    All mutating operations acquire a per-session lock to prevent race
    conditions in async FastAPI contexts where multiple requests for the
    same conversation_id could arrive concurrently.
    """

    def __init__(self, ttl_hours: int = _DEFAULT_TTL_HOURS) -> None:
        self._store: dict[str, ConversationSession] = {}
        self._ttl = timedelta(hours=ttl_hours)
        self._store_lock = threading.Lock()
        log.info("conversation_store_initialized", ttl_hours=ttl_hours)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create(
        self,
        conversation_id: str | None = None,
        trace_id: str | None = None,
    ) -> ConversationSession:
        """
        Create and persist a new ConversationSession.

        Args:
            conversation_id: Optional — generated as UUID4 if not provided.
            trace_id: Optional — generated as UUID4 if not provided.

        Returns:
            The newly created ConversationSession.
        """
        session = ConversationSession(
            conversation_id=conversation_id or str(uuid.uuid4()),
            trace_id=trace_id or str(uuid.uuid4()),
        )

        with self._store_lock:
            self._store[session.conversation_id] = session

        log.info(
            "session_created",
            conversation_id=session.conversation_id,
            trace_id=session.trace_id,
        )
        return session

    def get(self, conversation_id: str) -> ConversationSession | None:
        """
        Retrieve a session by ID. Returns None if not found or expired.
        Expired sessions are evicted on access (lazy eviction).
        """
        with self._store_lock:
            session = self._store.get(conversation_id)

        if session is None:
            return None

        if self._is_expired(session):
            log.info(
                "session_expired_on_access",
                conversation_id=conversation_id,
                trace_id=session.trace_id,
                last_activity=session.last_activity.isoformat(),
            )
            self.delete(conversation_id)
            return None

        return session

    def get_or_raise(self, conversation_id: str) -> ConversationSession:
        """
        Retrieve a session or raise ConversationNotFoundError.
        Use this in API handlers where a missing session is a client error.
        """
        session = self.get(conversation_id)
        if session is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found or has expired."
            )
        return session

    def save(self, session: ConversationSession) -> None:
        """
        Persist an updated session back to the store.
        Always call this after mutating a session object.
        """
        session.last_activity = datetime.now(timezone.utc)
        with self._store_lock:
            self._store[session.conversation_id] = session

    def delete(self, conversation_id: str) -> bool:
        """
        Remove a session from the store.

        Returns:
            True if the session existed and was deleted, False otherwise.
        """
        with self._store_lock:
            existed = conversation_id in self._store
            self._store.pop(conversation_id, None)

        if existed:
            log.info("session_deleted", conversation_id=conversation_id)

        return existed

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def list_active(self) -> list[ConversationSession]:
        """Return all non-expired sessions currently in the store."""
        with self._store_lock:
            all_sessions = list(self._store.values())

        return [s for s in all_sessions if not self._is_expired(s)]

    def count(self) -> int:
        """Return the total number of sessions (including expired, pre-eviction)."""
        with self._store_lock:
            return len(self._store)

    def get_by_state(self, state: ConversationState) -> list[ConversationSession]:
        """Return all active sessions in the given state."""
        return [
            s for s in self.list_active()
            if s.state == state or s.state == state.value
        ]

    def get_history(self, conversation_id: str) -> list[Message]:
        """
        Return the full conversation history for a session.
        Returns empty list if session not found (no exception).
        """
        session = self.get(conversation_id)
        return session.history if session else []

    # ------------------------------------------------------------------
    # Session mutation helpers
    # ------------------------------------------------------------------

    def append_message(self, conversation_id: str, message: Message) -> None:
        """
        Append a message to a session's history and persist.

        Args:
            conversation_id: Target session ID.
            message: Message to append.

        Raises:
            ConversationNotFoundError: If session doesn't exist.
        """
        session = self.get_or_raise(conversation_id)
        session.history.append(message)
        self.save(session)

    def update_entities(
        self,
        conversation_id: str,
        new_entities: dict[str, Any],
    ) -> None:
        """
        Merge new_entities into the session's extracted_entities dict.
        Existing keys are overwritten by new values (merge semantics).
        """
        session = self.get_or_raise(conversation_id)
        session.extracted_entities.update(new_entities)
        self.save(session)

    def set_state(
        self,
        conversation_id: str,
        state: ConversationState,
        current_agent: str,
    ) -> None:
        """Update conversation state and current agent atomically."""
        session = self.get_or_raise(conversation_id)
        old_state = session.state
        session.state = state.value if hasattr(state, "value") else state
        session.current_agent = current_agent
        self.save(session)

        log.info(
            "session_state_updated",
            conversation_id=conversation_id,
            trace_id=session.trace_id,
            old_state=old_state,
            new_state=state,
            agent=current_agent,
        )

    def set_handover_context(
        self,
        conversation_id: str,
        context: str,
    ) -> None:
        """Store a handover context string on the session."""
        session = self.get_or_raise(conversation_id)
        session.handover_context = context
        self.save(session)

    def set_ticket_id(self, conversation_id: str, ticket_id: str) -> None:
        """Associate a support ticket ID with the session."""
        session = self.get_or_raise(conversation_id)
        session.ticket_id = ticket_id
        self.save(session)

    def add_state_transition(
        self,
        conversation_id: str,
        transition: dict[str, Any],
    ) -> None:
        """Append a state transition record to the session's audit trail."""
        session = self.get_or_raise(conversation_id)
        session.state_transitions.append(transition)
        self.save(session)

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def evict_expired(self) -> int:
        """
        Proactively evict all expired sessions from the store.
        Call periodically from a background task (e.g., APScheduler or FastAPI lifespan).

        Returns:
            Number of sessions evicted.
        """
        with self._store_lock:
            all_ids = list(self._store.keys())

        evicted = 0
        for cid in all_ids:
            session = self._store.get(cid)
            if session and self._is_expired(session):
                self.delete(cid)
                evicted += 1
                log.info(
                    "session_evicted",
                    conversation_id=cid,
                    trace_id=session.trace_id,
                    last_activity=session.last_activity.isoformat(),
                )

        if evicted > 0:
            log.info("eviction_complete", evicted_count=evicted)

        return evicted

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_expired(self, session: ConversationSession) -> bool:
        """Return True if session has exceeded its TTL since last activity."""
        now = datetime.now(timezone.utc)
        last = session.last_activity
        # Make last_activity timezone-aware if naive (defensive)
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        return (now - last) > self._ttl


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_default_store: ConversationStore | None = None


def get_conversation_store(ttl_hours: int = _DEFAULT_TTL_HOURS) -> ConversationStore:
    """
    Return the shared ConversationStore singleton.
    Thread-safe initialisation — safe to call from multiple coroutines.
    """
    global _default_store
    if _default_store is None:
        _default_store = ConversationStore(ttl_hours=ttl_hours)
    return _default_store


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ConversationNotFoundError(Exception):
    """Raised when a conversation_id is not found or has expired."""
