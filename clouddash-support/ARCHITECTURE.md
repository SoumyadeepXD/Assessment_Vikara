# CloudDash Support System — Architecture

## System Overview

A multi-agent AI customer support system built on a typed state machine. Every component is decoupled, testable in isolation, and designed with a clear production upgrade path.

```
Customer Message
      │
      ▼
┌─────────────┐     hard block      ┌──────────────┐
│ InputGuard  │ ──────────────────▶ │  400 response│
│ (Ollama)    │                     └──────────────┘
└──────┬──────┘
       │ safe / warning_flag
       ▼
┌─────────────────────────────────────────────────────┐
│                    Orchestrator                      │
│                  (State Machine)                     │
│                                                      │
│  TRIAGE ──▶ SPECIALIST ──▶ HANDOVER ──▶ ESCALATED  │
│     │            │               │           │      │
│     └────────────┴───────────────┴───────────┘      │
│                        RESOLVED                      │
└──────────────────────────┬──────────────────────────┘
                           │
           ┌───────────────┼────────────────────┐
           ▼               ▼                    ▼
    TriageAgent    TechnicalAgent         BillingAgent
           │          │                      │
           │     ┌────▼────┐           ┌────▼────┐
           │     │Retriever│           │Retriever│
           │     │+Reranker│           │+Account │
           │     └─────────┘           └─────────┘
           │
           └──────────────▶ EscalationAgent
                                  │
                           ┌──────▼──────┐
                           │HandoverPayload│
                           │ + AuditLog  │
                           └─────────────┘
                                  │
                           ┌──────▼──────┐
                           │OutputGuard  │
                           │ (Ollama)    │
                           └─────────────┘
```

---

## State Machine

States and valid transitions:

```
TRIAGE
  │── triage classifies intent ──▶ SPECIALIST (agent assigned)
  │── triage detects escalation ──▶ ESCALATED

SPECIALIST
  │── normal flow ──▶ SPECIALIST (same agent)
  │── multi-intent ──▶ HANDOVER (next specialist)
  │── agent can't resolve ──▶ ESCALATED

HANDOVER
  │── receiving agent loads HandoverPayload ──▶ SPECIALIST

ESCALATED
  │── always stays in ESCALATED (escalation agent handles all follow-ups)
  │── ticket created ──▶ RESOLVED (implicit on ticket generation)

RESOLVED
  └── terminal state
```

Every transition is logged with: `from_state`, `to_state`, `from_agent`, `to_agent`, `reason`, `timestamp`, `trace_id`.

---

## Agent Architecture

All agents inherit from `BaseAgent` (Open/Closed principle):

```python
class BaseAgent(ABC):
    agent_key: str        # matches agents.yaml key
    config: dict          # loaded from agents.yaml
    settings: dict        # loaded from settings.yaml
    retriever: Retriever  # shared instance

    @abstractmethod
    def handle(self, agent_input: AgentInput) -> AgentOutput: ...
```

**Adding a new agent** (e.g. Onboarding Agent):
1. Add block to `config/agents.yaml` with `system_prompt`, `intent_keywords`, `tools`
2. Create `agents/onboarding_agent.py` extending `BaseAgent`, implement `handle()`
3. Register in `orchestrator._build_agent_registry()`
4. Zero changes to orchestrator state machine logic

---

## RAG Pipeline

```
User query
    │
    ▼ (Gemini)
Query Rewriting  ←── last 3 turns of history
    │
    ▼ (Ollama nomic-embed-text)
Embedding
    │
    ▼ (ChromaDB cosine similarity)
Top-K Retrieval (default: 5)
    │
    ▼
Similarity Threshold Filter (default: 0.4)
    │           │
  PASS        FAIL ──▶ kb_miss=True ──▶ honest acknowledgement
    │
    ▼
BM25 + Vector Hybrid Reranking (α=0.65 vector, β=0.35 BM25)
    │
    ▼
Numbered context block injected into LLM prompt
    │
    ▼ (Gemini)
Response with mandatory citations
```

**Citation format:** `Source: [KB-007] — AWS CloudWatch integration setup and credential rotation`

**KB miss threshold:** similarity score < 0.4 → agent honestly says no relevant info found → offers escalation.

---

## Handover Protocol

Every agent-to-agent transition creates a `HandoverPayload`:

```python
class HandoverPayload(BaseModel):
    handover_id: str          # UUID per handover event
    trace_id: str             # conversation-level trace
    conversation_id: str
    timestamp: datetime
    source_agent: str
    target_agent: str
    reason: str               # validated non-empty
    conversation_history: list[Message]
    extracted_entities: dict
    context_snapshot: str     # 2-3 sentence auto-generated summary
    priority: Literal["low", "medium", "high", "urgent"]
    sentiment: Literal["neutral", "satisfied", "frustrated", "angry", "urgent"]
    acknowledged_by_target: bool
    acknowledged_at: datetime | None
```

Rules enforced:
- `reason` validated non-empty at model level (no silent handovers)
- `acknowledge()` returns a new immutable copy (Pydantic model_copy)
- Every payload written to `logs/handover_audit.jsonl` (JSONL, append-only)
- `to_context_prompt()` injected into receiving agent's `handover_context`

---

## Guardrails

### Input Guard (runs before orchestrator)
| Stage | Method | Action on trigger |
|-------|--------|------------------|
| Regex injection scan | Pattern matching | Hard block (HTTP 400) |
| Keyword off-topic | String matching | `warning_flag=True`, forwarded to triage |
| LLM off-topic | Ollama `llama3` | `warning_flag=True`, forwarded to triage |

**Design:** Injection = hard block. Off-topic = soft warn (false positive risk). Never silently drops messages.

### Output Guard (runs after orchestrator)
| Stage | Method | Action |
|-------|--------|--------|
| PII redaction | Regex | Replace with `[EMAIL REDACTED]` etc. |
| Hallucination check | Ollama `llama3` | Append uncertainty marker |
| Policy guard | Regex | Replace hardcoded prices with pricing page redirect |

All guards fail-open (Ollama unavailable → skip that guard, don't block response).

---

## Conversation State Management

`ConversationStore` is the single source of truth for session state:

```
Current: dict[conversation_id → ConversationSession]  (in-memory)
Production swap: Redis (same interface, different backend)
```

TTL: 24 hours from last activity. Lazy eviction on `get()`, proactive on `evict_expired()`.

Session holds: `state`, `current_agent`, `history`, `extracted_entities`, `handover_context`, `ticket_id`, `state_transitions[]`, `handover_payloads[]`.

---

## Key Design Decisions

### Why state machine over LangGraph?
Full visibility into every transition. Each state is unit-testable. No hidden graph state. Simple to explain. LangGraph adds value at scale — overkill for a prototype.

### Why Ollama for guardrails only?
PII and potentially injected prompts must never leave the local machine. Guardrails are also latency-sensitive — local inference is faster for simple classification tasks.

### Why YAML-driven agent config?
Open/Closed principle. Adding a new agent = new YAML block + new class. Orchestrator discovers agents from config. Zero changes to core code.

### Why BM25 + vector hybrid reranking?
Vector search excels at semantic similarity but misses exact keyword matches (error codes, KB IDs, cloud provider names). BM25 recovers these. Hybrid (α=0.65, β=0.35) empirically outperforms either alone for technical support queries.

### Why ChromaDB with cosine space?
Persistent, no server needed for prototype. `hnsw:space=cosine` gives proper similarity scores (0–1). Production: swap to Pinecone or Weaviate (same `VectorStore` interface).

---

## Production Upgrade Path

| Component | Current | Production Swap |
|-----------|---------|-----------------|
| Vector DB | ChromaDB (disk) | Pinecone / Weaviate |
| Session store | In-memory dict | Redis |
| Message queue | Synchronous | SQS / Kafka |
| Observability | structlog JSON | LangSmith / Langfuse |
| Deployment | `uvicorn` | Docker + Kubernetes |
| Rate limiting | None | Per-tenant API gateway |
| Audit log | JSONL file | CloudWatch Logs / Elasticsearch |
