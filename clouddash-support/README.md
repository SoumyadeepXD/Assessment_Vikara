# CloudDash Support System

A production-grade multi-agent AI customer support system for **CloudDash** — a B2B SaaS platform for real-time cloud infrastructure monitoring, alerting, and cost optimization across AWS, GCP, and Azure.

Built as an AI engineering internship assessment. See `ARCHITECTURE.md` for design decisions.

---

## Stack

| Component | Technology |
|-----------|-----------|
| LLM (agent reasoning) | Google Gemini `gemini-2.0-flash` via LangChain |
| Local LLM (guardrails only) | Ollama `llama3` — sensitive data stays local |
| Embeddings | Ollama `nomic-embed-text` — local, free |
| Vector DB | ChromaDB — persisted to disk, no re-ingestion on restart |
| Framework | LangChain |
| API | FastAPI with async endpoints |
| Config | YAML — all prompts, routing rules, thresholds |
| Logging | structlog — JSON format, `trace_id` on every log line |
| Data models | Pydantic v2 — no dicts at any boundary |

---

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) running locally
- Google Gemini API key

```bash
# Pull required Ollama models
ollama pull nomic-embed-text
ollama pull llama3
```

---

## Setup

```bash
git clone <repo>
cd clouddash-support

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env — add your GEMINI_API_KEY
```

---

## One-time Knowledge Base Ingestion

```bash
python knowledge_base/ingest.py
```

Loads all 20 KB articles → chunks by paragraph (400 tokens, 50-token overlap) → embeds with `nomic-embed-text` → persists to ChromaDB. **Idempotent** — safe to re-run, skips already-ingested articles.

---

## Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

API available at `http://localhost:8000`. Swagger UI at `http://localhost:8000/docs`.

---

## API Endpoints

### `POST /conversation/start`
Create a new support session.
```json
{ "customer_id": "CUST-001" }
```
Returns `conversation_id` + `trace_id`.

### `POST /conversation/message`
Send a message to an active conversation.
```json
{
  "conversation_id": "uuid-here",
  "message": "My alerts stopped firing after rotating AWS credentials."
}
```
Returns agent response, citations, guardrail flags, ticket_id (if escalated).

### `GET /conversation/{id}/history`
Full message history + state machine transition audit trail.

### `GET /health`
Component health check (orchestrator, vector store, Ollama).

---

## Run Tests

```bash
# Unit tests only (no external services needed — all mocked)
pytest tests/ -v

# Specific test file
pytest tests/test_scenarios.py -v
pytest tests/test_retrieval.py -v
pytest tests/test_handover.py -v
```

---

## Project Structure

```
clouddash-support/
├── config/
│   ├── agents.yaml          # system prompts, routing rules, tools per agent
│   └── settings.yaml        # model names, thresholds, mock account data
├── knowledge_base/
│   ├── articles/            # 20 JSON KB articles (KB-001 → KB-020)
│   └── ingest.py            # chunk → embed → ChromaDB
├── retrieval/
│   ├── embedder.py          # Ollama nomic-embed-text wrapper
│   ├── vector_store.py      # ChromaDB typed interface
│   ├── retriever.py         # query rewriting + vector search + citation
│   └── reranker.py          # hybrid BM25 + vector reranking
├── agents/
│   ├── base_agent.py        # abstract base with AgentInput/AgentOutput models
│   ├── triage_agent.py      # intent classification + routing
│   ├── technical_agent.py   # RAG-grounded technical troubleshooting
│   ├── billing_agent.py     # billing, mock account lookup, authority limits
│   ├── escalation_agent.py  # context packaging + ticket creation
│   ├── orchestrator.py      # state machine: TRIAGE→SPECIALIST→HANDOVER→ESCALATED
│   └── conversation_store.py # TTL session store (Redis-swappable)
├── handover/
│   ├── protocol.py          # HandoverPayload model + factory
│   └── audit_log.py         # append-only JSONL audit log
├── guardrails/
│   ├── input_guard.py       # injection detection + off-topic filter (Ollama)
│   └── output_guard.py      # PII redaction + hallucination check + policy guard
├── api/
│   ├── main.py              # FastAPI app, lifespan, middleware
│   ├── routes.py            # 3 endpoints
│   └── models.py            # all Pydantic request/response schemas
└── tests/
    ├── test_retrieval.py    # embedder, BM25, reranker, retriever unit tests
    ├── test_handover.py     # HandoverPayload, AuditLogger, store, fallback chain
    └── test_scenarios.py   # 4 end-to-end assessment scenarios
```

---

## The 4 Test Scenarios

| # | Scenario | Key assertion |
|---|----------|---------------|
| 1 | Alerts stopped after AWS credential rotation (Pro plan) | Technical agent cites KB-007 + KB-006 |
| 2 | SSO issue + Pro→Enterprise upgrade | Triage detects two intents → Technical → Billing handover, customer never repeats |
| 3 | Double charge for April + wants a manager | Billing escalates → Escalation creates ticket, `priority: urgent` |
| 4 | Datadog integration support? | `kb_miss=True`, zero citations, escalation offered |

---

## Environment Variables

See `.env.example` for all variables. Key ones:

```
GEMINI_API_KEY=your_key_here
OLLAMA_BASE_URL=http://localhost:11434
CHROMA_PERSIST_PATH=./chroma_db
SIMILARITY_THRESHOLD=0.4
```
