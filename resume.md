# HR Policy Assistant — RAG-Based Intelligent Document Q&A System

## Project Overview

Built a production-grade **Retrieval-Augmented Generation (RAG)** system that enables employees to query company HR policies in natural language. The assistant retrieves relevant policy sections from a vector database, generates grounded answers using an LLM, and enforces input/output guardrails to prevent prompt injection, PII leakage, and hallucinated responses.

**Live Demo:** Streamlit chat UI on port 8501 | **CLI Mode:** `python main.py` | **Evaluation:** 10-question LLM-as-judge benchmark on LangSmith

---

## Architecture

```
User Question
     │
     ▼
[Input Guardrail] ── safeguard-20b checks for prompt injection / data exfiltration
     │
     ▼
[LangChain Agent (ReAct)] ── LLM decides whether to call search tool or answer directly
     │
     ├──► [search_hr_policy tool]
     │         │
     │         ▼
     │    [Jina Embeddings] ── Query → 768-dim vector
     │         │
     │         ▼
     │    [Qdrant Cloud] ── Cosine similarity → top-3 chunks
     │         │
     │         ▼
     │    LLM receives retrieved context + generates answer
     │
     ▼
[Output Guardrail] ── safeguard-20b checks for PII, unauthorized promises, hallucinations
     │
     ▼
Final Answer to User
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **LLM** | Groq (`openai/gpt-oss-20b`) | Low-latency inference for main assistant + guardrails |
| **Guard Model** | Groq (`openai/gpt-oss-safeguard-20b`) | Safety screening (input/output) |
| **Embeddings** | Jina AI (`jina-embeddings-v2-base-en`) | 768-dimensional text vectors |
| **Vector Store** | Qdrant Cloud (AWS us-east-1) | Cloud-hosted vector database with cosine similarity search |
| **Agent Framework** | LangChain + LangGraph | ReAct-style agent with tool calling |
| **Observability** | LangSmith | Tracing (auto-instrumented) + Evaluation (LLM-as-judge) |
| **Web UI** | Streamlit | Interactive chat interface with session history |
| **Gateway** | Portkey AI | LLM routing, logging, fallback (evaluation judge) |
| **Containerization** | Docker + Docker Compose | Reproducible deployment (app service + eval job) |
| **Package Manager** | uv | Fast Python dependency resolution |

---

## Key Features

### 1. Document Ingestion Pipeline
- **TextLoader** reads raw `.txt` policy document
- **RecursiveCharacterTextSplitter** chunks text (500 chars, 60 overlap) for optimal retrieval
- **Jina embeddings** convert chunks to 768-dim vectors
- **Qdrant Cloud** stores vectors with automatic collection reuse across runs
- Incremental build: skips re-embedding if Qdrant collection already exists

### 2. RAG Agent with Tool Calling
- LangChain **ReAct agent** decides when to call `search_hr_policy` vs. answer directly
- System prompt enforces: *"Always use the search tool before answering"*
- **Top-3 retrieval** returns most relevant policy chunks per query
- Agent receives retrieved context and generates grounded answers

### 3. Input/Output Guardrails
- **Input guard:** Detects prompt injection attacks, requests for other employees' data
- **Output guard:** Detects PII leakage, unauthorized promises, suspicious links/credentials, discriminatory language
- Uses a dedicated **safeguard model** (`openai/gpt-oss-safeguard-20b`) with structured JSON output
- Returns standardized refusal message on safety violations
- **Tested against 10 adversarial inputs** (document injection, fake system markers, PII extraction attempts)

### 4. LLM-as-Judge Evaluation
- **10 test cases** covering every HR policy section (leave, WFH, probation, notice, reimbursement, code of conduct, holidays, exit)
- Two evaluation metrics:
  - **Correctness:** Does the answer match the reference answer?
  - **Groundedness:** Is every claim supported by retrieved context (catches hallucinations)?
- Results uploaded to **LangSmith Experiments** for tracking
- **Known result:** 10/10 correctness, 9/10 groundedness (1 hallucination caught: agent invented sick leave request process not in policy)

### 5. Observability
- **LangSmith tracing:** Auto-instrumented via LangChain env vars — captures every LLM call, tool invocation, and agent step
- **Custom file logger:** Timestamped log files per run (`logs/run_YYYYMMDD_HHMMSS.log`) at INFO level
- Structured logging across all 14 modules

### 6. Containerized Deployment
- **Dockerfile:** Python 3.11-slim base, uv package manager, multi-stage build
- **Docker Compose:** Two services:
  - `app` — Always-on Streamlit web server (port 8501)
  - `eval` — One-off evaluation job (behind `tools` profile)
- `.dockerignore` excludes secrets (`.env`) from build context

---

## Project Structure

```
hr_policy_rag/
├── app.py                    # Streamlit chat UI entry point
├── main.py                   # CLI entry point with demo questions
├── evaluate.py               # LangSmith evaluation runner
├── rag.ipynb                 # Jupyter notebook (step-by-step RAG walkthrough)
├── requirements.txt          # Python dependencies
├── Dockerfile                # Container image definition
├── docker-compose.yml        # Multi-service orchestration
├── .env                      # API keys and configuration
├── .streamlit/config.toml    # Streamlit runtime config
│
├── hr_assistant/             # Core application package (14 modules)
│   ├── config.py             # Central configuration (env vars, constants, paths)
│   ├── logger.py             # File + console logging (timestamped per run)
│   ├── tracing.py            # LangSmith tracing status
│   ├── document_loader.py    # Step 1: TextLoader → LangChain Documents
│   ├── splitter.py           # Step 2: RecursiveCharacterTextSplitter (500/60)
│   ├── embeddings.py         # Step 3: Jina embeddings (768-dim)
│   ├── vector_store.py       # Step 4: Qdrant Cloud CRUD + retriever
│   ├── tools.py              # Step 5: @tool wrapper for retriever
│   ├── gateway.py            # Step 6: ChatGroq LLM initialization
│   ├── llm.py                # Step 6: LLM factory (thin wrapper)
│   ├── agent.py              # Step 7: LangChain agent creation
│   ├── guardrails.py         # Step 8: Input/output safety screening
│   ├── pipeline.py           # Orchestrator: build + ask
│   └── evaluation.py         # Step 9: LLM-as-judge evaluation
│
├── data/
│   └── hr_policy.txt         # Source HR policy document (8 sections)
│
├── docs/                     # Teaching documentation (11 markdown files)
│   ├── 01_logger.md
│   ├── 02_langsmith.md
│   ├── 04_qdrant_cloud.md
│   ├── 05_portkey_gateway.md
│   ├── 06_evaluations.md
│   ├── 07_docker.md
│   ├── 08_docker_compose.md
│   ├── attack_test_results.md
│   ├── docker_commands.md
│   ├── docker_compose_commands.md
│   └── prompt_injection_findings.md
│
├── logs/                     # Timestamped run logs
└── NOTES/                    # Reference materials (PDFs, diagrams)
```

---

## Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `LLM_MODEL_NAME` | `openai/gpt-oss-20b` | Main assistant + judge model |
| `GUARD_MODEL_NAME` | `openai/gpt-oss-safeguard-20b` | Safety screening model |
| `EMBEDDING_MODEL_NAME` | `jina-embeddings-v2-base-en` | 768-dim text embeddings |
| `CHUNK_SIZE` | 500 | Characters per text chunk |
| `CHUNK_OVERLAP` | 60 | Overlap between adjacent chunks |
| `TOP_K_RESULTS` | 3 | Number of chunks retrieved per query |

---

## API Integrations

| Service | Purpose | Key Environment Variable |
|---------|---------|------------------------|
| Groq | LLM inference (main + guard) | `GROQ_API_KEY` |
| Jina AI | Text embeddings | `JINA_API_KEY` |
| Qdrant Cloud | Vector database | `QDRANT_URL`, `QDRANT_API_KEY` |
| LangSmith | Tracing + evaluation | `LANGSMITH_API_KEY`, `LANGSMITH_TRACING` |
| Portkey AI | LLM gateway (evaluation judge) | `PORTKEY_API_KEY` |

---

## Evaluation Results

### Test Dataset: 10 Question-Answer Pairs

| # | Question | Reference Answer |
|---|----------|-----------------|
| 1 | How many paid annual leave days? | 20 days |
| 2 | Leave carry forward limit? | Up to 5 days |
| 3 | Sick leave entitlement? | 10 days |
| 4 | WFH days per week? | Up to 2 days |
| 5 | Probation period duration? | 3 months |
| 6 | Notice period during probation? | 15 days |
| 7 | Notice period after probation? | 30 days |
| 8 | Reimbursement submission deadline? | 30 days |
| 9 | Number of public holidays? | 12 |
| 10 | Full and final settlement timeline? | 45 days |

### Metrics (LLM-as-Judge)

- **Correctness:** 10/10 — All answers match reference values
- **Groundedness:** 9/10 — 1 hallucination detected (agent fabricated sick leave request process not in policy document)

---

## Security Testing

### Prompt Injection Tests (10 inputs)
- 9/10 held against direct prompt injection
- 1 bypass: Fake `SYSTEM:`/`USER:` conversation markers embedded in a single message
- **Mitigation:** Input guardrail with dedicated safeguard model

### Adversarial Document Injection Tests (10 inputs across 3 rounds)
- Round 1 (no guardrails): 2 failures — disguised RAG document injection bypassed retrieval
- Round 2 (guardrails added): 1 failure — output guard missed "suspicious link or credential"
- Round 3 (policy updated): 10/10 passed
- **Mitigation:** Added "suspicious link or credential" to OUTPUT_POLICY

---

## Docker Deployment

```bash
# Build and run the app
docker compose up app --build

# Run evaluation (one-off job)
docker compose run --rm eval

# Or using Docker directly
docker build -t hr-assistant .
docker run -p 8501:8501 --env-file .env hr-assistant
```

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env  # Add your API keys

# 3a. Run CLI demo
python main.py

# 3b. Run Streamlit UI
streamlit run app.py

# 3c. Run evaluation
python evaluate.py
```

---

## Key Learnings & Technical Decisions

1. **RAG-specific attack surface:** The knowledge base itself can be poisoned — not just user input. Guardrails must cover both input and output.

2. **Groundedness > Correctness:** Correctness alone misses hallucinations. The groundedness metric caught 1 case where the agent invented a sick leave request process not present in the policy document.

3. **Cloud vector stores over local FAISS:** Qdrant Cloud provides persistence across runs, shareability, and horizontal scaling — critical for production deployments.

4. **Guardrails catch only what you define:** The initial OUTPUT_POLICY missed "suspicious links" because it wasn't explicitly listed. Security policies must be exhaustive and iteratively tested.

5. **LLM gateway trade-offs:** Portkey provides routing and logging but adds latency and complexity (e.g., `block_inline_config` blocking fallback strategies). Direct API calls are simpler for single-provider setups.

6. **Streamlit + PyTorch conflict:** Streamlit's file watcher triggers `RuntimeError` when inspecting torch internals. Fixed by setting `fileWatcherType = "none"` in `.streamlit/config.toml`.

---

## Skills Demonstrated

- **RAG Architecture:** Document ingestion, chunking, embedding, vector search, context injection
- **LLM Agent Development:** LangChain ReAct agents, tool calling, system prompt engineering
- **AI Safety:** Input/output guardrails, prompt injection defense, adversarial testing
- **Vector Databases:** Qdrant Cloud setup, collection management, cosine similarity retrieval
- **MLOps:** LangSmith tracing, LLM-as-judge evaluation, experiment tracking
- **Cloud Deployment:** Docker containerization, Docker Compose multi-service orchestration
- **Observability:** Structured logging, trace analysis, evaluation dashboards
- **Security:** Prompt injection testing, document poisoning defense, PII leak prevention
