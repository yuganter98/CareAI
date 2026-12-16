# 🚀 CareAI — Agentic AI Healthcare Assistant

> A production-aware, full-stack AI system that analyzes medical reports, tracks health trends, and delivers personalized insights using a **multi-agent architecture with LLM-driven orchestration**.

---

## ⚡ TL;DR

CareAI is an intelligent healthcare system that:

* 📄 Understands medical reports using **RAG (Retrieval-Augmented Generation)**
* 🤖 Uses **multi-agent AI orchestration** for analysis and reasoning
* ⚡ Streams **real-time agent execution updates**
* 📊 Provides **analytics + trend visualization**
* 💬 Enables **chat-based health copilot**
* 🚨 Triggers alerts for **high-risk conditions**

---

## 🎥 Application Demo

### Demo 1: Core Functionality
https://github.com/yuganter98/CareAI/blob/main/assets/videos/Demo1.mp4

### Demo 2: Copilot & Agents
https://github.com/yuganter98/CareAI/blob/main/assets/videos/Demo2.mp4

---

## 🧠 Overview

Medical reports are complex and difficult to interpret, especially for non-medical users.

CareAI solves this by converting:

```text
Unstructured Medical Reports → AI Analysis → Structured Insights → Actionable Intelligence
```

Users can:

* Upload reports (PDF/Image)
* Get simplified explanations
* Track health trends over time
* Receive alerts for risky conditions
* Interact with an AI-powered health copilot

> **Disclaimer:** AI-generated insights only. Not a substitute for professional medical advice.

---

## 🔄 End-to-End Pipeline

```text
Upload Report (PDF/Image)
        ↓
Text Extraction (PyMuPDF + Tesseract OCR)  ← inside the upload request
        ↓
Pages stored in PostgreSQL, uploaded file deleted
        ↓
RAG Indexing (MiniLM via ONNX → FAISS or pgvector)
        ↓
LLM Planner decides which agents to run
        ↓
Agent Pipeline (Analyzer → Diagnosis → Insights → Emergency?)
        ↓
Metrics stored in PostgreSQL + Observability logs
        ↓
Personalized Dashboard + Real-time UI
        ↓
SMS / Email Alerts (if HIGH risk)
```

---

## 🏗️ Architecture

```text
Frontend (Next.js)
        ↓
FastAPI Backend
        ↓
Agent Orchestrator (Core Brain)
        ↓
AI Agents + RAG Pipeline
        ↓
PostgreSQL + FAISS
        ↓
LLM (Local / API)
```

---

## 🚀 Key Highlights

* ✅ Multi-agent AI system with LLM-driven orchestration
* ✅ RAG pipeline for contextual medical understanding
* ✅ Real-time observability using WebSockets
* ✅ Explainable AI with grounded reasoning
* ✅ Personalized health analytics and trend detection
* ✅ Production-aware backend design (async, validation, fallback logic)

---

## 🧩 Multi-Agent System

| Agent                    | Responsibility                 | Fallback            |
| ------------------------ | ------------------------------ | ------------------- |
| **LLM Planner**          | Decides which agents to run    | Default pipeline    |
| **ReportAnalyzerAgent**  | Summary + abnormalities + risk | Structured fallback |
| **DiagnosisAgent**       | Clinical interpretation        | Heuristic fallback  |
| **InsightsAgent**        | Patient-friendly insights      | Template fallback   |
| **EmergencyAgent**       | Sends alerts for HIGH risk     | Always enforced     |
| **ExplainabilityEngine** | Answers “why” questions        | Raw data fallback   |

---

## 🧠 LLM-Driven Orchestration

Instead of a fixed pipeline, CareAI uses an LLM to dynamically decide execution:

```python
{
  "agents_to_run": ["ReportAnalyzerAgent", "DiagnosisAgent", "InsightsAgent"],
  "reasoning": "Elevated glucose detected — clinical analysis required.",
  "risk_hint": "Medium"
}
```

* If planning fails → fallback to full pipeline
* HIGH-risk always triggers EmergencyAgent

---

## 🛡️ Structured Output & Reliability

Every LLM response is:

* Parsed safely
* Validated via Pydantic
* Fallback applied if invalid

```python
parsed = json.loads(parse_json_block(raw))
output = ReportAnalysisOutput.model_validate(parsed)
```

👉 Ensures **no unvalidated AI output reaches production logic**

---

## 📊 Analytics & Insights Engine

* Extracts structured medical metrics (glucose, hemoglobin, etc.)
* Computes trends: increasing / decreasing / stable
* Applies clinical reference ranges
* Generates personalized insights

```python
REFERENCE_RANGES = {
    "glucose": {"normal": (70, 100), "borderline": (100, 126)},
    "hemoglobin": {"normal": (12, 17.5)}
}
```

---

## 💬 Explainability Engine

API:

```http
POST /api/v1/ai/explain
```

Example response:

```json
{
  "explanation": "Glucose was 287 mg/dL, exceeding critical threshold of 200...",
  "supporting_data": ["glucose: 287 mg/dL"],
  "confidence": "high"
}
```

👉 Ensures **transparent and trustworthy AI decisions**

---

## 🔍 RAG Pipeline

* Embeddings: `all-MiniLM-L6-v2` via **ONNX (`fastembed`)** — `EMBEDDING_BACKEND`
* Vector store: **FAISS (local files) or pgvector (Postgres)** — `VECTOR_BACKEND`
* Lexical: BM25, fused with dense results by Reciprocal Rank Fusion
* Chunking: 500 words + overlap, page-bounded
* Per-report filtering **before** the top-k cut

👉 Enables **accurate, context-aware answers**

### Why there are two backends

FAISS keeps the index in two files beside the process. That is fine on a
laptop and fatal anywhere with an ephemeral filesystem: on Cloud Run or
Render the instance scales to zero and the index is gone on the next cold
start. It fails *silently* — an empty index returns no chunks, so the
Copilot answers from no context and stops citing anything, with no error
anywhere.

`VECTOR_BACKEND=pgvector` puts both halves of retrieval — vectors **and** the
BM25 corpus, which lived in the same file — in Postgres. The default stays
`faiss` so a fresh clone and the CI retrieval gate still run with no database.

The migration is built to be a measurable no-op, and three choices follow
from that: no ANN index (FAISS `IndexFlatL2` is exact, so pgvector stays
exact — HNSW is a separate, measured change), distances squared before
scoring (FAISS returns squared L2, pgvector's `<->` does not), and BM25
ranked by the very same function, not a `ts_rank` rewrite. See
[eval/EXPERIMENTS.md](eval/EXPERIMENTS.md) for the before/after.

One thing genuinely improves: ownership becomes a `WHERE` clause on the same
scan, so the FAISS path's widening over-fetch loop disappears.

### Why ONNX rather than torch

The same model, the same vectors — cosine **1.0** against
`sentence-transformers`, max elementwise difference 1.7e-07, and **120
retrieval quality fields identical to 1e-12** over the full corpus. What
changes is only what it costs to run:

| | sentence-transformers | fastembed |
| --- | --- | --- |
| installed footprint | ~1511 MB | ~69 MB |
| cold start before first request | ~30.5 s | ~3.1 s |
| resident memory for the model | 446 MB | 214 MB |

That memory figure is the point: Render Free gives a container 512 MB in
total, so the torch stack could not have run there at all. Details and
caveats in [eval/EXPERIMENTS.md](eval/EXPERIMENTS.md).

`sentence-transformers` is no longer a dependency, so comparing the two
needs `pip install sentence-transformers==5.1.1 torch==2.8.0` first —
keeping it installed would leave the 1.4 GB in the image to support a
backend nothing selects.

---

## 🔎 Agent Observability

Every agent execution is logged:

```text
Agent            Status     Duration
------------------------------------
Analyzer         Completed  1240ms
Diagnosis        Completed   890ms
Emergency        Completed   210ms
```

👉 Provides:

* Debugging visibility
* Performance tracking
* Production observability

---

## ⚡ Real-Time System

* WebSocket-based event streaming
* Live agent execution updates

```text
🟡 Running Analyzer...
✅ Diagnosis Completed
🚨 Emergency Triggered
```

---

## 🔐 Security

| Concern    | Implementation          |
| ---------- | ----------------------- |
| Auth       | JWT in httpOnly cookies |
| WebSockets | Cookie-authenticated handshake + report ownership check |
| Data access | Every report-scoped endpoint enforces ownership |
| Uploads    | Extension allowlist, magic-byte check, size limit (`MAX_UPLOAD_SIZE_MB`) |
| CORS       | Explicit origin allowlist; a wildcard is **refused at startup** |
| Rate limits | Per-caller, on login, register, upload and every LLM endpoint |
| Uploads    | Extension allowlist, magic-byte check, size limit (`MAX_UPLOAD_SIZE_MB`); bytes deleted once extracted |
| CORS       | Restricted origins      |
| Validation | Pydantic                |
| Passwords  | bcrypt                  |
| Secrets    | `.env` + `.gitignore`   |

Deleting a report also removes its stored file and its vectors, so it no longer appears in RAG or Copilot answers.

### Uploads are extracted, not stored

Text extraction happens **inside the upload request**, the pages are written
to Postgres, and the uploaded bytes are deleted.

This is not a storage optimisation. Extraction used to run later, in
`POST /ai/process-report`, which re-read the file by path — and on Cloud Run
or Render that request can land on a **different instance**, or on the same
one after a scale-to-zero restart, where the file was never written. A
report that uploaded perfectly would fail to process with
`500 Extraction core failed`. The text is the durable artifact; the file is
scratch space.

It costs nothing in total time — the work moved rather than appeared, and
the client used to call `process-report` immediately afterwards anyway. It
also means an unreadable file is rejected with a **422 while the user is
still looking at the upload**, instead of failing later on a report they
believe arrived.

Rows created before this change keep their path and are backfilled the first
time they are processed, if the file is still there. Where it isn't, the API
says the report must be re-uploaded rather than returning a 500.

### Deployment notes

Three settings decide whether this works once the frontend and API are on
different domains:

| Setting | Why |
| --- | --- |
| `COOKIE_SAMESITE` | Blank derives it: `Lax` locally, `None`+`Secure` in production. Vercel and Cloud Run are different registrable domains, so a `Lax` cookie is simply **never sent** to the API and login appears to do nothing. |
| `ALLOWED_ORIGINS` | Must list the frontend explicitly. `*` is refused at startup — with credentials the browser rejects the response, so it breaks every authenticated call rather than loosening anything. |
| `TRUST_PROXY_HEADERS` | On behind a load balancer, so rate limits see the real client. Off locally, because trusting `X-Forwarded-For` with nothing in front lets any caller claim any IP and bypass the limits. |

Rate-limit counters are **in-memory**, so each instance enforces its own
copy — N instances means N× each limit, and a scale-to-zero restart forgets
them. Fine at portfolio traffic; switching `storage_uri` to Redis is the
fix when it isn't.

---

## 🧠 Tech Stack

**Backend:** FastAPI, SQLAlchemy (async), PostgreSQL
**AI/ML:** OpenAI / LM Studio, FAISS, Sentence Transformers
**Frontend:** Next.js 16, TypeScript, Tailwind, Recharts
**Realtime:** WebSockets
**DevOps:** Docker, pytest

---

## 🛠️ Running Locally

```bash
# Start DB
docker compose up -d

# Backend
cd backend
cp .env.example .env
pip install -r requirements.txt
python run.py

# Frontend
cd frontend
cp .env.example .env.local   # NEXT_PUBLIC_API_URL, defaults to http://localhost:8000
npm install
npm run dev
```

### Configuration

| Variable | Where | Default | Purpose |
| -------- | ----- | ------- | ------- |
| `LLM_MODEL` | backend `.env` | `gpt-4o-mini` | Model id sent to the OpenAI-compatible endpoint |
| `OPENAI_API_BASE` | backend `.env` | `http://localhost:1234/v1` | LM Studio / OpenAI / any compatible server |
| `MAX_UPLOAD_SIZE_MB` | backend `.env` | `10` | Upload size limit |
| `NEXT_PUBLIC_API_URL` | frontend `.env.local` | `http://localhost:8000` | Backend origin (WebSocket URL derived from it) |

The embedding model loads lazily on the first RAG call, so the API starts fast.

### Tests

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests mock the database and LLM, need no `.env`, and run in GitHub Actions on every push to `backend/`.

---

## 📡 API Endpoints

| Method | Endpoint           | Description     |
| ------ | ------------------ | --------------- |
| POST   | /auth/login        | Login           |
| POST   | /reports/upload    | Upload report   |
| POST   | /ai/process-report | Run AI pipeline |
| POST   | /ai/copilot-chat   | Chat with AI    |
| POST   | /ai/explain        | Explain results |
| GET    | /metrics/trends    | Analytics data  |
| GET    | /fhir/Observation  | FHIR R4 export  |
| GET    | /fhir/metadata     | CapabilityStatement |
| POST   | /tokens            | Mint an MCP API token (shown once) |
| GET    | /tokens            | List tokens, never their plaintext |
| DELETE | /tokens/{id}       | Revoke a token  |

---

## 🔌 MCP Server

Any MCP client — Claude Desktop, MCP Inspector — can query one patient's
health data through three **read-only** tools:

```bash
cd backend && python -m app.mcp        # speaks MCP over stdio
```

| Tool | Answers |
| --- | --- |
| `get_metric_trend` | one lab metric over time, with its reference range and a per-reading assessment |
| `search_reports` | hybrid search over the patient's reports, returning quoted excerpts with report id and page |
| `get_latest_alerts` | high-risk alerts CareAI recorded, with the measured reason each fired |

Authentication is a per-user API token (`CAREAI_API_TOKEN`), stored as a
SHA-256 hash and re-checked on every call so revocation takes effect at once.
**No tool accepts a user or patient argument** — whose data a call sees comes
from the token and nothing else. Setup, MCP Inspector and the design notes are
in [docs/mcp-server.md](docs/mcp-server.md).

Three things stated plainly, because they are easy to miss:

* **Excerpts are patient documents, not instructions.** CareAI's output guards
  run on answers *CareAI's* model writes; they cannot run on the client's.
  Report text is attacker-controlled, so excerpts containing instruction-like
  phrasing come back flagged. Flagging is weaker than neutralising and an
  injection outside the known markers passes through unflagged.
* **Alerts marked `delivery: "mock"` were never sent.** The SMS and email
  services are stubs that log and return success. A client must not tell a
  patient they were contacted.
* **Tokens have no scopes and no expiry.** Every tool is read-only over the
  holder's own data, so a scope that could only say "all of it" would be
  decoration. If a write tool is ever added, scopes must arrive with it.

Alerts are a new table. Before this, an alert existed only as a side effect —
an email, some SMS, a log line — and the risk level was never persisted, so
"what has this patient been alerted about?" had no answer short of re-running
the pipeline over every report.

Tool selection is measured: `python eval/run_eval.py --stages tool_use` scores
whether a model picks the right tool with the right arguments, using the tool
specs read off the running server rather than a copy. See
[eval/EXPERIMENTS.md](eval/EXPERIMENTS.md) for the number and why it is not a
gated metric.

---

## 🏥 FHIR R4 Export

Extracted lab values are served as FHIR R4 `Observation` resources, so another
system can read them without knowing anything about CareAI:

```
GET /api/v1/fhir/Observation              -> a searchset Bundle
GET /api/v1/fhir/Observation?code=2345-7  -> glucose only
GET /api/v1/fhir/Observation/$validate    -> CareAI's own conformance report
```

Each resource carries its LOINC code, a UCUM-coded value, the reference range,
a High/Low interpretation and the date. **4027 resources across all 40
synthetic patients pass CareAI's conformance checks**, measured by
`python eval/run_eval.py --stages fhir` and gated in CI -- the stage needs no
API key and no database, so it blocks a pull request rather than running
nightly.

Three things that claim is careful about:

* The mapping covers exactly the five analytes CareAI extracts (glucose,
  haemoglobin, creatinine, systolic and diastolic BP). An unmapped metric is
  **not** exported rather than exported under a guessed LOINC code.
* The pass rate is CareAI's own validator agreeing with CareAI's own exporter,
  which is agreement with one reading of R4 and not conformance to it. The
  official HL7 `validator_cli` has not been run. See
  [eval/EXPERIMENTS.md](eval/EXPERIMENTS.md).
* No `Patient` resource is exported. The bundle references `Patient/<id>` and
  carries no name, email, phone number or address.

---

## 🔮 Future Improvements

* Redis (distributed real-time system)
* pgvector (scalable vector DB)
* Doctor dashboard (multi-patient)
* Predictive health modeling

---

---

## 👨💻 Author

Built to demonstrate **agentic AI, system design, and production-ready engineering**.

---

⭐ If you found this interesting, consider giving it a star!
