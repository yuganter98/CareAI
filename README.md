<div align="center">

# 🩺 CareAI

### Agentic AI for Medical Reports — upload a lab report, get a grounded clinical analysis.

A full-stack, production-deployed AI system that reads medical reports, extracts lab values,
reasons over them with a **multi-agent pipeline**, and answers questions about them with
**retrieval-grounded citations**.

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-careai--inky.vercel.app-000000?style=for-the-badge&logo=vercel)](https://careai-inky.vercel.app)
[![API Docs](https://img.shields.io/badge/API_Docs-OpenAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://careai-api.onrender.com/docs)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C)
![Postgres](https://img.shields.io/badge/Postgres-pgvector-4169E1?logo=postgresql&logoColor=white)
![Tests](https://img.shields.io/badge/tests-647_passing-success?logo=pytest&logoColor=white)
![CI](https://img.shields.io/badge/CI-eval_gated-blue?logo=githubactions&logoColor=white)

**[Try it live →](https://careai-inky.vercel.app)** · [How it works](#-how-it-works) · [Architecture](#-architecture) · [Engineering decisions](#-engineering-decisions-the-interesting-part) · [Run locally](#-running-locally)

</div>

---

## 🌐 Live Deployment

| | URL | Hosted on |
| --- | --- | --- |
| **Web app** | **[careai-inky.vercel.app](https://careai-inky.vercel.app)** | Vercel |
| **API + OpenAPI docs** | [careai-api.onrender.com/docs](https://careai-api.onrender.com/docs) | Render |
| **Database** | — | Neon (Postgres 17 + pgvector) |

### Sign in to the demo — no registration

| Email | Password |
| --- | --- |
| `demo@careai.app` | `CareAI-Demo-2026!` |

The demo account is already loaded with **four years of one synthetic patient's lab reports**: a
kidney function decline from 1.42 to 3.50 mg/dL creatinine, with haemoglobin falling and blood
pressure climbing alongside it, and the risk assessment crossing from Medium to High partway
through. That slope is the thing no single report shows — and the reason readings are dated by the
document they came from rather than by upload time.

It is seeded by [`backend/scripts/seed_demo_account.py`](backend/scripts/seed_demo_account.py),
which drives the same public API and the same `/ai/process-report` agent graph the **Process**
button does — so every report in the demo really was planned, analysed and risk-assessed by the
agents, and a successful run doubles as a smoke test of the deployed stack.

```bash
python scripts/seed_demo_account.py --api https://careai-api.onrender.com          # fill in what's missing
python scripts/seed_demo_account.py --api https://careai-api.onrender.com --reset  # rebuild from scratch
```

The demo account is writable by anyone who signs in, so `--reset` exists to put it back.

> **Prefer to drive it yourself?** Register with any email, upload a lab report PDF, then hit
> **Process** to watch the agents run live. Synthetic reports to use are in
> [`eval/data/reports/`](eval/data/reports).
>
> The API runs on Render's free tier — the **first request after an idle period can take ~50 s** while
> the container wakes. Everything after that is fast.
>
> Every patient, reading and date in this project is synthetic. No real patient data is used
> anywhere, and the demo account's notifications are logged rather than sent.

---

## 🎥 Demo

| Core functionality | Copilot & agents |
| --- | --- |
| [Demo 1](https://github.com/yuganter98/CareAI/blob/main/assets/videos/Demo1.mp4) | [Demo 2](https://github.com/yuganter98/CareAI/blob/main/assets/videos/Demo2.mp4) |

---

## ❓ What problem does this solve?

A lab report is a wall of numbers, reference ranges and abbreviations. Most people receive one and
have no idea which line matters. Searching symptoms produces noise; the actual numbers in front of
them go uninterpreted.

CareAI turns that document into something a person can act on:

```
Unstructured medical report  →  extracted metrics  →  agentic analysis  →  grounded insight
```

**What you can do with it**

- 📄 **Upload** a lab report (PDF or scanned image) and have the text extracted automatically
- 🧠 **Analyse** it — summary, flagged abnormalities, and a risk level, each tied to a measured value
- 📈 **Track** metrics across reports over time, with trend direction against clinical reference ranges
- 💬 **Ask questions** in a chat copilot that answers *from your own reports*, quoting the page it came from
- 🚨 **Get alerted** when a reading crosses a critical threshold
- 🔌 **Export** the data as FHIR R4, or query it from any MCP client such as Claude Desktop

> [!IMPORTANT]
> **Not medical advice.** CareAI is a portfolio engineering project. Its output is AI-generated and
> must not be used for diagnosis or treatment decisions. All data in this repository is **synthetic**
> — no real patient data is used anywhere.

---

## 🔄 How it works

```text
┌─ Upload ─────────────────────────────────────────────────────────┐
│  PDF / image  →  PyMuPDF + Tesseract OCR  →  pages to Postgres   │
│                  (synchronous — the file bytes are then deleted)  │
└──────────────────────────────┬───────────────────────────────────┘
                               ▼
┌─ Index ──────────────────────────────────────────────────────────┐
│  chunk (500 words, page-bounded)  →  MiniLM via ONNX             │
│  →  pgvector  +  hand-written BM25, fused by Reciprocal Rank     │
└──────────────────────────────┬───────────────────────────────────┘
                               ▼
┌─ Plan ───────────────────────────────────────────────────────────┐
│  LLM Planner reads the report and decides which agents to run    │
│  → falls back to the full pipeline if planning fails             │
└──────────────────────────────┬───────────────────────────────────┘
                               ▼
┌─ Execute (LangGraph) ────────────────────────────────────────────┐
│  Extractor → Analyzer → Diagnosis → Insights → Emergency?        │
│  every step validated by Pydantic, every step logged with timing │
└──────────────────────────────┬───────────────────────────────────┘
                               ▼
┌─ Deliver ────────────────────────────────────────────────────────┐
│  metrics + trends in Postgres  ·  live WebSocket updates to UI   │
│  ·  SMS/email alert on HIGH risk  ·  FHIR + MCP for other systems │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Architecture

```text
            ┌──────────────────────────────────────────┐
            │   Next.js 16 · React 19 · Tailwind       │
            │   dashboard · copilot · trend charts     │
            └───────────────┬──────────────────────────┘
                   REST + WebSocket (httpOnly JWT cookie)
            ┌───────────────▼──────────────────────────┐
            │   FastAPI (async)  ·  rate limited       │
            │   auth · reports · ai · metrics · fhir   │
            └───────────────┬──────────────────────────┘
                            ▼
            ┌──────────────────────────────────────────┐
            │   Agent Orchestrator (LangGraph)         │
            │   LLM planner · typed state · checkpoints│
            └───┬──────────────────────┬───────────────┘
                ▼                      ▼
    ┌───────────────────┐   ┌────────────────────────┐
    │  RAG pipeline     │   │  Specialist agents     │
    │  dense + BM25 RRF │   │  + safety / risk floor │
    └─────────┬─────────┘   └───────────┬────────────┘
              ▼                         ▼
    ┌──────────────────────────────────────────────────┐
    │   PostgreSQL + pgvector     │   OpenAI-compatible │
    │   reports · metrics · logs  │   LLM (OpenRouter / │
    │   alerts · vectors · BM25   │   LM Studio / OpenAI)│
    └──────────────────────────────────────────────────┘
```

---

## 🧩 The multi-agent system

Rather than a hardcoded chain, an **LLM planner** inspects the report and chooses the execution path.
Every agent has a deterministic fallback, so a bad model response degrades the answer instead of
breaking the request.

| Agent | Responsibility | Fallback |
| --- | --- | --- |
| **LLM Planner** | Decides which agents to run and why | Full default pipeline |
| **ExtractorAgent** | Pulls structured lab values out of raw text | Regex extraction |
| **ReportAnalyzerAgent** | Summary, abnormalities, risk level | Structured fallback |
| **DiagnosisAgent** | Clinical interpretation of the findings | Heuristic rules |
| **InsightsAgent** | Patient-friendly, actionable guidance | Template output |
| **EmergencyAgent** | Fires alerts on HIGH risk | Always enforced |
| **ExplainabilityEngine** | Answers "why did you say that?" | Raw measured data |

The planner returns a typed decision:

```json
{
  "agents_to_run": ["ReportAnalyzerAgent", "DiagnosisAgent", "InsightsAgent"],
  "reasoning": "Elevated glucose detected — clinical analysis required.",
  "risk_hint": "Medium"
}
```

**A risk floor sits above the planner.** If a measured value crosses a critical threshold, HIGH risk
and the EmergencyAgent are enforced regardless of what the model said — the model can raise the risk
level, never lower it below what the numbers support.

### Nothing unvalidated reaches production logic

```python
parsed = json.loads(parse_json_block(raw))
output = ReportAnalysisOutput.model_validate(parsed)   # Pydantic or bust
```

Every LLM response is parsed defensively, validated against a schema, and replaced by a fallback if
it fails. Output is additionally scrubbed and passed through `enforce_measured_truth`, which strips
claims the extracted data does not support.

---

## 🛠️ Tech stack

| Layer | What's used |
| --- | --- |
| **Backend** | FastAPI, SQLAlchemy 2 (async), Pydantic v2, Alembic-style migrations |
| **Agents** | LangGraph 1.0 (typed state, Postgres checkpointing), OpenAI-compatible LLM client |
| **LLM** | OpenRouter in production · LM Studio or OpenAI locally — swapped by env var |
| **RAG** | `all-MiniLM-L6-v2` via **ONNX / fastembed**, pgvector or FAISS, hand-written BM25, RRF fusion |
| **Database** | PostgreSQL 17 + pgvector (Neon) |
| **Frontend** | Next.js 16, React 19, TypeScript, Tailwind CSS, Recharts |
| **Realtime** | WebSockets with cookie-authenticated handshake |
| **Interop** | FHIR R4 export · MCP server (stdio) |
| **Quality** | pytest (**647 passing**), GitHub Actions, a measured eval harness gating every PR |
| **Infra** | Docker, Render (API), Vercel (web), Neon (DB) |

---

## 🔬 Engineering decisions (the interesting part)

This is where the project stops being a CRUD app. Each of these was a real failure, measured and
then fixed — the full write-ups live in [`eval/EXPERIMENTS.md`](eval/EXPERIMENTS.md).

<details>
<summary><b>Why retrieval filters by owner <i>before</i> the top-k cut</b></summary>

<br>

The original Copilot embedded the question, took the global top-k, and *then* dropped chunks
belonging to other patients. With a corpus of 40 patients, almost every slot in the top-k was
someone else's document, so the user's own report rarely survived the filter.

Measured: **Recall@5 of 1.2%**. After filtering by owner before the cut: **30.0%** — a 25× gain from
reordering two operations. That pre-fix path is *kept in the eval harness* as `copilot_path_before`,
and CI asserts the shipped path still beats it by at least 20 points, so the bug cannot quietly
return.

</details>

<details>
<summary><b>Why embeddings run on ONNX rather than PyTorch</b></summary>

<br>

Identical vectors — cosine **1.0** against `sentence-transformers`, max elementwise difference
**1.7e-07**, and 120 retrieval-quality fields identical to 1e-12 across the full corpus. Only the
cost changes:

| | sentence-transformers | fastembed (ONNX) |
| --- | --- | --- |
| installed footprint | ~1511 MB | **~69 MB** |
| cold start before first request | ~30.5 s | **~3.1 s** |
| resident memory for the model | 446 MB | **214 MB** |

Render's free tier gives a container 512 MB in total. The torch stack could not have run there at
all — this is the decision that makes the live deployment above exist.

</details>

<details>
<summary><b>Why the vector store moved from FAISS to pgvector</b></summary>

<br>

FAISS keeps its index in files beside the process. Fine on a laptop, fatal on an ephemeral
filesystem: the instance scales to zero and the index is gone on the next cold start. Worse, it
fails **silently** — an empty index returns no chunks, so the Copilot answers from no context and
simply stops citing anything. No error, anywhere.

The migration was built to be a measurable no-op: no ANN index (FAISS `IndexFlatL2` is exact, so
pgvector stays exact), distances squared to match FAISS's convention, and BM25 ranked by the very
same function rather than a `ts_rank` rewrite. One thing genuinely improves — ownership becomes a
`WHERE` clause on the same scan, so the over-fetch loop disappears.

</details>

<details>
<summary><b>Why extraction happens inside the upload request</b></summary>

<br>

Extraction used to run later, in `POST /ai/process-report`, which re-read the file by path. On a
platform with multiple instances that request can land on a **different container** — where the file
was never written. A report that uploaded perfectly would fail to process with
`500 Extraction core failed`.

The text is the durable artifact; the uploaded file is scratch space. So extraction runs
synchronously, pages are written to Postgres, and the bytes are deleted. It costs nothing in total
time — the work moved rather than appeared — and an unreadable file is now rejected with a **422
while the user is still looking at the upload screen**.

</details>

<details>
<summary><b>Why a reasoning model returned nothing, and how it was found</b></summary>

<br>

Healthy reports analysed fine; abnormal ones silently fell back to "Unknown". The cause: a reasoning
model writes its thinking into a channel that `message.content` excludes. On a hard report it spent
the **entire** token budget thinking and returned `content=""` with `finish_reason="length"` — an
empty string that every JSON parser in the pipeline dutifully rejected. The harder the report, the
longer it thought, so difficulty itself was the trigger.

Raising the budget only moves the threshold. The fix is `LLM_DISABLE_REASONING`, which turns the
thinking channel off: **27.5 s and a failure became 1.7 s and valid JSON**. The client now logs
content length *and* reasoning tokens on any truncated reply, so this is diagnosable in one line
rather than a day.

</details>

---

## 📊 Measured, not asserted

Claims in this README have numbers behind them, produced by an eval harness over **40 synthetic
patients / 815 reports** and gated in CI.

```bash
python eval/run_eval.py --stages retrieval,fhir     # deterministic, blocks every PR
python eval/run_eval.py --stages tool_use           # MCP tool-selection accuracy
```

| Metric | Measured | CI floor |
| --- | --- | --- |
| Recall@5 (shipped retrieval path) | 0.300 | 0.270 |
| MRR@10 | 0.230 | 0.207 |
| nDCG@10 | 0.285 | 0.257 |
| Recall@5 (held-out questions) | 0.281 | 0.218 |
| FHIR R4 conformance | 1.000 | 1.000 |

**Only deterministic metrics gate a PR.** Extraction accuracy and high-risk recall are LLM outputs —
four identical injection runs scored 43.3%, 36.7%, 40.0%, 40.0%. Gating on a number that moves on
its own buys flaky red builds and hides real regressions inside the noise margin. Those run nightly
and are reported, never blocking. Retrieval and FHIR involve no sampling, need no API key, and cost
nothing to run — so they block.

There is also a **held-out split of 16 questions** never used while tuning retrieval, because floors
on the tuning split flatter anything fitted to it.

---

## 🔐 Security

| Concern | Implementation |
| --- | --- |
| **Auth** | JWT in `httpOnly` cookies, bcrypt password hashing |
| **WebSockets** | Cookie-authenticated handshake plus a report-ownership check |
| **Data access** | Every report-scoped endpoint enforces ownership server-side |
| **Uploads** | Extension allowlist, magic-byte check, size limit; bytes deleted once extracted |
| **CORS** | Explicit origin allowlist — a wildcard is **refused at startup** |
| **Rate limits** | Per-caller on login, register, upload and every LLM endpoint |
| **Validation** | Pydantic on every request body *and* every LLM response |
| **Prompt injection** | Report text is treated as untrusted data; instruction-like excerpts are flagged |
| **Secrets** | Environment only, never committed |

Deleting a report also removes its vectors, so it stops appearing in RAG and Copilot answers.

**Stated plainly, because it matters:** rate-limit counters are in-memory, so N instances enforce
N× each limit — fine at portfolio traffic, and the fix is a Redis `storage_uri`. Alerts marked
`delivery: "mock"` were never actually sent; the SMS and email services are logging stubs.

### Cross-domain deployment

Three settings decide whether this works once the web app and API sit on different domains:

| Setting | Why it matters |
| --- | --- |
| `COOKIE_SAMESITE` | Blank derives it: `Lax` locally, `None`+`Secure` in production. Vercel and Render are different registrable domains, so a `Lax` cookie is **never sent** to the API and login appears to do nothing. |
| `ALLOWED_ORIGINS` | Must list the frontend explicitly. `*` is refused at startup — with credentials the browser rejects the response, so it breaks every authenticated call rather than loosening anything. |
| `TRUST_PROXY_HEADERS` | On behind a load balancer so rate limits see the real client IP. Off locally, because trusting `X-Forwarded-For` with nothing in front lets any caller claim any IP. |

---

## 🔌 Interoperability

### MCP server

Any MCP client — Claude Desktop, MCP Inspector — can query one patient's health data through three
**read-only** tools:

```bash
cd backend && python -m app.mcp        # speaks MCP over stdio
```

| Tool | Answers |
| --- | --- |
| `get_metric_trend` | One lab metric over time, with reference range and per-reading assessment |
| `search_reports` | Hybrid search over the patient's reports, returning quoted excerpts with report id and page |
| `get_latest_alerts` | High-risk alerts CareAI recorded, with the measured reason each fired |

Authentication is a per-user API token, stored as a SHA-256 hash and re-checked on every call so
revocation takes effect immediately. **No tool accepts a user or patient argument** — whose data a
call sees comes from the token and nothing else. Full setup in [`docs/mcp-server.md`](docs/mcp-server.md).

### FHIR R4 export

```http
GET /api/v1/fhir/Observation              → a searchset Bundle
GET /api/v1/fhir/Observation?code=2345-7  → glucose only
GET /api/v1/fhir/Observation/$validate    → conformance report
```

Each resource carries its LOINC code, a UCUM-coded value, the reference range, a High/Low
interpretation and the date. **4,027 resources across all 40 synthetic patients pass CareAI's
conformance checks**, gated in CI at a floor of 1.000 — because there is no acceptable rate of
malformed clinical data.

Honest caveats: the mapping covers exactly the five analytes CareAI extracts, and an unmapped metric
is **not** exported rather than exported under a guessed code. The pass rate is CareAI's validator
agreeing with CareAI's exporter — agreement with one reading of R4, not certified conformance. No
`Patient` resource is exported; the bundle references `Patient/<id>` and carries no name, email,
phone or address.

---

## 🛠️ Running locally

```bash
# 1 — database
docker compose up -d

# 2 — backend
cd backend
cp .env.example .env          # set OPENAI_API_KEY / OPENAI_API_BASE
pip install -r requirements.txt
python run.py                 # → http://localhost:8000/docs

# 3 — frontend
cd frontend
cp .env.example .env.local    # NEXT_PUBLIC_API_URL, defaults to http://localhost:8000
npm install
npm run dev                   # → http://localhost:3000
```

### Key configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_BASE` | `http://localhost:1234/v1` | LM Studio, OpenRouter, OpenAI — any compatible server |
| `LLM_MODEL` | `gpt-4o-mini` | Model id sent to that endpoint |
| `LLM_MAX_TOKENS` | `1500` | Reply budget — see the reasoning-model note above |
| `LLM_DISABLE_REASONING` | `false` | Turn off a reasoning model's thinking channel (OpenRouter) |
| `VECTOR_BACKEND` | `faiss` | `faiss` for a fresh clone, `pgvector` for deployment |
| `EMBEDDING_BACKEND` | `fastembed` | ONNX embeddings |
| `MAX_UPLOAD_SIZE_MB` | `10` | Upload size limit |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend origin (WebSocket URL derived from it) |

The embedding model loads lazily on the first RAG call, so the API starts fast.

### Tests

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q           # 647 passed
```

Tests mock the database and the LLM, need no `.env`, and run in GitHub Actions on every push.

---

## 📡 API

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/auth/register` · `/auth/login` | Auth — returns an httpOnly cookie |
| `POST` | `/reports/upload` | Upload a report; text extracted inline |
| `POST` | `/ai/process-report` | Run the agent pipeline |
| `POST` | `/ai/copilot-chat` | Ask questions, answered from your reports |
| `POST` | `/ai/explain` | Explain a conclusion, with supporting data |
| `GET` | `/metrics/trends` | Metric history and trend direction |
| `GET` | `/fhir/Observation` · `/fhir/metadata` | FHIR R4 export |
| `POST` `GET` `DELETE` | `/tokens` | Mint, list and revoke MCP API tokens |

Full interactive reference: **[careai-api.onrender.com/docs](https://careai-api.onrender.com/docs)**

---

## 🔮 Roadmap

- [ ] Redis-backed rate limits and WebSocket fan-out across instances
- [ ] HNSW index on pgvector, measured against the exact baseline
- [ ] Real SMS/email delivery behind a provider (currently logging stubs)
- [ ] Doctor dashboard — multi-patient view
- [ ] Predictive trend modelling on longitudinal metrics
- [ ] AWS deployment track (ECR + ECS Fargate, OIDC from GitHub Actions)

---

<div align="center">

**Built to demonstrate agentic AI, retrieval engineering, and production system design.**

Every performance claim here is reproducible from [`eval/`](eval). Every failure described is one
that actually happened.

⭐ **[Star this repo](https://github.com/yuganter98/CareAI)** if it was useful · **[Try the live demo](https://careai-inky.vercel.app)**

</div>
