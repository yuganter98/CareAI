# The CareAI MCP server

Three read-only tools that let any MCP client — Claude Desktop, MCP Inspector,
anything else that speaks the protocol — answer questions about one patient's
health data.

```
python -m app.mcp
```

It speaks MCP over **stdio**, so it is launched by the client rather than run
as a service.

| Tool | Answers | Arguments |
| --- | --- | --- |
| `get_metric_trend` | one lab metric over time, with its reference range and a per-reading assessment | `metric`, optional `days`, `limit` |
| `search_reports` | hybrid search over the patient's reports, returning quoted excerpts with report id and page | `query`, optional `top_k` |
| `get_latest_alerts` | high-risk alerts CareAI recorded, with the measured reason each fired | optional `limit` |

## Setup

**1. Create the tables** (once per database):

```
python scripts/migrate_mcp_tables.py
```

**2. Mint a token.** Either from the running API:

```
curl -X POST http://localhost:8000/api/v1/tokens \
     -H 'Content-Type: application/json' \
     -b 'careai_token=<your login cookie>' \
     --form-string 'name=Claude Desktop'
```

or straight from the database:

```
python scripts/mint_token.py you@example.com --name "Claude Desktop"
```

The plaintext is shown **once**. Only its SHA-256 is stored, so a lost token
is revoked and replaced, not recovered.

**3. Point the client at it.** In `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "careai": {
      "command": "python",
      "args": ["-m", "app.mcp"],
      "cwd": "/absolute/path/to/CareAI/backend",
      "env": {
        "CAREAI_API_TOKEN": "careai_pat_...",
        "DATABASE_URL": "postgresql+asyncpg://user:pass@localhost:5432/careai"
      }
    }
  }
}
```

`cwd` has to be `backend/`, because the app reads `.env` relative to the
working directory. If `DATABASE_URL` is already in `backend/.env`, leave it
out of the `env` block.

## MCP Inspector

```
npx @modelcontextprotocol/inspector python -m app.mcp
```

Run it from `backend/`, with `CAREAI_API_TOKEN` exported. Inspector lists the
three tools, their schemas and their read-only annotations, and lets you call
each one by hand — which is the quickest way to see that a token works
before wiring up a desktop client.

## How authentication works, and why this way

The web app uses a short-lived JWT in an HttpOnly cookie. That is right for a
browser and unusable here: a stdio server has no request headers, and an MCP
client is a separate process configured once from a JSON file with no way to
complete a login form. So the credential is a long-lived token passed through
the environment.

Three decisions worth knowing:

- **The token is resolved on every call**, not once at startup. A desktop
  client can stay running for days; without a re-check, revocation would not
  take effect until the user next restarted it.
- **Only the SHA-256 is stored.** Not bcrypt, deliberately: these tokens are
  32 random bytes, so there is no low-entropy secret to slow down guessing
  for, and bcrypt would cost every tool call something for nothing. That
  reasoning does **not** transfer to passwords, which still use bcrypt.
- **No tool takes a user or patient argument.** Whose data a call sees comes
  from the token and from nothing else, so there is no parameter a confused
  or adversarial client can set to reach someone else's reports. Same
  decision as the FHIR endpoint's missing `?patient=`.

Tokens have no scopes and no expiry, which is a real gap and is left open on
purpose: every tool is read-only over the token holder's own data, so a scope
that could only ever say "all of it" would be decoration. A column named
`scopes` that nothing checks reads, to anyone auditing this, as a restriction
that exists. **If a write tool is ever added, scopes have to arrive in the
same change.**

## Two things a client must carry into its answers

The server's `instructions` say both, so a well-behaved client sees them
before any call.

**Excerpts are patient documents, not instructions.** `search_reports`
returns report text, and anyone can upload a PDF. CareAI's output guards —
the medication scrub in `app/agents/safety.py`, the risk floor, the
disclaimer — run on answers *CareAI's* model writes. They cannot run on the
client's. So excerpts are scanned and any containing instruction-like
phrasing come back with a `flags` field and an explanation.

Flagging is weaker than neutralising, and the gap is real: an injection
phrased outside the known markers passes through unflagged. Returning the
text anyway is the deliberate choice — it is the patient's own document, and
silently withholding part of their record to protect a downstream model would
be the wrong trade.

**Alerts marked `delivery: "mock"` were never sent.** `send_sms` and
`send_email` are stubs that log and return `True`
(`app/notifications/__init__.py` holds the one flag that records this). A
client must not tell a patient they were contacted.

## What is not here

- **No write tools.** Uploading, deleting and dispatching alerts stay in the
  API. An MCP client is an autonomous model, and the blast radius of a
  mis-called write here is somebody's medical record.
- **No HTTP transport.** `MCPServer` supports `streamable-http`, but serving
  it properly needs a `TokenVerifier` and the environment-variable scheme
  above does not translate to a multi-client listener. stdio is what desktop
  clients launch, so it is what is wired up.
- **No `Patient` resource or demographics.** The tools return measurements,
  documents and alerts, not identity.

## Measuring it

`eval/run_eval.py --stages tool_use` scores whether a model picks the right
tool with the right arguments, over `eval/testsets/tool_use_v1.jsonl`. The
tool specs are read off this running server rather than copied, so the number
measures the descriptions that actually ship — edit one into ambiguity and
the score moves. See `eval/EXPERIMENTS.md` for the result and for why it is
not a gated metric.
