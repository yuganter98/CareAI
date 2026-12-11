PY ?= python

.PHONY: help corpus testsets eval eval-retrieval eval-full check-llm compare gate pgvector eval-pgvector mcp mcp-inspector test clean-eval

help:
	@echo "corpus          generate the synthetic report corpus (eval/data, gitignored)"
	@echo "testsets        build extraction/risk/question/injection test sets"
	@echo "eval            index + retrieval scoring (no LLM needed)"
	@echo "eval-full       every stage, including the LLM ones (needs an endpoint)"
	@echo "check-llm       one test call to the configured LLM, then exit"
	@echo "compare         significance-test the retrieval paths in RESULTS=<file>"
	@echo "gate            check RESULTS=<file> against the CI floors in eval/gate.toml"
	@echo "pgvector        create the pgvector table (DATABASE_URL or --dsn)"
	@echo "eval-pgvector   retrieval scored against Postgres instead of FAISS"
	@echo "mcp             run the MCP server on stdio (needs CAREAI_API_TOKEN)"
	@echo "mcp-inspector   open MCP Inspector against the server"
	@echo "test            backend test suite"

corpus:
	$(PY) eval/generate_reports.py

testsets:
	$(PY) eval/build_testsets.py
	$(PY) eval/generate_injections.py

# The default run is the part that needs no LLM, so it works on a fresh clone.
eval: eval-retrieval

eval-retrieval:
	$(PY) eval/run_eval.py --stages index,retrieval,fhir --label baseline

eval-full: check-llm
	$(PY) eval/run_eval.py --stages all --label baseline

# Fails in one request rather than several hundred if the key or model is wrong.
check-llm:
	$(PY) eval/run_eval.py --check-llm

# A mean alone cannot say whether a change beat the noise of 80 questions.
RESULTS ?= eval/results/2026-11-27_week2.json
compare:
	$(PY) eval/compare.py $(RESULTS) --by-type

# What CI blocks a pull request on. Deterministic, so no API key needed.
gate:
	$(PY) eval/check_gate.py $(RESULTS)

pgvector:
	cd backend && $(PY) scripts/migrate_pgvector.py

# The same questions and the same corpus as `make eval`, scored against
# Postgres. The two should agree; that agreement is the migration's test.
eval-pgvector:
	VECTOR_BACKEND=pgvector $(PY) eval/run_eval.py --stages index,retrieval --label pgvector

# Launched by an MCP client, not run as a service. Useful by hand only to see
# that it starts; it waits on stdin for protocol traffic.
mcp:
	cd backend && $(PY) -m app.mcp

mcp-inspector:
	cd backend && npx @modelcontextprotocol/inspector $(PY) -m app.mcp

test:
	cd backend && $(PY) -m pytest -q

clean-eval:
	rm -rf eval/data eval/results
