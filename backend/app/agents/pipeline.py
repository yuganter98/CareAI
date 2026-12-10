"""
The report pipeline's entry point.

One function, so callers do not have to know whether the pipeline is a graph,
an orchestrator or a for-loop - which is the whole point of the port being
invisible from outside. `ai.py` called `orchestrator.process_event(...)`
before and calls this now.

The compiled graph is built once and reused. Compiling is cheap but not free,
and the previous design already kept a warmed singleton for the same reason.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _compiled():
    """The compiled graph, built once.

    The checkpointer comes from `current_checkpointer()`, which the app's
    lifespan has already set up. Caching the compile means the checkpointer is
    fixed for the process - which is correct, and also why startup has to run
    before the first request rather than after it.
    """
    from app.agents.checkpointing import current_checkpointer
    from app.agents.graph import build_graph

    return build_graph(checkpointer=current_checkpointer())


async def run_report_pipeline(
    *,
    report_id: str,
    report_text: str,
    user_id: str,
    db: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run a report through the agent graph and return the final state.

    `db` travels in the run config, not the state, because a checkpointed
    state must be serialisable and a session is not. The returned state is
    therefore already safe to serialise into an HTTP response - the old
    orchestrator had to strip `db` out of it first.
    """
    compiled = _compiled()
    config = {
        "configurable": {
            "db": db,
            # One thread per report, so a resumed run continues that report's
            # progress rather than starting a new one.
            "thread_id": f"report:{report_id}",
        }
    }
    fresh = {
        "report_id": report_id,
        "report_text": report_text,
        "user_id": user_id,
        "completed": [],
    }

    # A checkpointer on its own does NOT resume anything. `ainvoke(input)`
    # starts a new run on the thread; only `ainvoke(None)` continues the saved
    # one. Without this branch the checkpoints would be written faithfully,
    # read back, and then ignored - the analyzer would re-run and the most
    # expensive LLM call of the pipeline would be paid twice.
    payload = fresh
    if await _has_unfinished_run(compiled, config):
        logger.info("Resuming the interrupted run for report %s", report_id)
        payload = None

    state = await compiled.ainvoke(payload, config=config)
    return dict(state)


async def _has_unfinished_run(compiled, config) -> bool:
    """True when this report's thread has nodes still to run.

    `snapshot.next` is empty both for a thread that has never run and for one
    that finished, so a completed report still gets a fresh run when it is
    analysed again - re-analysis is not blocked by its own history.
    """
    try:
        snapshot = await compiled.aget_state(config)
    except Exception as exc:
        # No checkpointer compiled in, or the store is unreachable. Starting
        # fresh is always safe; refusing to analyse the report is not.
        logger.debug("No resumable state for %s (%s)",
                     config["configurable"].get("thread_id"), exc)
        return False
    return bool(snapshot and snapshot.next)


async def answer_question(report_id: str, question: str) -> Dict[str, Any]:
    """The query workflow, which was never a graph and does not need to be.

    The old orchestrator routed USER_QUERY through `process_event` to a single
    call of `query_report`. One node is not a graph; making it one would add a
    layer that explains nothing. Kept here so callers still have one module to
    import.
    """
    from app.agents.report_analyzer import query_report

    if not report_id or not question:
        raise ValueError("report_id and question are both required.")
    return {"answer": await query_report(report_id, question)}
