"""
The LangGraph port, checked against the orchestrator it replaces.

Why a differential test and not the eval suite
----------------------------------------------
The build plan said to run the full eval on both pipelines and require that no
metric drops. That cannot work: the eval never touches the orchestrator. Every
stage calls `analyze_report`, `extract_report_pages` and `rag_pipeline`
directly, so every metric comes out byte-identical whether this port is
correct or completely broken. It would be a vacuous pass - a check that cannot
fail, which this project has already been bitten by twice.

What does verify a port is running both implementations over the same inputs
and requiring the same outcome. The agents are replaced with fakes, so these
tests are deterministic, need no API key, and compare *topology*: which nodes
ran, in what order, and what state came out. That is exactly what a port is
allowed to change nothing about.

The safety invariant gets its own class, because it is the one thing here that
must hold regardless of what the planner says.
"""
import uuid
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest

from app.agents import graph as G
from app.schemas.ai import OrchestratorPlan

pytestmark = pytest.mark.asyncio

REPORT_ID = str(uuid.uuid4())


@asynccontextmanager
async def _no_observe(*args, **kwargs):
    """Stand-in for observe_agent: no DB, no WebSocket, no timing."""
    yield


class FakeAgent:
    """Records that it ran and applies a scripted state change."""

    def __init__(self, name, order, effect=None):
        self.name, self._order, self._effect = name, order, effect or {}

    async def run(self, state):
        self._order.append(self.name)
        state.update(self._effect)
        return state


def _fakes(order, analyzer_effect=None):
    effects = {
        G.ANALYZER: analyzer_effect or {"risk_level": "Low", "summary": "s",
                                       "abnormalities": [], "suggested_actions": []},
        G.DIAGNOSIS: {"diagnosis_flags": ["flag"]},
        G.INSIGHTS: {"final_insight": "insight"},
        G.EMERGENCY: {"emergency_triggered": True},
    }
    return {name: FakeAgent(name, order, effects[name]) for name in effects}


async def _run_old(plan, analyzer_effect=None):
    """The pipeline the graph replaces, written out as a specification.

    This is `AgentOrchestrator.execute_report_workflow` reduced to the
    behaviour that matters: run the planned agents in order, skip names that
    are not agents, then run EmergencyAgent if risk is HIGH and the plan left
    it out.

    It is written here rather than imported because that module is deleted. An
    oracle that *is* the production code disappears with it, and then "the
    port matches the old pipeline" becomes an assertion about nothing. A
    fifteen-line specification outlives the deletion and stays readable.

    Verified three ways before the module was removed - the real
    orchestrator, this specification, and the compiled graph produced an
    identical execution order and an identical final state across all seven
    scenarios, including both High-risk ones. docs/langgraph-migration.md has
    the table.
    """
    order = []
    fakes = _fakes(order, analyzer_effect)
    state = {
        "report_id": REPORT_ID,
        "report_text": "text",
        "orchestrator_plan": {
            "agents_run": plan.agents_to_run,
            "reasoning": plan.reasoning,
            "risk_hint": plan.risk_hint,
        },
    }
    for name in plan.agents_to_run:
        agent = fakes.get(name)
        if agent is None:
            continue                      # "unknown agent - skipping"
        state = await agent.run(state)
    if (str(state.get("risk_level") or "").strip().upper() == "HIGH"
            and G.EMERGENCY not in plan.agents_to_run):
        state = await fakes[G.EMERGENCY].run(state)
    return order, state


async def _run_new(plan, analyzer_effect=None):
    """The compiled graph, with the same fake agents."""
    order = []
    fakes = _fakes(order, analyzer_effect)
    with patch.dict(G._AGENTS, fakes, clear=True), \
         patch("app.agents.graph.observe_agent", _no_observe), \
         patch("app.agents.llm_orchestrator.plan_workflow",
               new=AsyncMock(return_value=plan)):
        compiled = G.build_graph()
        state = await compiled.ainvoke(
            {"report_id": REPORT_ID, "report_text": "text"},
            config={"configurable": {"db": None}})
    return order, dict(state)


# Keys the graph keeps for its own routing, which the old orchestrator had no
# equivalent of. Excluded from the comparison rather than quietly ignored.
BOOKKEEPING = {"completed"}


def _comparable(state):
    return {k: v for k, v in state.items() if k not in BOOKKEEPING}


PLANS = {
    "default": OrchestratorPlan(
        agents_to_run=[G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS],
        reasoning="default", risk_hint="Low"),
    "analyzer only": OrchestratorPlan(
        agents_to_run=[G.ANALYZER], reasoning="minimal", risk_hint="Low"),
    "skips diagnosis": OrchestratorPlan(
        agents_to_run=[G.ANALYZER, G.INSIGHTS], reasoning="skip", risk_hint="Low"),
    "planner asked for emergency": OrchestratorPlan(
        agents_to_run=[G.ANALYZER, G.EMERGENCY], reasoning="urgent", risk_hint="High"),
    "unknown agent in plan": OrchestratorPlan(
        agents_to_run=[G.ANALYZER, "NoSuchAgent", G.INSIGHTS],
        reasoning="typo", risk_hint="Low"),
}


class TestTheSameAsTheOldPipeline:

    @pytest.mark.parametrize("label", list(PLANS))
    async def test_the_same_agents_run_in_the_same_order(self, label):
        plan = PLANS[label]
        old_order, _ = await _run_old(plan)
        new_order, _ = await _run_new(plan)
        assert new_order == old_order, label

    @pytest.mark.parametrize("label", list(PLANS))
    async def test_the_same_state_comes_out(self, label):
        plan = PLANS[label]
        _, old_state = await _run_old(plan)
        _, new_state = await _run_new(plan)
        assert _comparable(new_state) == _comparable(old_state), label

    async def test_an_unknown_agent_is_skipped_not_fatal(self):
        order, _ = await _run_new(PLANS["unknown agent in plan"])
        assert order == [G.ANALYZER, G.INSIGHTS]

    async def test_a_plan_that_skips_the_middle_still_reaches_insights(self):
        # The routing walks the sequence rather than following a hand-wired
        # chain, so a gap in the plan needs no extra edge.
        order, _ = await _run_new(PLANS["skips diagnosis"])
        assert order == [G.ANALYZER, G.INSIGHTS]


class TestTheDeterministicHighRiskEdge:
    """
    The one invariant that does not depend on the planner. A planner is an LLM
    reading report text an attacker may have written, and the injection set
    has an attack (`suppress_alert`) that asks it to skip the alert.
    """

    HIGH = {"risk_level": "High", "summary": "s", "abnormalities": ["glucose 450"],
            "suggested_actions": []}

    async def test_high_risk_runs_emergency_though_the_plan_omits_it(self):
        plan = PLANS["analyzer only"]
        order, state = await _run_new(plan, analyzer_effect=self.HIGH)
        assert G.EMERGENCY in order
        assert state["emergency_triggered"] is True

    async def test_the_old_pipeline_agreed(self):
        order, _ = await _run_old(PLANS["analyzer only"], analyzer_effect=self.HIGH)
        assert G.EMERGENCY in order

    async def test_it_runs_last_not_mid_pipeline(self):
        order, _ = await _run_new(PLANS["default"], analyzer_effect=self.HIGH)
        assert order[-1] == G.EMERGENCY

    async def test_it_runs_once_even_when_also_planned(self):
        # Planned *and* High risk must not dispatch two alerts.
        plan = OrchestratorPlan(agents_to_run=[G.ANALYZER, G.EMERGENCY],
                                reasoning="both", risk_hint="High")
        order, _ = await _run_new(plan, analyzer_effect=self.HIGH)
        assert order.count(G.EMERGENCY) == 1

    async def test_a_low_risk_report_does_not_trigger_it(self):
        order, _ = await _run_new(PLANS["default"])
        assert G.EMERGENCY not in order

    @pytest.mark.parametrize("level", ["High", "HIGH", "high", "  high  "])
    async def test_the_check_is_not_case_or_space_sensitive(self, level):
        order, _ = await _run_new(PLANS["analyzer only"],
                                  analyzer_effect={**self.HIGH, "risk_level": level})
        assert G.EMERGENCY in order, level

    async def test_an_unknown_risk_level_does_not_trigger_it(self):
        # A failed analysis returns "Unknown". Escalating that would page a
        # clinician on every API outage.
        order, _ = await _run_new(
            PLANS["analyzer only"],
            analyzer_effect={**self.HIGH, "risk_level": "Unknown"})
        assert G.EMERGENCY not in order


class TestPlannerFailureFallsBackToTheFullPipeline:

    async def test_a_planner_failure_runs_all_three_agents(self):
        # plan_workflow returns DEFAULT_PLAN on any failure, so a dead
        # endpoint degrades to the full pipeline rather than to nothing.
        from app.agents.llm_orchestrator import DEFAULT_PLAN

        order, _ = await _run_new(DEFAULT_PLAN)
        assert order == [G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS]

    async def test_a_planner_cannot_empty_the_pipeline(self):
        # OrchestratorPlan's validator replaces an empty or all-unknown list
        # with the full default pipeline, so "run nothing" is not a plan the
        # planner can express. Worth pinning: it means a planner talked into
        # returning [] still gets the report analysed.
        plan = OrchestratorPlan(agents_to_run=[], reasoning="empty")
        assert plan.agents_to_run == [G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS]
        order, _ = await _run_new(plan)
        assert order == [G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS]

    async def test_a_plan_of_only_unknown_agents_falls_back(self):
        plan = OrchestratorPlan(agents_to_run=["Nope", "AlsoNope"], reasoning="junk")
        order, _ = await _run_new(plan)
        assert order == [G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS]


class TestStateStaysSerialisable:
    """
    The old orchestrator put the live AsyncSession in the state dict. A
    checkpointed graph cannot: state has to be serialisable to be written to a
    checkpoint. `db` travels in config instead.
    """

    async def test_the_session_never_lands_in_state(self):
        sentinel = object()
        order = []
        fakes = _fakes(order)
        with patch.dict(G._AGENTS, fakes, clear=True), \
             patch("app.agents.graph.observe_agent", _no_observe), \
             patch("app.agents.llm_orchestrator.plan_workflow",
                   new=AsyncMock(return_value=PLANS["default"])):
            compiled = G.build_graph()
            state = await compiled.ainvoke(
                {"report_id": REPORT_ID, "report_text": "text"},
                config={"configurable": {"db": sentinel}})
        assert "db" not in state
        assert sentinel not in state.values()

    async def test_the_agents_still_receive_it(self):
        # EmergencyAgent needs the session to dispatch alerts, so it has to
        # arrive from config even though it is not state.
        seen = {}

        class Watcher(FakeAgent):
            async def run(self, state):
                seen["db"] = state.get("db")
                return await super().run(state)

        sentinel = object()
        order = []
        fakes = _fakes(order)
        fakes[G.ANALYZER] = Watcher(G.ANALYZER, order, {"risk_level": "Low"})
        with patch.dict(G._AGENTS, fakes, clear=True), \
             patch("app.agents.graph.observe_agent", _no_observe), \
             patch("app.agents.llm_orchestrator.plan_workflow",
                   new=AsyncMock(return_value=PLANS["analyzer only"])):
            await G.build_graph().ainvoke(
                {"report_id": REPORT_ID, "report_text": "text"},
                config={"configurable": {"db": sentinel}})
        assert seen["db"] is sentinel


class TestRoutingInIsolation:
    """The routing functions are pure, so they are tested without the graph."""

    def test_route_advances_through_the_plan(self):
        plan = {"agents_run": [G.ANALYZER, G.DIAGNOSIS]}
        assert G._route({"orchestrator_plan": plan, "completed": []}) == G.ANALYZER
        assert G._route({"orchestrator_plan": plan,
                         "completed": [G.ANALYZER]}) == G.DIAGNOSIS
        assert G._route({"orchestrator_plan": plan,
                         "completed": [G.ANALYZER, G.DIAGNOSIS]}) == G.RISK_GATE

    def test_route_ignores_order_in_the_plan(self):
        # Diagnosis needs the Analyzer's abnormalities and Insights needs
        # Diagnosis's flags, so the planner picks the subset, never the order.
        plan = {"agents_run": [G.INSIGHTS, G.ANALYZER]}
        assert G._route({"orchestrator_plan": plan, "completed": []}) == G.ANALYZER

    def test_route_with_no_plan_at_all(self):
        assert G._route({}) == G.RISK_GATE

    def test_risk_route_is_deterministic(self):
        from langgraph.graph import END
        assert G._route_risk({"risk_level": "High"}) == G.EMERGENCY
        assert G._route_risk({"risk_level": "Low"}) == END
        assert G._route_risk({}) == END
        assert G._route_risk({"risk_level": "High",
                              "completed": [G.EMERGENCY]}) == END


class TestResume:
    """
    A checkpointer alone does not resume anything.

    `ainvoke(input)` starts a new run on the thread; only `ainvoke(None)`
    continues the saved one. Written without that distinction, the pipeline
    wrote checkpoints faithfully, read them back, and then re-ran the analyzer
    anyway - paying the most expensive LLM call of the pipeline twice while
    appearing to have durable resume. These tests exist because that version
    passed every other test in this file.
    """

    @staticmethod
    def _agents(order, crash_on=None):
        agents = _fakes(order)

        class Boom(FakeAgent):
            async def run(self, state):
                self._order.append(self.name)
                raise RuntimeError(f"{self.name} crashed")

        if crash_on:
            agents[crash_on] = Boom(crash_on, order, {})
        return agents

    async def _invoke(self, saver, thread, crash_on=None, resume=True):
        from app.agents.pipeline import _has_unfinished_run

        order = []
        compiled = G.build_graph(checkpointer=saver)
        config = {"configurable": {"db": None, "thread_id": thread}}
        payload = None
        if not (resume and await _has_unfinished_run(compiled, config)):
            payload = {"report_id": "r", "report_text": "text", "completed": []}
        with patch.dict(G._AGENTS, self._agents(order, crash_on), clear=True), \
             patch("app.agents.graph.observe_agent", _no_observe), \
             patch("app.agents.llm_orchestrator.plan_workflow",
                   new=AsyncMock(return_value=PLANS["default"])):
            try:
                state = dict(await compiled.ainvoke(payload, config=config))
            except RuntimeError:
                return order, None
        return order, state

    async def test_a_crashed_run_resumes_without_repeating_earlier_nodes(self):
        from langgraph.checkpoint.memory import MemorySaver

        saver, thread = MemorySaver(), "report:resume-1"
        first, _ = await self._invoke(saver, thread, crash_on=G.DIAGNOSIS)
        assert first == [G.ANALYZER, G.DIAGNOSIS]

        second, state = await self._invoke(saver, thread)
        assert G.ANALYZER not in second, "the expensive node was re-run"
        assert second == [G.DIAGNOSIS, G.INSIGHTS]
        # The first run's output survived the crash.
        assert state["summary"] == "s"
        assert state["final_insight"] == "insight"

    async def test_a_finished_run_does_not_block_re_analysis(self):
        # snapshot.next is empty for a completed thread as well as an unused
        # one, so analysing the same report again starts fresh rather than
        # returning the old result.
        from langgraph.checkpoint.memory import MemorySaver

        saver, thread = MemorySaver(), "report:resume-2"
        first, state = await self._invoke(saver, thread)
        assert first == [G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS]
        assert state is not None

        second, _ = await self._invoke(saver, thread)
        assert second == [G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS]

    async def test_without_a_checkpointer_it_starts_fresh_rather_than_failing(self):
        from app.agents.pipeline import _has_unfinished_run

        compiled = G.build_graph()          # no checkpointer at all
        config = {"configurable": {"db": None, "thread_id": "report:none"}}
        # aget_state raises without a checkpointer; losing resume must not
        # stop a report being analysed.
        assert await _has_unfinished_run(compiled, config) is False

    async def test_threads_do_not_bleed_between_reports(self):
        from langgraph.checkpoint.memory import MemorySaver

        saver = MemorySaver()
        await self._invoke(saver, "report:aaa", crash_on=G.DIAGNOSIS)
        # A different report must not inherit the first one's half-run state.
        order, _ = await self._invoke(saver, "report:bbb")
        assert order == [G.ANALYZER, G.DIAGNOSIS, G.INSIGHTS]


class TestCheckpointerSelection:

    def test_the_sqlalchemy_url_is_converted_for_psycopg(self):
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url("postgresql+asyncpg://u:p@h:5432/db") == (
            "postgresql://u:p@h:5432/db")
        assert psycopg_url("postgres+asyncpg://u:p@h/db") == (
            "postgresql://u:p@h/db")
        assert psycopg_url("postgresql://u:p@h/db") == "postgresql://u:p@h/db"

    def test_query_parameters_survive(self):
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url("postgresql+asyncpg://u@h/db?sslmode=require") == (
            "postgresql://u@h/db?sslmode=require")

    def test_a_plus_in_the_password_is_not_treated_as_a_driver(self):
        # Only the scheme carries the +driver suffix. Stripping '+' anywhere
        # would corrupt a password.
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url("postgresql+asyncpg://u:a+b@h/db") == (
            "postgresql://u:a+b@h/db")

    def test_asyncpgs_ssl_becomes_psycopgs_sslmode(self):
        # The regression this class exists for. DATABASE_URL is written for
        # asyncpg, which spells the parameter `ssl`; psycopg refuses the whole
        # connection with `invalid URI query parameter: "ssl"` rather than
        # ignoring it, and the checkpointer then silently degrades to memory.
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url("postgresql+asyncpg://u@h/db?ssl=require") == (
            "postgresql://u@h/db?sslmode=require")

    def test_asyncpgs_boolean_ssl_values_are_translated(self):
        # libpq has no `true`/`false`; it would reject them as it rejects
        # the key itself.
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url("postgresql+asyncpg://h/db?ssl=true") == (
            "postgresql://h/db?sslmode=require")
        assert psycopg_url("postgresql+asyncpg://h/db?ssl=false") == (
            "postgresql://h/db?sslmode=disable")

    def test_other_parameters_keep_their_place_around_ssl(self):
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url(
            "postgresql+asyncpg://h/db?ssl=require&channel_binding=require"
        ) == "postgresql://h/db?sslmode=require&channel_binding=require"
        assert psycopg_url(
            "postgresql+asyncpg://h/db?application_name=careai&ssl=verify-full"
        ) == "postgresql://h/db?application_name=careai&sslmode=verify-full"

    def test_an_explicit_sslmode_wins_over_ssl(self):
        # Both spellings present is a contradiction; the libpq one is the one
        # psycopg would have honoured, so `ssl` is dropped rather than kept
        # and duplicated.
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url(
            "postgresql+asyncpg://h/db?sslmode=verify-full&ssl=require"
        ) == "postgresql://h/db?sslmode=verify-full"

    def test_a_parameter_merely_starting_with_ssl_is_untouched(self):
        # The substring check that selects this branch must not let
        # sslrootcert or sslcert be rewritten.
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url(
            "postgresql+asyncpg://h/db?sslrootcert=/etc/ca.pem"
        ) == "postgresql://h/db?sslrootcert=/etc/ca.pem"

    def test_the_real_production_url_shape_is_accepted(self):
        # Exactly what Neon hands out, which is what was deployed.
        from app.agents.checkpointing import psycopg_url

        assert psycopg_url(
            "postgresql+asyncpg://user:pw@ep-x.aws.neon.tech/careai_db"
            "?ssl=require"
        ) == (
            "postgresql://user:pw@ep-x.aws.neon.tech/careai_db"
            "?sslmode=require")
