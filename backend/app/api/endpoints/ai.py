from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import uuid

from app.api.deps import get_current_user, get_owned_report
from app.core.disclaimer import attach_disclaimer, with_disclaimer
from app.db.session import get_db
from app.core.config import settings
from app.core.rate_limit import limiter
from app.services.extraction import (ExtractionFailed, page_text,
                                     pages_for_report)
from app.db.models import User, Report
from app.agents.rag_pipeline import embed_and_store
from app.agents.report_analyzer import analyze_report, query_report

router = APIRouter()

class AnalyzeRequest(BaseModel):
    report_id: str

class QueryRequest(BaseModel):
    report_id: str
    question: str

@router.post("/analyze-report", response_model=Dict[str, Any])
@limiter.limit(settings.RATE_LIMIT_LLM)
async def api_analyze_report(
    request: Request,
    payload: AnalyzeRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    report = await get_owned_report(db, payload.report_id, current_user)
    report_uuid = report.id
        
    # 2. The report's text, from the database. Re-reading the uploaded file
    # here is what broke on an ephemeral host: this request can run on a
    # different instance from the upload, where that file never existed.
    try:
        pages = await pages_for_report(db, report)
        extracted_text = page_text(pages)
    except ExtractionFailed as e:
        # 422 rather than 500: nothing failed, the text is genuinely not
        # available, and the message says what to do about it.
        raise HTTPException(status_code=422, detail=str(e))
        
    # 3. Store text embeddings silently inside Local FAISS DB
    try:
        embed_and_store(report_id=payload.report_id, content=pages)
    except Exception as e:
        print(f"Warning: Chunking and Embedding failed cleanly - {e}")

    # 4. CRITICAL Update: Trigger structured Analytics Extractor!
    # Safeguard Context limit for Local LLMs
    safe_text = extracted_text[:14000] 
    
    from app.analytics.metrics_extractor import extract_and_store_metrics
    try:
        await extract_and_store_metrics(db, str(report_uuid), str(current_user.id), safe_text)
    except Exception as e:
        print(f"Warning: Structured analytics metric extraction failed - {e}")

    # 5. Generate primary AI Medical Summary 
    try:
        analysis_result = await analyze_report(safe_text)
        return attach_disclaimer(analysis_result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI Analysis failed: {e}")


@router.post("/query-report")
@limiter.limit(settings.RATE_LIMIT_LLM)
async def api_query_report(
    request: Request,
    payload: QueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    await get_owned_report(db, payload.report_id, current_user)

    try:
        answer = await query_report(report_id=payload.report_id, question=payload.question)
        return {"answer": with_disclaimer(answer)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI RAG Query failed: {e}")

@router.get("/health-insights")
@limiter.limit(settings.RATE_LIMIT_LLM)
async def api_health_insights(
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Personalized health insights: trend analysis + reference range checks
    + LLM-generated narrative, all validated via Pydantic.
    """
    from app.analytics.personalized_insights import generate_personalized_insights
    try:
        return attach_disclaimer(
            await generate_personalized_insights(db, str(current_user.id)))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Personalized insights failed: {e}")

# ========================================================
# PHASE 5: ORCHESTRATOR ROUTES (UPGRADED ARCHITECTURE)
# ========================================================

@router.post("/process-report", response_model=Dict[str, Any])
@limiter.limit(settings.RATE_LIMIT_LLM)
async def api_process_report(
    request: Request,
    payload: AnalyzeRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Phase 5 Orchestrated Workflow: Replaces legacy analyze-report.
    Uses the Multi-Agent Hivemind to process reports comprehensively.
    """
    from app.agents.pipeline import run_report_pipeline

    report = await get_owned_report(db, payload.report_id, current_user)
    report_uuid = report.id
        
    # 2. The report's text, from the database. Re-reading the uploaded file
    # here is what broke on an ephemeral host: this request can run on a
    # different instance from the upload, where that file never existed.
    try:
        pages = await pages_for_report(db, report)
        extracted_text = page_text(pages)
    except ExtractionFailed as e:
        # 422 rather than 500: nothing failed, the text is genuinely not
        # available, and the message says what to do about it.
        raise HTTPException(status_code=422, detail=str(e))
        
    # 3. Store FAISS vector graph
    try:
        embed_and_store(report_id=payload.report_id, content=pages)
    except Exception as e:
        print(f"Warning: FAISS chunking node failed: {e}")

    # 4. Fire Phase 3 Time-series Extractor globally
    # Safeguard Context limits specifically for Local LLM pipelines
    safe_text = extracted_text[:14000]

    from app.analytics.metrics_extractor import extract_and_store_metrics
    try:
        await extract_and_store_metrics(db, str(report_uuid), str(current_user.id), safe_text)
    except Exception as e:
        print(f"Warning: Structured SQL extraction failed - {e}")

    # 5. RUN THE AGENT GRAPH
    # `db` is passed separately rather than inside the state: graph state has
    # to be serialisable for a checkpoint to be written, and a database
    # session is not. See app/agents/graph.py.
    try:
        final_state = await run_report_pipeline(
            report_id=payload.report_id,
            report_text=safe_text,
            user_id=str(current_user.id),
            db=db,
        )
        return attach_disclaimer(final_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent graph failed: {e}")


@router.post("/agent-query")
@limiter.limit(settings.RATE_LIMIT_LLM)
async def api_agent_query(
    request: Request,
    payload: QueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Phase 5 Orchestrated User RAG QA Pipeline."""
    from app.agents.pipeline import answer_question

    # Ownership check — without it any logged-in user could read another
    # patient's report content through the RAG index.
    await get_owned_report(db, payload.report_id, current_user)

    try:
        result = await answer_question(payload.report_id, payload.question)
        return {"answer": with_disclaimer(
            result.get("answer", "No answer found."))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query workflow failed: {e}")


# ========================================================
# EXPLAINABILITY — "Why did the AI decide this?"
# ========================================================

class ExplainRequest(BaseModel):
    report_id: str
    question: str   # e.g. "Why was my risk level High?"

@router.post("/explain")
@limiter.limit(settings.RATE_LIMIT_LLM)
async def api_explain(
    request: Request,
    payload: ExplainRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Answers "why" questions about any AI-driven decision.
    Grounds every explanation in actual metric values and report content —
    never fabricates. Returns a validated ExplainabilityOutput.
    """
    from app.agents.explainability import explain

    await get_owned_report(db, payload.report_id, current_user)

    try:
        return attach_disclaimer(await explain(
            db=db,
            user_id=str(current_user.id),
            report_id=payload.report_id,
            question=payload.question,
        ))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability engine failed: {e}")


# ========================================================
# HEALTH COPILOT — Cross-Report Context-Aware Chat
# ========================================================

class CopilotMessage(BaseModel):
    role: str        # "user" or "assistant"
    content: str

class CopilotRequest(BaseModel):
    question: str
    history: Optional[List[CopilotMessage]] = None

@router.post("/copilot-chat")
@limiter.limit(settings.RATE_LIMIT_LLM)
async def api_copilot_chat(
    request: Request,
    payload: CopilotRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Health Copilot — context-aware chat across ALL patient reports + trends.
    Uses cross-report RAG + metric history for personalized guidance.
    """
    from app.agents.copilot import copilot_chat

    history = None
    if payload.history:
        history = [{"role": m.role, "content": m.content} for m in payload.history]

    try:
        answer = await copilot_chat(
            db=db,
            user_id=str(current_user.id),
            question=payload.question,
            conversation_history=history,
        )
        return {"answer": with_disclaimer(answer)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health Copilot failed: {e}")
