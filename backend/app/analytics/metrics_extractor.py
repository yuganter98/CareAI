import json
import logging
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import settings
from app.db.models import HealthMetric, Report

logger = logging.getLogger(__name__)

# Initialize secure async OpenAI Client
try:
    openai_client = AsyncOpenAI(
        api_key=settings.OPENAI_API_KEY or "lm-studio",
        base_url=settings.OPENAI_API_BASE or "http://localhost:1234/v1"
    )
except Exception as e:
    logger.error(f"Failed to initialize OpenAI client: {e}")
    openai_client = None

def parse_report_date(raw: Any) -> Optional[datetime]:
    """An ISO `YYYY-MM-DD` from the model into a datetime, or None.

    Deliberately strict. A date is used to place a reading on a timeline, so a
    misread one is worse than none: it reorders a patient's history silently,
    where a missing one falls back to the upload time and is merely imprecise.
    So no month-name parsing, no `DD/MM` versus `MM/DD` guessing - the prompt
    asks for one unambiguous format and anything else is refused.

    Future dates are refused too. A report cannot be collected tomorrow, and
    the usual cause is the model echoing a print date or inventing a year.
    """
    if not raw or not isinstance(raw, str):
        return None
    try:
        parsed = datetime.strptime(raw.strip(), "%Y-%m-%d")
    except ValueError:
        logger.info("Ignoring unparseable report date %r.", raw)
        return None
    # One day of slack for clocks and time zones, not a real tolerance.
    if parsed > datetime.utcnow() + timedelta(days=1):
        logger.info("Ignoring future report date %r.", raw)
        return None
    if parsed.year < 1900:
        logger.info("Ignoring implausible report date %r.", raw)
        return None
    return parsed


async def extract_metrics_and_date(
    report_text: str,
) -> Tuple[List[Dict[str, Any]], Optional[datetime]]:
    """Metrics and the date the samples were collected, from one LLM call.

    The date rides along with the metrics rather than getting a call of its
    own: it is read from the same header text the model is already holding, so
    a second request would double the cost and latency of extraction to
    re-read what it just saw.

    Returns ([{"name", "value", "unit"}], collected_on or None).
    """
    if not openai_client:
        logger.warning("OpenAI client not configured; skipping metrics extraction.")
        return [], None

    system_prompt = (
        "You are an expert clinical data extractor. "
        "Your goal is to extract strictly quantitative medical metrics from the text. "
        "Focus specifically on: Hemoglobin, Glucose, Creatinine, and Blood Pressure. "
        "Return a JSON object containing a single key called 'metrics' "
        "which is a list of objects. Each object must have exactly three keys: "
        "'name' (lowercase string, e.g., 'glucose', 'hemoglobin', 'creatinine'), "
        "'value' (Float number strictly), "
        "'unit' (string, e.g., 'mg/dL', 'g/dL'). "
        "If Blood Pressure is identified (e.g. 120/80), you MUST separate it into TWO objects: "
        "one named 'blood_pressure_systolic' (value: 120.0, unit 'mmHg') and "
        "one named 'blood_pressure_diastolic' (value: 80.0, unit 'mmHg'). "
        "If a metric is not present in the text, omit it. "
        "Return {\"metrics\": []} if no relevant metrics exist.\n"
        "Also return a second key 'collected_on': the date the specimen was "
        "collected or the report was issued, as a string in YYYY-MM-DD form. "
        "Prefer a collection or specimen date over a printed or reported date "
        "when the document gives both. "
        "Use null if the document does not state a date. Never guess a date, "
        "and never use today's date as a substitute.\n"
    )

    try:
        response = await openai_client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Extracted Medical Text:\n{report_text}"}
            ],
            temperature=0.1, # Extremely strict analytical extraction
        )
        
        result_content = response.choices[0].message.content
        start = result_content.find('{')
        end = result_content.rfind('}')
        if start != -1 and end != -1:
            result_content = result_content[start:end+1]
            
        parsed = json.loads(result_content)

        metrics: List[Dict[str, Any]] = []
        for item in parsed.get("metrics", []):
            # Safely cast and validate the float conversion
            try:
                val_float = float(item.get("value"))
            except (ValueError, TypeError):
                continue  # Skip corrupt metrics
            metrics.append({
                "name": str(item.get("name", "unknown")).lower(),
                "value": val_float,
                "unit": item.get("unit", ""),
            })

        collected_on = parse_report_date(parsed.get("collected_on"))
        logger.info("Extracted %d metrics from report text; collected_on=%s.",
                    len(metrics),
                    collected_on.date().isoformat() if collected_on else "none")
        return metrics, collected_on

    except Exception as e:
        logger.error(f"Failed to extract metrics through OpenAI: {e}")
        return [], None


async def extract_metrics(report_text: str) -> List[Dict[str, Any]]:
    """Just the metrics, for callers that have no use for the date.

    Kept as its own name because the eval harness scores this signature; the
    date was added without disturbing what the extraction metric measures.
    """
    metrics, _ = await extract_metrics_and_date(report_text)
    return metrics


async def extract_and_store_metrics(
    db: AsyncSession,
    report_id: str,
    user_id: str,
    report_text: str,
) -> List[HealthMetric]:
    """
    Extract metrics and insert them into PostgreSQL for one report.

    Each reading is stamped with the date on the document, falling back to
    when the report was uploaded. That fallback is the entire old behaviour,
    so a report with no readable date is no worse off than before; a report
    with one finally lands in the right place on the patient's timeline.
    """
    report_uuid = uuid.UUID(report_id)
    metrics, collected_on = await extract_metrics_and_date(report_text)

    # The report row carries the date too. The metrics could be re-derived
    # from it, but FHIR export, the copilot and the trend chart all read it
    # per reading, and a report with no metrics still has a date worth
    # keeping.
    report = await db.get(Report, report_uuid)
    if report is not None and collected_on is not None:
        report.report_date = collected_on

    # utcnow() rather than leaving the column default to fire: every reading
    # from one report must share a timestamp, and the default is evaluated
    # per row, which would spread them across the insert loop.
    recorded_at = collected_on or (
        getattr(report, "uploaded_at", None) or datetime.utcnow())

    stored_metrics = []
    for item in metrics:
        metric_record = HealthMetric(
            report_id=report_uuid,
            user_id=uuid.UUID(user_id),
            metric_name=item["name"],
            metric_value=item["value"],
            unit=item["unit"],
            recorded_at=recorded_at,
        )
        db.add(metric_record)
        stored_metrics.append(metric_record)

    if stored_metrics or (report is not None and collected_on is not None):
        await db.commit()

    logger.info("Stored %d metrics dated %s (%s).", len(stored_metrics),
                recorded_at.date().isoformat(),
                "from the report" if collected_on else "upload time, no date found")
    return stored_metrics
