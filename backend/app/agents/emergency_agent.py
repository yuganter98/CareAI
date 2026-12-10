"""Dispatching a HIGH-risk alert, and recording that it happened.

The dispatch half is original. The recording half was added with the MCP
server: before it, an alert existed only as a side effect - an email, some
SMS, a log line - and the risk level was never persisted anywhere. There was
no way to answer "what has this patient been alerted about?" short of
re-running the pipeline over every report they own, and `get_latest_alerts`
needs that answer.

Writing the row is deliberately the *last* thing this does, and its failure
is swallowed. An alert that went out but was not recorded is a bookkeeping
gap; an alert that was recorded but never sent, or an exception that stops
the SMS loop halfway, is a patient not warned.
"""
import logging
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.agents.risk_floor import floor_for
from app.core.redaction import redact
from app.db.models import Alert, EmergencyContact, User
from app.notifications import DELIVERY_MODE
from app.notifications.email_service import send_email
from app.notifications.sms_service import send_sms

logger = logging.getLogger(__name__)


def _measured_reason(analysis_result: dict, report_text: Optional[str]) -> Optional[str]:
    """Why the alert fired, in measured terms rather than the model's prose.

    Preference order is deliberate. The parsed values come first because the
    report text is attacker-controlled and the model's summary is what an
    injection gets to influence; the buckets come from numbers the risk floor
    read off the page. The model's own summary is never used: a stored reason
    is a record, and a record that an attacker can write is worse than no
    record at all.
    """
    if report_text:
        _, evidence = floor_for(report_text)
        buckets: Dict[str, str] = evidence.get("buckets") or {}
        if buckets:
            return "; ".join(f"{metric}: {bucket}"
                             for metric, bucket in sorted(buckets.items()))
        if not evidence.get("parsed_any"):
            # Worth recording as its own state. "No values could be read" is
            # not "nothing was wrong", and the floor's docstring explains why
            # that distinction is the one gap in the defence.
            return "no measurable values could be parsed from the report"

    # Second choice: evidence the floor already attached upstream.
    floor_note = ((analysis_result or {}).get("safety") or {}).get("risk_floor") or {}
    because = floor_note.get("because")
    if isinstance(because, dict) and because:
        return "; ".join(f"{m}: {b}" for m, b in sorted(because.items()))
    return None


async def _record_alert(
    db: AsyncSession,
    user_id: uuid.UUID,
    risk_level: str,
    reason: Optional[str],
    report_id: Optional[str],
    channels: str,
) -> None:
    """Persist the alert. Never raises: the notifications already went out."""
    try:
        report_uuid: Optional[uuid.UUID] = None
        if report_id:
            try:
                report_uuid = uuid.UUID(str(report_id))
            except (ValueError, TypeError):
                # A malformed id loses the link but must not lose the alert.
                logger.warning("Alert recorded without a report link: "
                               "unparseable report_id %r", report_id)

        db.add(Alert(
            user_id=user_id,
            report_id=report_uuid,
            risk_level=risk_level,
            reason=reason,
            channels=channels,
            delivery=DELIVERY_MODE,
        ))
        await db.commit()
    except Exception as exc:
        logger.error("[AGENT] Alert dispatched but not recorded: %s", exc)
        try:
            await db.rollback()
        except Exception:
            pass


async def evaluate_and_trigger_emergency(
    user_id: str,
    analysis_result: dict,
    db: AsyncSession,
    report_id: Optional[str] = None,
    report_text: Optional[str] = None,
    reason: Optional[str] = None,
):
    """
    Evaluates the analysis result. If risk_level == "HIGH", triggers the entire
    emergency notification pipeline and records an Alert row.

    Designed to be run asynchronously via FastAPI BackgroundTasks so it does not
    block HTTP responses.

    `report_id`, `report_text` and `reason` are optional so the original
    three-argument call still works. Supplying `report_text` gives the stored
    alert a measured reason; supplying `reason` overrides it, which is what
    the manual panic button does since it has no report to measure.
    """
    risk_level = analysis_result.get("risk_level", "").upper()

    if risk_level != "HIGH":
        logger.info(f"[AGENT] Evaluation cleared. Risk Level: {risk_level}")
        return

    logger.warning(f"[AGENT] HIGH risk detected for {user_id}. Initiating emergency protocols.")

    try:
        user_uuid = uuid.UUID(str(user_id))

        # Fetch patient
        user_result = await db.execute(select(User).where(User.id == user_uuid))
        user = user_result.scalars().first()
        if not user:
            logger.error(f"[AGENT] Emergency aborted. User {user_id} not found.")
            return

        # Fetch assigned emergency contacts
        contact_result = await db.execute(
            select(EmergencyContact).where(EmergencyContact.user_id == user_uuid)
        )
        emergency_contacts = contact_result.scalars().all()

        # Formulate action templates
        patient_alert_msg = "⚠️ Health Alert: Your recent CareAI report shows high risk. Please consult a doctor immediately."
        kin_alert_msg = f"⚠️ Emergency Alert: {user.name}'s recent health report indicates high risk. Please check on them immediately."

        channels: List[str] = []

        # 1. Alert the User via Email (Since User schema assumes email only)
        if await send_email(
            to_email=user.email,
            subject="URGENT: HIGH RISK Health Report Analyzed by CareAI",
            message=patient_alert_msg,
        ):
            channels.append("email:1")

        # 2. Alert the Next-of-Kin via SMS
        #
        # One contact's failure must not stop the others. Before this the loop
        # ran unguarded inside the outer try, so a single bad phone number
        # skipped every remaining contact *and* the alert record.
        sms_sent = 0
        for contact in emergency_contacts:
            try:
                if await send_sms(to_phone=contact.phone_number, message=kin_alert_msg):
                    sms_sent += 1
            except Exception as exc:
                logger.error("[AGENT] SMS to a contact failed: %s", redact(str(exc)))
        if sms_sent:
            channels.append(f"sms:{sms_sent}")

        logger.info(
            f"[AGENT] Protocol Complete: Emailed patient and SMS texted "
            f"{sms_sent} of {len(emergency_contacts)} emergency contacts.")

        await _record_alert(
            db=db,
            user_id=user_uuid,
            risk_level="HIGH",
            reason=reason or _measured_reason(analysis_result, report_text),
            report_id=report_id,
            channels="; ".join(channels) or "none",
        )

    except Exception as e:
        logger.error(f"[AGENT] Emergency execution failed critically: {e}")
