from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional
from pydantic import BaseModel, Field

from app.api.deps import get_current_user
from app.db.session import get_db
from app.db.models import User, EmergencyContact
from app.agents.emergency_agent import evaluate_and_trigger_emergency

router = APIRouter()

class EmergencyContactCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    # E.164-ish: optional leading +, then 7-15 digits (spaces/dashes allowed)
    phone_number: str = Field(pattern=r"^\+?[0-9][0-9 \-]{6,19}$")
    relation: Optional[str] = Field(default=None, max_length=50)

@router.post("/add-contact", status_code=status.HTTP_201_CREATED)
async def add_emergency_contact(
    payload: EmergencyContactCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Saves a new patient next-of-kin configuration strictly to their DB ID."""
    contact = EmergencyContact(
        user_id=current_user.id,
        name=payload.name,
        phone_number=payload.phone_number,
        relation=payload.relation
    )
    db.add(contact)
    await db.commit()
    await db.refresh(contact)
    return {"message": "Emergency contact added successfully", "contact_id": contact.id}

@router.post("/trigger-alert")
async def trigger_manual_alert(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Panic Button: Manually triggers the overarching emergency pipeline for immediate manual testing.
    Forces 'HIGH' risk payload into the dispatch pipeline dynamically.
    """
    mock_high_risk_payload = {
        "risk_level": "HIGH",
        "summary": "Manual panic button activated by patient.",
        "suggested_actions": ["Immediate physical assistance required."]
    }
    
    # Trigger the agent directly (Note: Production deployments offload this to Celery beat queues)
    # reason is given explicitly: there is no report behind a panic button, so
    # there are no measured values to derive one from, and the recorded alert
    # should say that rather than leave the field empty and look like a
    # measurement that failed.
    await evaluate_and_trigger_emergency(
        str(current_user.id),
        mock_high_risk_payload,
        db,
        reason="manual panic button activated by the patient",
    )
    
    return {"message": "Emergency notification pipeline triggered successfully."}
