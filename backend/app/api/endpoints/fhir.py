"""
FHIR R4 read access to the logged-in user's extracted lab values.

Ownership is enforced the same way every other endpoint here enforces it: a
`user_id` filter in SQL, driven by the authenticated user and never by a
query parameter. There is deliberately no `?patient=` parameter. An export
endpoint that took a patient id would be one missing filter away from serving
one user's results to another, and the FHIR convention of identifying the
subject in the query buys nothing when a session can only ever see itself.
"""
from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.api.deps import get_current_user
from app.db.models import HealthMetric, User
from app.db.session import get_db
from app.fhir.export import bundle_from_metrics
from app.fhir.terminology import LOINC_MAP
from app.fhir.validate import validate_bundle

router = APIRouter()

# FHIR's own media type. A client asking for application/json still gets the
# same bytes; this only makes the content type honest for one that cares.
FHIR_JSON = "application/fhir+json"


def _metric_names_for_loinc(code: str) -> list:
    """Which CareAI metric names carry a given LOINC code."""
    return [name for name, entry in LOINC_MAP.items() if entry["code"] == code]


@router.get("/Observation", response_class=Response)
async def search_observations(
    code: Optional[str] = Query(
        default=None,
        description="Filter by LOINC code, bare or as 'http://loinc.org|2345-7'.",
    ),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    The user's lab values as a FHIR R4 `Bundle` of `Observation` resources.

    Metrics CareAI has no LOINC code for are left out rather than exported
    under a guessed one, so this bundle can be narrower than
    `/api/v1/metrics/trends` over the same data. That is the intended
    behaviour: this endpoint speaks a standard, and a resource is only
    standard if its code means what it says.
    """
    statement = select(HealthMetric).where(HealthMetric.user_id == current_user.id)

    if code:
        # Accept the FHIR token form `system|code` as well as a bare code.
        wanted = code.split("|", 1)[1] if "|" in code else code
        names = _metric_names_for_loinc(wanted.strip())
        if not names:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No metric is mapped to LOINC code {wanted!r}. "
                    f"This export covers: "
                    + ", ".join(
                        f"{entry['code']} ({name})" for name, entry in LOINC_MAP.items()
                    )
                ),
            )
        statement = statement.where(HealthMetric.metric_name.in_(names))

    result = await db.execute(statement.order_by(HealthMetric.recorded_at.asc()))
    bundle = bundle_from_metrics(result.scalars().all())

    # model_dump_json rather than returning the model: FastAPI would re-encode
    # it through its own serialiser, which drops the FHIR choice-type field
    # names (`valueQuantity` and friends) that make the resource readable.
    return Response(content=bundle.model_dump_json(), media_type=FHIR_JSON)


@router.get("/Observation/$validate", response_class=Response)
async def validate_own_observations(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    Run CareAI's own conformance checks over this user's export.

    This is a self-check, not an authority: `app/fhir/validate.py` says in
    full what its pass rate does and does not establish. It is here because
    the number is only meaningful on real data, and because a caller
    integrating against this endpoint deserves to see the export audited
    rather than asserted.
    """
    result = await db.execute(
        select(HealthMetric)
        .where(HealthMetric.user_id == current_user.id)
        .order_by(HealthMetric.recorded_at.asc())
    )
    bundle = bundle_from_metrics(result.scalars().all())
    report = validate_bundle(json.loads(bundle.model_dump_json()))
    report["validator"] = "CareAI app/fhir/validate.py (not the HL7 validator)"
    return Response(content=json.dumps(report, indent=2), media_type="application/json")


@router.get("/metadata")
async def capability_statement() -> dict:
    """
    What this server supports, in the shape FHIR clients look for.

    Minimal on purpose. CareAI is not a FHIR server; it exports one resource
    type, read-only, and saying so plainly is more useful to a client than a
    generated statement claiming interactions that are not implemented.
    """
    return {
        "resourceType": "CapabilityStatement",
        "status": "active",
        "date": "2026-12-10",
        "kind": "instance",
        "software": {"name": "CareAI"},
        "fhirVersion": "4.0.1",
        "format": ["application/fhir+json"],
        "rest": [
            {
                "mode": "server",
                "resource": [
                    {
                        "type": "Observation",
                        "interaction": [{"code": "search-type"}],
                        "searchParam": [
                            {"name": "code", "type": "token",
                             "documentation": "LOINC code; only the five CareAI extracts are mapped."}
                        ],
                    }
                ],
            }
        ],
    }
