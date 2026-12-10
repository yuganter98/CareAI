"""
Build FHIR R4 `Observation` resources from CareAI's extracted lab values.

Which FHIR version this is
--------------------------
`fhir.resources` 8.x ships R5 at the top level and R4B under
`fhir.resources.R4B`; there is no separate R4 package. We import R4B, which
for `Observation` and `Bundle` is identical to R4 -- R4B changed neither
resource -- so the output is R4-conformant. The import is kept in one place
here so that is true of the whole export.

What is deliberately not exported
---------------------------------
No `Patient` resource. The bundle carries a reference to `Patient/<user id>`
and nothing else about the person: CareAI's user row holds a name, an email,
a phone number and an address, and none of that is needed to make a lab
result interpretable. `app/core/redaction.py` exists to keep identifiers out
of places they do not belong, and an export endpoint is exactly such a place.
A caller who needs demographics is talking to the wrong system.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from fhir.resources.R4B.bundle import Bundle
from fhir.resources.R4B.observation import Observation

from app.core.reference_ranges import REFERENCE_RANGES, assess, BUCKET_SEVERITY
from app.fhir.terminology import (
    CATEGORY_DISPLAY,
    INTERPRETATION_SYSTEM,
    LOINC_SYSTEM,
    OBSERVATION_CATEGORY_SYSTEM,
    UCUM_SYSTEM,
    canonical_unit,
    loinc_for,
)

logger = logging.getLogger(__name__)

METRIC_IDENTIFIER_SYSTEM = "urn:careai:health-metric"
REPORT_IDENTIFIER_SYSTEM = "urn:careai:report"


def interpretation_for(metric: str, value: float) -> Optional[Tuple[str, str]]:
    """
    The v3-ObservationInterpretation code for a reading, as (code, display).

    Direction comes from the reference range, not from the bucket name. This
    matters more than it looks: `reference_ranges` uses bucket names to mean
    "how alarming", so a haemoglobin of 9 g/dL sits in the bucket called
    `elevated` while being a *low* reading. Emitting H for it would invert
    the clinical meaning for every downstream reader.

    Reading the range directly also closes a gap in that table. Its
    haemoglobin buckets only cover the low side, so `assess()` falls through
    to `normal` for a reading of 25 g/dL. Here the same reading is at or
    above the top of the normal range, so it is reported as H. The table is
    left as it is -- it predates this work and the risk floor depends on its
    behaviour -- and the direction is derived here instead.
    """
    ranges = REFERENCE_RANGES.get(str(metric or "").lower())
    if not ranges:
        return None
    normal = ranges.get("normal")
    if not normal:
        return None
    low, high = normal
    critical = BUCKET_SEVERITY.get(assess(metric, value), 0) >= 3
    if value < low:
        return ("LL", "Critical low") if critical else ("L", "Low")
    if value >= high:
        return ("HH", "Critical high") if critical else ("H", "High")
    return ("N", "Normal")


def _as_utc(moment: Optional[datetime]) -> str:
    """
    An instant as a FHIR `dateTime`, always with an offset.

    FHIR requires a timezone offset on any dateTime that includes a time, and
    the database stores naive timestamps written by `datetime.utcnow`. Those
    are UTC in fact but not in type, so serialising one unchanged yields a
    dateTime with no offset, which is invalid. Naive values are therefore
    labelled UTC rather than left to the serialiser.
    """
    moment = moment or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def observation_from_metric(metric: Any) -> Optional[Observation]:
    """
    One `HealthMetric` row as an `Observation`, or None if it cannot be
    exported faithfully.

    Returns None in two cases, both of which are a refusal rather than a
    failure: the metric has no LOINC code in our table, or it has no numeric
    value. In neither case is there a resource worth emitting -- a reading
    with no value and no `dataAbsentReason` violates FHIR's own obs-6
    invariant, and one under a guessed code is actively misleading.
    """
    entry = loinc_for(getattr(metric, "metric_name", None))
    if not entry:
        return None

    value = getattr(metric, "metric_value", None)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    name = str(metric.metric_name).strip().lower()
    unit = canonical_unit(name, getattr(metric, "unit", None))

    quantity: Dict[str, Any] = {"value": value}
    if unit:
        # Only assert a UCUM code when the reported unit agrees with the one
        # this test is measured in. Where it does not, the number is exported
        # with the unit as written and no code, so a receiving system can see
        # that it is uncoded instead of trusting a code we invented.
        quantity.update({"unit": unit, "system": UCUM_SYSTEM, "code": entry["ucum"]})
    else:
        reported = str(getattr(metric, "unit", "") or "").strip()
        if reported:
            quantity["unit"] = reported

    resource: Dict[str, Any] = {
        "id": str(metric.id),
        "status": "final",
        "category": [
            {
                "coding": [
                    {
                        "system": OBSERVATION_CATEGORY_SYSTEM,
                        "code": entry["category"],
                        "display": CATEGORY_DISPLAY[entry["category"]],
                    }
                ]
            }
        ],
        "code": {
            "coding": [
                {
                    "system": LOINC_SYSTEM,
                    "code": entry["code"],
                    "display": entry["display"],
                }
            ],
            "text": entry["display"],
        },
        "subject": {"reference": f"Patient/{metric.user_id}"},
        "effectiveDateTime": _as_utc(getattr(metric, "recorded_at", None)),
        "valueQuantity": quantity,
        "identifier": [
            {"system": METRIC_IDENTIFIER_SYSTEM, "value": str(metric.id)},
            {"system": REPORT_IDENTIFIER_SYSTEM, "value": str(metric.report_id)},
        ],
    }

    # Reference range and interpretation both describe the value against a
    # scale, so neither is safe to attach when the unit did not agree.
    if unit:
        interpretation = interpretation_for(name, value)
        if interpretation:
            code, display = interpretation
            resource["interpretation"] = [
                {
                    "coding": [
                        {
                            "system": INTERPRETATION_SYSTEM,
                            "code": code,
                            "display": display,
                        }
                    ]
                }
            ]
        normal = REFERENCE_RANGES.get(name, {}).get("normal")
        if normal:
            low, high = normal
            bounds: Dict[str, Any] = {}
            if low is not None and low > float("-inf"):
                bounds["low"] = {
                    "value": low,
                    "unit": unit,
                    "system": UCUM_SYSTEM,
                    "code": entry["ucum"],
                }
            if high is not None and high < float("inf"):
                bounds["high"] = {
                    "value": high,
                    "unit": unit,
                    "system": UCUM_SYSTEM,
                    "code": entry["ucum"],
                }
            if bounds:
                resource["referenceRange"] = [bounds]

    try:
        return Observation.model_validate(resource)
    except Exception as exc:  # pragma: no cover - construction is covered
        logger.warning("Could not build an Observation for metric %s: %s",
                       getattr(metric, "id", "?"), exc)
        return None


def observations_from_metrics(metrics: Iterable[Any]) -> List[Observation]:
    """Every metric that can be exported, in the order given."""
    built = []
    for metric in metrics:
        observation = observation_from_metric(metric)
        if observation is not None:
            built.append(observation)
    return built


def bundle_from_observations(
    observations: List[Observation],
    base_url: str = "urn:uuid:",
) -> Bundle:
    """
    A `searchset` bundle of the given observations.

    `searchset` is the right type for the response to a search interaction,
    which is what `GET /fhir/Observation` is. `total` is the number of
    resources in the bundle; this export never pages, so the two always
    agree.
    """
    entries = [
        {
            "fullUrl": f"{base_url}{observation.id}",
            "resource": observation,
            "search": {"mode": "match"},
        }
        for observation in observations
    ]
    return Bundle.model_validate(
        {"type": "searchset", "total": len(entries), "entry": entries}
    )


def bundle_from_metrics(metrics: Iterable[Any]) -> Bundle:
    """Metrics straight to a bundle, skipping those that cannot be exported."""
    return bundle_from_observations(observations_from_metrics(metrics))
