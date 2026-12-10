"""
Conformance checks on an exported FHIR resource.

Why this file exists at all
---------------------------
`fhir.resources` validates structure and almost nothing else. Measured
against 8.4.0, it accepts every one of these:

    Observation(status="bogus-status", ...)          # not in the R4 value set
    valueQuantity={..., "code": "NOT_A_UCUM_CODE"}   # not a UCUM code
    {"valueQuantity": {...}, "dataAbsentReason": {}} # violates obs-6

So "the library built it without raising" is not a conformance result, and a
pass rate that only means that would be worthless. These checks cover the
value sets, the UCUM codes, the LOINC check digits and the two invariants
FHIR states for `Observation`.

What a pass rate here does and does not establish
-------------------------------------------------
This validator and the exporter next to it were written by the same hand, so
a 100% pass rate shows the export agrees with *this* reading of R4 -- not
that it conforms. That is a weaker claim and has to be read as one. The
check that does carry weight is the official HL7 `validator_cli`, which is
an independent implementation; `eval/validate_fhir_official.py` runs it and
records how often it agrees with this file. Treat that agreement number, not
this pass rate, as the conformance evidence.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app.fhir.terminology import (
    INTERPRETATION_CODES,
    INTERPRETATION_SYSTEM,
    LOINC_MAP,
    LOINC_SYSTEM,
    OBSERVATION_CATEGORY_SYSTEM,
    OBSERVATION_STATUSES,
    UCUM_SYSTEM,
)

# The UCUM codes this export can legitimately emit. Deliberately a closed set
# taken from the mapping table: a UCUM expression parser would accept far
# more, and anything outside this set means the exporter went wrong rather
# than that a new unit became valid.
ALLOWED_UCUM = frozenset(entry["ucum"] for entry in LOINC_MAP.values())

ALLOWED_CATEGORIES = frozenset(entry["category"] for entry in LOINC_MAP.values())

_LOINC_FORMAT = re.compile(r"^\d{1,7}-\d$")

# A FHIR dateTime that carries a time must carry an offset: either Z or
# +hh:mm / -hh:mm.
_DATETIME_WITH_OFFSET = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$"
)

# The value[x] choices Observation allows; obs-6 is about exactly one of
# these being present.
_VALUE_FIELDS = (
    "valueQuantity",
    "valueCodeableConcept",
    "valueString",
    "valueBoolean",
    "valueInteger",
    "valueRange",
    "valueRatio",
    "valueSampledData",
    "valueTime",
    "valueDateTime",
    "valuePeriod",
)


def loinc_check_digit_ok(code: str) -> bool:
    """
    Whether a LOINC code's check digit is right.

    LOINC appends a Mod-10 check digit, computed over the preceding digits
    the same way a card number's is. It catches the realistic failure here --
    a transposed or mistyped code that still looks like a LOINC code -- which
    no value-set membership test would catch without shipping the whole LOINC
    table.
    """
    if not _LOINC_FORMAT.match(code or ""):
        return False
    payload, check = code.split("-")
    total = 0
    for position, digit in enumerate(reversed(payload)):
        value = int(digit)
        if position % 2 == 0:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return (10 - total % 10) % 10 == int(check)


def _codings(concept: Any) -> List[Dict[str, Any]]:
    if not isinstance(concept, dict):
        return []
    codings = concept.get("coding")
    return [c for c in codings if isinstance(c, dict)] if isinstance(codings, list) else []


def validate_observation(resource: Dict[str, Any]) -> List[str]:
    """
    Every conformance problem in one Observation, as plain sentences.

    An empty list means it passed. The list is not truncated at the first
    problem: a resource with three faults should report three, so that fixing
    one does not just reveal the next.
    """
    problems: List[str] = []

    if resource.get("resourceType") != "Observation":
        problems.append(
            f"resourceType is {resource.get('resourceType')!r}, not 'Observation'"
        )

    status = resource.get("status")
    if not status:
        problems.append("status is missing, and it is required in R4")
    elif status not in OBSERVATION_STATUSES:
        problems.append(f"status {status!r} is not in the R4 value set")

    # --- code: must carry a well-formed LOINC coding -------------------
    codings = _codings(resource.get("code"))
    if not codings:
        problems.append("code has no coding, so the resource says nothing about what was measured")
    else:
        loinc = [c for c in codings if c.get("system") == LOINC_SYSTEM]
        if not loinc:
            problems.append(f"code has no coding in {LOINC_SYSTEM}")
        for coding in loinc:
            code = coding.get("code") or ""
            if not _LOINC_FORMAT.match(code):
                problems.append(f"LOINC code {code!r} is not shaped like a LOINC code")
            elif not loinc_check_digit_ok(code):
                problems.append(f"LOINC code {code!r} has a bad check digit")
            if not coding.get("display"):
                problems.append(f"LOINC coding {code!r} has no display name")

    # --- category -------------------------------------------------------
    categories = resource.get("category")
    if not categories:
        problems.append("category is missing, so the resource does not say whether this is a lab result or a vital sign")
    else:
        for concept in categories if isinstance(categories, list) else []:
            for coding in _codings(concept):
                if coding.get("system") != OBSERVATION_CATEGORY_SYSTEM:
                    problems.append(
                        f"category coding system {coding.get('system')!r} is not the FHIR observation-category system"
                    )
                elif coding.get("code") not in ALLOWED_CATEGORIES:
                    problems.append(f"category code {coding.get('code')!r} is not one this export emits")

    # --- subject and time ----------------------------------------------
    reference = (resource.get("subject") or {}).get("reference") if isinstance(resource.get("subject"), dict) else None
    if not reference:
        problems.append("subject.reference is missing, so the result is not attached to anyone")
    elif not str(reference).startswith("Patient/"):
        problems.append(f"subject.reference {reference!r} does not point at a Patient")

    effective = resource.get("effectiveDateTime")
    if not effective:
        problems.append("effectiveDateTime is missing, so the result has no date")
    elif not _DATETIME_WITH_OFFSET.match(str(effective)):
        problems.append(
            f"effectiveDateTime {effective!r} has no timezone offset, which R4 requires once a time is given"
        )

    # --- obs-6 and obs-7 ------------------------------------------------
    present = [field for field in _VALUE_FIELDS if resource.get(field) is not None]
    has_absent_reason = resource.get("dataAbsentReason") is not None
    if len(present) > 1:
        problems.append(f"more than one value[x] is set: {', '.join(present)}")
    if present and has_absent_reason:
        problems.append("obs-6 violated: dataAbsentReason is set alongside a value")
    if not present and not has_absent_reason:
        problems.append("neither a value nor a dataAbsentReason is present")

    # --- the quantity itself --------------------------------------------
    quantity = resource.get("valueQuantity")
    if isinstance(quantity, dict):
        if quantity.get("value") is None:
            problems.append("valueQuantity has no value")
        system, code = quantity.get("system"), quantity.get("code")
        if system or code:
            if system != UCUM_SYSTEM:
                problems.append(f"valueQuantity.system {system!r} is not UCUM, but a code was given")
            if code not in ALLOWED_UCUM:
                problems.append(f"valueQuantity.code {code!r} is not a UCUM code this export emits")
            if not quantity.get("unit"):
                problems.append("valueQuantity has a UCUM code but no human-readable unit")

    # --- interpretation -------------------------------------------------
    for concept in resource.get("interpretation") or []:
        for coding in _codings(concept):
            if coding.get("system") != INTERPRETATION_SYSTEM:
                problems.append(
                    f"interpretation system {coding.get('system')!r} is not v3-ObservationInterpretation"
                )
            elif coding.get("code") not in INTERPRETATION_CODES:
                problems.append(f"interpretation code {coding.get('code')!r} is not one this export emits")

    # --- reference range -------------------------------------------------
    # A range in different units from the value is worse than no range: it
    # invites a comparison that is not valid.
    value_code = quantity.get("code") if isinstance(quantity, dict) else None
    for entry in resource.get("referenceRange") or []:
        if not isinstance(entry, dict):
            continue
        if not entry.get("low") and not entry.get("high") and not entry.get("text"):
            problems.append("a referenceRange entry is empty")
        for bound in ("low", "high"):
            limit = entry.get(bound)
            if isinstance(limit, dict) and limit.get("code") != value_code:
                problems.append(
                    f"referenceRange.{bound} is in {limit.get('code')!r} but the value is in {value_code!r}"
                )

    return problems


def validate_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Check a whole bundle and summarise the result.

    Returns the counts the eval harness reports, plus every problem found, so
    a failure can be read without rerunning anything.
    """
    problems: Dict[str, List[str]] = {}

    if bundle.get("resourceType") != "Bundle":
        problems["<bundle>"] = [f"resourceType is {bundle.get('resourceType')!r}, not 'Bundle'"]
    bundle_type = bundle.get("type")
    if bundle_type != "searchset":
        problems.setdefault("<bundle>", []).append(
            f"bundle type is {bundle_type!r}; a search response should be 'searchset'"
        )

    entries = bundle.get("entry") or []
    total = bundle.get("total")
    if total is not None and total != len(entries):
        problems.setdefault("<bundle>", []).append(
            f"bundle total is {total} but it carries {len(entries)} entries"
        )

    for index, entry in enumerate(entries):
        resource = (entry or {}).get("resource") or {}
        found = validate_observation(resource)
        if found:
            problems[str(resource.get("id") or f"entry[{index}]")] = found

    resource_count = len(entries)
    failed = len([key for key in problems if not key.startswith("<")])
    return {
        "resources": resource_count,
        "passed": resource_count - failed,
        "failed": failed,
        "pass_rate": (resource_count - failed) / resource_count if resource_count else None,
        "bundle_level_problems": problems.get("<bundle>", []),
        "problems": {k: v for k, v in problems.items() if not k.startswith("<")},
    }
