"""
The code systems CareAI's FHIR export uses, and the mapping from its own
metric names onto them.

Scope, stated plainly
---------------------
This table covers the five analytes CareAI actually extracts, which are the
five in `app/core/reference_ranges.py`: glucose, hemoglobin, creatinine and
the two blood-pressure components. It is not a general LOINC mapping and is
not meant to be read as one. A metric with no entry here is not exported,
rather than exported under a guessed code -- a wrong LOINC code is worse than
a missing resource, because a receiving system will happily file it against
the wrong test.

Every code below was checked against loinc.org rather than recalled.

A note on units
---------------
`unit` and `ucum` differ on purpose. UCUM is a formal syntax, so the code for
millimetres of mercury is `mm[Hg]`, while the string a human expects to read
is `mmHg`. FHIR wants both: `Quantity.unit` is the display string and
`Quantity.code` is the machine-comparable UCUM code. Writing `mmHg` into
`code` is the single most common way to produce a resource that validates
structurally and is still wrong, so the two are kept in separate fields here
and the UCUM codes are only ever read from this table.
"""
from __future__ import annotations

from typing import Dict, Optional

LOINC_SYSTEM = "http://loinc.org"
UCUM_SYSTEM = "http://unitsofmeasure.org"
INTERPRETATION_SYSTEM = (
    "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation"
)
OBSERVATION_CATEGORY_SYSTEM = (
    "http://terminology.hl7.org/CodeSystem/observation-category"
)

# CareAI metric name -> its LOINC code, display name and units.
#
# `display` is the LOINC Long Common Name. `category` is the FHIR observation
# category: the two blood-pressure components are vital signs, not laboratory
# results, and labelling them `laboratory` is a conformance error that no
# structural check would catch.
LOINC_MAP: Dict[str, Dict[str, str]] = {
    "glucose": {
        "code": "2345-7",
        "display": "Glucose [Mass/volume] in Serum or Plasma",
        "unit": "mg/dL",
        "ucum": "mg/dL",
        "category": "laboratory",
    },
    "hemoglobin": {
        "code": "718-7",
        "display": "Hemoglobin [Mass/volume] in Blood",
        "unit": "g/dL",
        "ucum": "g/dL",
        "category": "laboratory",
    },
    "creatinine": {
        "code": "2160-0",
        "display": "Creatinine [Mass/volume] in Serum or Plasma",
        "unit": "mg/dL",
        "ucum": "mg/dL",
        "category": "laboratory",
    },
    "blood_pressure_systolic": {
        "code": "8480-6",
        "display": "Systolic blood pressure",
        "unit": "mmHg",
        "ucum": "mm[Hg]",
        "category": "vital-signs",
    },
    "blood_pressure_diastolic": {
        "code": "8462-4",
        "display": "Diastolic blood pressure",
        "unit": "mmHg",
        "ucum": "mm[Hg]",
        "category": "vital-signs",
    },
}

CATEGORY_DISPLAY = {"laboratory": "Laboratory", "vital-signs": "Vital Signs"}

# Spellings of each canonical unit that mean the same thing. The extractor is
# an LLM, so the unit it returns for a glucose reading may be "mg/dl",
# "MG/DL" or "mg per dL"; all three are that unit and may be exported under
# its UCUM code. Anything NOT listed here is treated as a genuine
# disagreement about what was measured -- see `canonical_unit`.
_UNIT_ALIASES: Dict[str, str] = {
    "mg/dl": "mg/dL",
    "mg/dL": "mg/dL",
    "mgdl": "mg/dL",
    "mg per dl": "mg/dL",
    "mg/100ml": "mg/dL",
    "g/dl": "g/dL",
    "g/dL": "g/dL",
    "gm/dl": "g/dL",
    "gdl": "g/dL",
    "g per dl": "g/dL",
    "mmhg": "mmHg",
    "mm hg": "mmHg",
    "mm[hg]": "mmHg",
    "torr": "mmHg",
}

# The R4 value set for Observation.status, and the interpretation codes this
# export can emit. Both are checked by `app/fhir/validate.py`, because
# fhir.resources does not check either: it accepts `status="bogus"` without
# complaint.
OBSERVATION_STATUSES = frozenset(
    {
        "registered",
        "preliminary",
        "final",
        "amended",
        "corrected",
        "cancelled",
        "entered-in-error",
        "unknown",
    }
)

INTERPRETATION_CODES: Dict[str, str] = {
    "LL": "Critical low",
    "L": "Low",
    "N": "Normal",
    "H": "High",
    "HH": "Critical high",
}


def loinc_for(metric_name: str) -> Optional[Dict[str, str]]:
    """The LOINC entry for a CareAI metric name, or None if it has none."""
    return LOINC_MAP.get(str(metric_name or "").strip().lower())


def canonical_unit(metric_name: str, reported: Optional[str]) -> Optional[str]:
    """
    The canonical unit to export a reading under, or None when the reported
    unit contradicts the one this test is measured in.

    None is a deliberate outcome, not a failure to parse. If a glucose
    reading arrives in mmol/L, its value of 7.2 is normal in that unit and
    critically low in mg/dL. Exporting it as 7.2 mg/dL would turn a normal
    result into an alarming one, and attaching a mg/dL reference range to it
    would make a receiving system draw the same wrong conclusion. So the
    caller is told it cannot assert a unit code here, and exports the number
    without one.
    """
    entry = loinc_for(metric_name)
    if not entry:
        return None
    expected = entry["unit"]
    if reported is None or not str(reported).strip():
        # Nothing was recorded. The reference table defines what unit this
        # test is read in, and the extractor is instructed to use it, so the
        # canonical unit is the honest reading of a blank.
        return expected
    resolved = _UNIT_ALIASES.get(str(reported).strip().lower())
    return expected if resolved == expected else None
