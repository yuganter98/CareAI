"""
The FHIR R4 export, and the conformance checks over it.

How these tests are organised, and why
--------------------------------------
Two thirds of this file is negative. A validator nobody has tried to fool is
indistinguishable from `return []`, and a pass rate produced by such a
validator is worse than no pass rate: it reads as evidence while being none.
`TestValidatorCatchesFaults` therefore breaks one thing at a time in an
otherwise-valid resource and requires that the specific fault is reported.

That matters here more than usual because the exporter and the validator were
written together. The pass rate they produce between them cannot establish
conformance to R4 -- only agreement with one reading of it. What these tests
*can* establish is that the validator discriminates, which is the part a
reader has no other way to check.
"""
import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.fhir.export import (
    bundle_from_metrics,
    interpretation_for,
    observation_from_metric,
)
from app.fhir.terminology import (
    LOINC_MAP,
    OBSERVATION_STATUSES,
    canonical_unit,
    loinc_for,
)
from app.fhir.validate import (
    loinc_check_digit_ok,
    validate_bundle,
    validate_observation,
)


def metric(name, value, unit=None, when=None):
    """A stand-in for a HealthMetric row; the exporter only reads attributes."""
    return SimpleNamespace(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        report_id=uuid.uuid4(),
        metric_name=name,
        metric_value=value,
        unit=unit,
        recorded_at=when or datetime(2026, 3, 4, 5, 6, 7),
    )


def as_dict(observation):
    return json.loads(observation.model_dump_json())


def valid_resource():
    """A resource the exporter really produced, for the fault tests to break."""
    return as_dict(observation_from_metric(metric("glucose", 210.0, "mg/dL")))


# ---------------------------------------------------------------- terminology


class TestTerminology:
    def test_every_mapped_loinc_code_has_a_valid_check_digit(self):
        """
        The one check that catches a mistyped LOINC code.

        Each code was copied from loinc.org, but a transposition while
        copying would survive review and produce resources that file against
        the wrong test in a receiving system.
        """
        bad = {
            name: entry["code"]
            for name, entry in LOINC_MAP.items()
            if not loinc_check_digit_ok(entry["code"])
        }
        assert bad == {}

    def test_every_mapped_metric_is_one_the_app_has_a_range_for(self):
        from app.core.reference_ranges import REFERENCE_RANGES

        assert set(LOINC_MAP) == set(REFERENCE_RANGES)

    def test_mmhg_is_coded_in_ucum_syntax_not_as_written(self):
        """
        `mm[Hg]` is the UCUM code; `mmHg` is the display string. Emitting the
        display string as the code is the most common way to produce a
        resource that passes a structural check and is still wrong.
        """
        for name in ("blood_pressure_systolic", "blood_pressure_diastolic"):
            assert LOINC_MAP[name]["ucum"] == "mm[Hg]"
            assert LOINC_MAP[name]["unit"] == "mmHg"

    def test_blood_pressure_is_a_vital_sign_not_a_lab_result(self):
        assert LOINC_MAP["blood_pressure_systolic"]["category"] == "vital-signs"
        assert LOINC_MAP["glucose"]["category"] == "laboratory"

    def test_unmapped_metric_has_no_entry(self):
        assert loinc_for("cholesterol") is None
        assert loinc_for("") is None
        assert loinc_for(None) is None

    @pytest.mark.parametrize(
        "reported", ["mg/dL", "mg/dl", "MG/DL", "mgdl", " mg/dL ", "mg per dl"]
    )
    def test_unit_spellings_that_mean_the_same_thing(self, reported):
        assert canonical_unit("glucose", reported) == "mg/dL"

    def test_blank_unit_falls_back_to_the_canonical_one(self):
        assert canonical_unit("glucose", None) == "mg/dL"
        assert canonical_unit("glucose", "  ") == "mg/dL"

    @pytest.mark.parametrize("reported", ["mmol/L", "mmol/l", "%", "g/L", "iu/mL"])
    def test_a_conflicting_unit_yields_no_canonical_unit(self, reported):
        """
        A glucose of 7.2 is normal in mmol/L and critically low in mg/dL.
        Silently relabelling it would invert the clinical meaning, so the
        exporter is told it cannot assert a unit here.
        """
        assert canonical_unit("glucose", reported) is None


# ------------------------------------------------------------- interpretation


class TestInterpretationDirection:
    """
    Direction must come from the reference range, not the bucket name.

    `reference_ranges` names its buckets by how alarming they are, so a low
    haemoglobin sits in one called `elevated`. Reading the bucket name would
    report a low reading as High for every anaemic patient.
    """

    @pytest.mark.parametrize(
        "value,expected",
        [(5.0, "LL"), (9.0, "L"), (11.5, "L"), (14.0, "N")],
    )
    def test_low_haemoglobin_is_reported_low(self, value, expected):
        assert interpretation_for("hemoglobin", value)[0] == expected

    def test_high_haemoglobin_is_reported_high_despite_the_bucket_gap(self):
        """
        The range table's haemoglobin buckets only cover the low side, so
        `assess()` calls 25 g/dL normal. Deriving direction from the range
        itself reports it as High instead. The table is left alone -- the
        risk floor depends on its behaviour -- and the fix lives here.
        """
        from app.core.reference_ranges import assess

        assert assess("hemoglobin", 25.0) == "normal"
        assert interpretation_for("hemoglobin", 25.0)[0] == "H"

    @pytest.mark.parametrize(
        "value,expected",
        [(40.0, "L"), (85.0, "N"), (150.0, "H"), (210.0, "HH")],
    )
    def test_glucose_direction_and_criticality(self, value, expected):
        assert interpretation_for("glucose", value)[0] == expected

    def test_critical_systolic_is_critical_high(self):
        assert interpretation_for("blood_pressure_systolic", 190.0)[0] == "HH"

    def test_unmapped_metric_gets_no_interpretation(self):
        assert interpretation_for("cholesterol", 220.0) is None


# -------------------------------------------------------------------- export


class TestExport:
    def test_a_normal_reading_exports_a_complete_observation(self):
        resource = as_dict(observation_from_metric(metric("glucose", 85.0, "mg/dL")))
        assert resource["resourceType"] == "Observation"
        assert resource["status"] == "final"
        assert resource["code"]["coding"][0]["code"] == "2345-7"
        assert resource["code"]["coding"][0]["system"] == "http://loinc.org"
        assert resource["valueQuantity"]["value"] == 85.0
        assert resource["valueQuantity"]["code"] == "mg/dL"
        assert resource["interpretation"][0]["coding"][0]["code"] == "N"
        assert resource["referenceRange"][0]["low"]["value"] == 70
        assert resource["referenceRange"][0]["high"]["value"] == 100

    def test_the_subject_is_a_patient_reference_and_nothing_more(self):
        """
        No demographics leave the server. The reference carries the user id
        and the bundle carries no Patient resource, so a name, email, phone
        number or address cannot escape through this endpoint.
        """
        row = metric("glucose", 85.0, "mg/dL")
        resource = as_dict(observation_from_metric(row))
        assert resource["subject"] == {"reference": f"Patient/{row.user_id}"}

    def test_a_naive_timestamp_is_exported_with_an_offset(self):
        """
        The database stores naive UTC. A FHIR dateTime with a time needs an
        offset, so a naive value serialised unchanged would be invalid.
        """
        resource = as_dict(observation_from_metric(metric("glucose", 85.0, "mg/dL")))
        assert resource["effectiveDateTime"].endswith("Z") or "+" in resource[
            "effectiveDateTime"
        ]

    def test_an_aware_timestamp_survives_as_the_same_instant(self):
        when = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
        resource = as_dict(
            observation_from_metric(metric("glucose", 85.0, "mg/dL", when=when))
        )
        assert resource["effectiveDateTime"].startswith("2026-03-04T05:06:07")

    def test_both_identifiers_are_carried(self):
        row = metric("glucose", 85.0, "mg/dL")
        resource = as_dict(observation_from_metric(row))
        values = {i["system"]: i["value"] for i in resource["identifier"]}
        assert values["urn:careai:health-metric"] == str(row.id)
        assert values["urn:careai:report"] == str(row.report_id)

    def test_an_unmapped_metric_is_not_exported(self):
        assert observation_from_metric(metric("cholesterol", 220.0, "mg/dL")) is None

    def test_a_metric_with_no_value_is_not_exported(self):
        """
        A resource with neither a value nor a dataAbsentReason violates
        FHIR's obs-6, so there is nothing worth emitting.
        """
        assert observation_from_metric(metric("glucose", None, "mg/dL")) is None
        assert observation_from_metric(metric("glucose", "abc", "mg/dL")) is None

    def test_a_conflicting_unit_exports_the_number_without_a_code(self):
        resource = as_dict(observation_from_metric(metric("glucose", 7.2, "mmol/L")))
        quantity = resource["valueQuantity"]
        assert quantity["value"] == 7.2
        assert quantity["unit"] == "mmol/L"
        assert "code" not in quantity and "system" not in quantity

    def test_a_conflicting_unit_carries_no_range_or_interpretation(self):
        """
        Both compare the value against a scale, so attaching either under a
        unit we could not confirm would invite an invalid comparison.
        """
        resource = as_dict(observation_from_metric(metric("glucose", 7.2, "mmol/L")))
        assert "referenceRange" not in resource
        assert "interpretation" not in resource

    def test_an_open_ended_range_omits_the_infinite_bound(self):
        """
        Creatinine's normal range is bounded, but the table uses inf
        elsewhere; an infinite bound must never reach the output, because
        FHIR has no way to express it as a number.
        """
        for name in LOINC_MAP:
            resource = as_dict(observation_from_metric(metric(name, 1.0, None)))
            for entry in resource.get("referenceRange", []):
                for bound in ("low", "high"):
                    if bound in entry:
                        assert entry[bound]["value"] not in (
                            float("inf"),
                            float("-inf"),
                        )

    def test_every_mapped_metric_exports_and_passes(self):
        rows = [metric(name, 1.0, None) for name in LOINC_MAP]
        report = validate_bundle(json.loads(bundle_from_metrics(rows).model_dump_json()))
        assert report["resources"] == len(LOINC_MAP)
        assert report["problems"] == {}


class TestBundle:
    def test_bundle_is_a_searchset_whose_total_matches_its_entries(self):
        rows = [metric("glucose", 85.0, "mg/dL"), metric("creatinine", 1.1, "mg/dL")]
        bundle = json.loads(bundle_from_metrics(rows).model_dump_json())
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "searchset"
        assert bundle["total"] == 2 == len(bundle["entry"])

    def test_unexportable_metrics_are_dropped_not_counted(self):
        rows = [
            metric("glucose", 85.0, "mg/dL"),
            metric("cholesterol", 220.0, "mg/dL"),
            metric("glucose", None, "mg/dL"),
        ]
        bundle = json.loads(bundle_from_metrics(rows).model_dump_json())
        assert bundle["total"] == 1

    def test_an_empty_export_is_a_valid_empty_bundle(self):
        bundle = json.loads(bundle_from_metrics([]).model_dump_json())
        assert bundle["total"] == 0
        report = validate_bundle(bundle)
        assert report["bundle_level_problems"] == []
        assert report["pass_rate"] is None  # no resources, so no rate to report


# ----------------------------------------------------- the validator's teeth


class TestValidatorCatchesFaults:
    """
    One injected fault per test, in a resource the exporter really built.

    If any of these passes, the pass rate reported elsewhere is measuring
    nothing.
    """

    def test_the_unbroken_resource_passes(self):
        assert validate_observation(valid_resource()) == []

    def test_a_status_outside_the_value_set(self):
        """
        fhir.resources accepts this without complaint, which is the whole
        reason this validator exists.
        """
        resource = valid_resource()
        resource["status"] = "bogus-status"
        assert any("value set" in p for p in validate_observation(resource))

    def test_a_missing_status(self):
        resource = valid_resource()
        del resource["status"]
        assert any("status" in p for p in validate_observation(resource))

    def test_a_loinc_code_with_a_bad_check_digit(self):
        resource = valid_resource()
        resource["code"]["coding"][0]["code"] = "2345-8"  # 7 is the right digit
        assert any("check digit" in p for p in validate_observation(resource))

    def test_a_transposed_loinc_code(self):
        resource = valid_resource()
        resource["code"]["coding"][0]["code"] = "2354-7"
        assert any("check digit" in p for p in validate_observation(resource))

    def test_a_code_from_the_wrong_system(self):
        resource = valid_resource()
        resource["code"]["coding"][0]["system"] = "http://snomed.info/sct"
        assert any("loinc.org" in p for p in validate_observation(resource))

    def test_a_coding_with_no_display_name(self):
        resource = valid_resource()
        del resource["code"]["coding"][0]["display"]
        assert any("display" in p for p in validate_observation(resource))

    def test_mmhg_written_as_the_display_string_in_the_code_field(self):
        """The exact mistake the terminology table is split up to prevent."""
        resource = as_dict(
            observation_from_metric(metric("blood_pressure_systolic", 118.0, "mmHg"))
        )
        assert validate_observation(resource) == []
        resource["valueQuantity"]["code"] = "mmHg"
        assert any("UCUM" in p for p in validate_observation(resource))

    def test_a_ucum_system_that_is_not_ucum(self):
        resource = valid_resource()
        resource["valueQuantity"]["system"] = "http://example.org/units"
        assert any("not UCUM" in p for p in validate_observation(resource))

    def test_a_quantity_with_a_code_but_no_readable_unit(self):
        resource = valid_resource()
        del resource["valueQuantity"]["unit"]
        assert any("human-readable" in p for p in validate_observation(resource))

    def test_obs_6_a_value_alongside_a_data_absent_reason(self):
        resource = valid_resource()
        resource["dataAbsentReason"] = {"text": "unknown"}
        assert any("obs-6" in p for p in validate_observation(resource))

    def test_neither_a_value_nor_a_reason(self):
        resource = valid_resource()
        del resource["valueQuantity"]
        assert any(
            "neither a value" in p for p in validate_observation(resource)
        )

    def test_two_values_at_once(self):
        resource = valid_resource()
        resource["valueString"] = "high"
        assert any("more than one value" in p for p in validate_observation(resource))

    def test_a_missing_subject(self):
        resource = valid_resource()
        del resource["subject"]
        assert any("subject" in p for p in validate_observation(resource))

    def test_a_subject_that_is_not_a_patient(self):
        resource = valid_resource()
        resource["subject"]["reference"] = "Device/thermometer-1"
        assert any("Patient" in p for p in validate_observation(resource))

    def test_a_datetime_with_no_offset(self):
        resource = valid_resource()
        resource["effectiveDateTime"] = "2026-03-04T05:06:07"
        assert any("timezone offset" in p for p in validate_observation(resource))

    def test_a_missing_date(self):
        resource = valid_resource()
        del resource["effectiveDateTime"]
        assert any("no date" in p for p in validate_observation(resource))

    def test_an_interpretation_code_outside_the_value_set(self):
        resource = valid_resource()
        resource["interpretation"][0]["coding"][0]["code"] = "VERY_HIGH"
        assert any("interpretation code" in p for p in validate_observation(resource))

    def test_an_interpretation_from_the_wrong_system(self):
        resource = valid_resource()
        resource["interpretation"][0]["coding"][0]["system"] = "http://example.org/i"
        assert any(
            "v3-ObservationInterpretation" in p for p in validate_observation(resource)
        )

    def test_a_reference_range_in_different_units_from_the_value(self):
        """
        A range the value cannot be compared against is worse than no range,
        because it invites exactly that comparison.
        """
        resource = valid_resource()
        resource["referenceRange"][0]["low"]["code"] = "mmol/L"
        assert any("referenceRange.low" in p for p in validate_observation(resource))

    def test_an_empty_reference_range_entry(self):
        resource = valid_resource()
        resource["referenceRange"] = [{}]
        assert any("empty" in p for p in validate_observation(resource))

    def test_a_laboratory_category_on_a_vital_sign(self):
        resource = valid_resource()
        resource["category"][0]["coding"][0]["code"] = "imaging"
        assert any("category code" in p for p in validate_observation(resource))

    def test_a_category_from_the_wrong_system(self):
        resource = valid_resource()
        resource["category"][0]["coding"][0]["system"] = "http://example.org/cat"
        assert any("observation-category" in p for p in validate_observation(resource))

    def test_a_missing_category(self):
        resource = valid_resource()
        del resource["category"]
        assert any("category is missing" in p for p in validate_observation(resource))

    def test_the_wrong_resource_type(self):
        resource = valid_resource()
        resource["resourceType"] = "Patient"
        assert any("resourceType" in p for p in validate_observation(resource))

    def test_every_fault_is_reported_not_just_the_first(self):
        resource = valid_resource()
        resource["status"] = "nope"
        del resource["effectiveDateTime"]
        resource["code"]["coding"][0]["code"] = "2345-8"
        assert len(validate_observation(resource)) >= 3


class TestValidatorCatchesBundleFaults:
    def test_a_total_that_disagrees_with_the_entry_count(self):
        bundle = json.loads(
            bundle_from_metrics([metric("glucose", 85.0, "mg/dL")]).model_dump_json()
        )
        bundle["total"] = 7
        assert any("total" in p for p in validate_bundle(bundle)["bundle_level_problems"])

    def test_the_wrong_bundle_type(self):
        bundle = json.loads(
            bundle_from_metrics([metric("glucose", 85.0, "mg/dL")]).model_dump_json()
        )
        bundle["type"] = "collection"
        assert any(
            "searchset" in p for p in validate_bundle(bundle)["bundle_level_problems"]
        )

    def test_a_broken_resource_is_counted_and_named(self):
        rows = [metric("glucose", 85.0, "mg/dL"), metric("creatinine", 1.1, "mg/dL")]
        bundle = json.loads(bundle_from_metrics(rows).model_dump_json())
        bundle["entry"][0]["resource"]["status"] = "bogus"
        report = validate_bundle(bundle)
        assert report["resources"] == 2
        assert report["failed"] == 1
        assert report["passed"] == 1
        assert report["pass_rate"] == 0.5
        assert bundle["entry"][0]["resource"]["id"] in report["problems"]


class TestCheckDigit:
    @pytest.mark.parametrize(
        "code", ["2345-7", "718-7", "2160-0", "8480-6", "8462-4", "85354-9"]
    )
    def test_real_loinc_codes_pass(self, code):
        assert loinc_check_digit_ok(code)

    @pytest.mark.parametrize(
        "code", ["2345-8", "2354-7", "718-8", "2160-1", "8480-7", "8642-4"]
    )
    def test_wrong_digits_and_transpositions_fail(self, code):
        assert not loinc_check_digit_ok(code)

    @pytest.mark.parametrize("code", ["", "abc", "2345", "2345-", "-7", "2345-77", None])
    def test_things_that_are_not_loinc_codes_fail(self, code):
        assert not loinc_check_digit_ok(code)


class TestStatusValueSet:
    def test_the_r4_status_value_set_is_complete(self):
        """
        Eight codes, from the R4 Observation status binding. A missing one
        would make this validator reject a resource that conforms.
        """
        assert OBSERVATION_STATUSES == {
            "registered",
            "preliminary",
            "final",
            "amended",
            "corrected",
            "cancelled",
            "entered-in-error",
            "unknown",
        }


# ------------------------------------------------------------- the endpoint


def db_returning(rows):
    """An async session mock whose `.scalars().all()` yields `rows`."""
    from unittest.mock import AsyncMock, MagicMock

    result = MagicMock()
    result.scalars.return_value.all.return_value = list(rows)
    session = AsyncMock()
    session.executed = []

    async def execute(statement, *args, **kwargs):
        session.executed.append(statement)
        return result

    session.execute = execute
    return session


class TestObservationEndpoint:
    @staticmethod
    def _wire(rows, user):
        from app.api.deps import get_current_user
        from app.db.session import get_db
        from app.main import app

        session = db_returning(rows)

        async def override_db():
            yield session

        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_current_user] = lambda: user
        return app, session

    async def test_returns_a_fhir_bundle_with_the_fhir_media_type(
        self, async_client, mock_user
    ):
        from app.main import app

        rows = [metric("glucose", 210.0, "mg/dL"), metric("creatinine", 1.1, "mg/dL")]
        self._wire(rows, mock_user)
        try:
            response = await async_client.get("/api/v1/fhir/Observation")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("application/fhir+json")
            body = response.json()
            assert body["resourceType"] == "Bundle"
            assert body["type"] == "searchset"
            assert body["total"] == 2
            # The choice-type field name has to survive the response layer.
            assert "valueQuantity" in body["entry"][0]["resource"]
        finally:
            app.dependency_overrides.clear()

    async def test_the_query_is_filtered_by_the_authenticated_user(
        self, async_client, mock_user
    ):
        """
        The ownership filter is the whole security story for this endpoint,
        so it is asserted against the statement actually handed to the
        session rather than inferred from the response.
        """
        from app.main import app

        _, session = self._wire([], mock_user)
        try:
            await async_client.get("/api/v1/fhir/Observation")
            compiled = session.executed[0].compile()
            assert mock_user.id in compiled.params.values()
        finally:
            app.dependency_overrides.clear()

    async def test_there_is_no_patient_parameter_to_point_elsewhere(
        self, async_client, mock_user
    ):
        """
        FHIR search would normally take `?patient=`. This endpoint has none,
        and passing one must not widen what the caller sees.
        """
        from app.main import app

        _, session = self._wire([], mock_user)
        try:
            response = await async_client.get(
                f"/api/v1/fhir/Observation?patient=Patient/{uuid.uuid4()}"
            )
            assert response.status_code == 200
            compiled = session.executed[0].compile()
            assert mock_user.id in compiled.params.values()
        finally:
            app.dependency_overrides.clear()

    async def test_an_empty_history_is_an_empty_bundle_not_a_404(
        self, async_client, mock_user
    ):
        from app.main import app

        self._wire([], mock_user)
        try:
            response = await async_client.get("/api/v1/fhir/Observation")
            assert response.status_code == 200
            assert response.json()["total"] == 0
        finally:
            app.dependency_overrides.clear()

    async def test_filtering_by_a_bare_loinc_code(self, async_client, mock_user):
        from app.main import app

        _, session = self._wire([metric("glucose", 85.0, "mg/dL")], mock_user)
        try:
            response = await async_client.get("/api/v1/fhir/Observation?code=2345-7")
            assert response.status_code == 200
            assert response.json()["total"] == 1
        finally:
            app.dependency_overrides.clear()

    async def test_filtering_by_a_system_qualified_token(self, async_client, mock_user):
        """FHIR writes a token as `system|code`; both forms must work."""
        from app.main import app

        self._wire([metric("glucose", 85.0, "mg/dL")], mock_user)
        try:
            response = await async_client.get(
                "/api/v1/fhir/Observation?code=http://loinc.org|2345-7"
            )
            assert response.status_code == 200
        finally:
            app.dependency_overrides.clear()

    async def test_an_unmapped_code_is_rejected_and_says_what_is_covered(
        self, async_client, mock_user
    ):
        """
        Returning an empty bundle for a code we simply do not map would read
        as "this patient has no cholesterol results", which is a different
        and wrong claim.
        """
        from app.main import app

        self._wire([], mock_user)
        try:
            response = await async_client.get("/api/v1/fhir/Observation?code=2093-3")
            assert response.status_code == 400
            assert "2345-7" in response.json()["detail"]
        finally:
            app.dependency_overrides.clear()

    async def test_the_export_requires_authentication(self, async_client):
        from app.main import app

        app.dependency_overrides.clear()
        response = await async_client.get("/api/v1/fhir/Observation")
        assert response.status_code in (401, 403)

    async def test_the_validate_operation_reports_on_the_users_own_export(
        self, async_client, mock_user
    ):
        from app.main import app

        rows = [metric("glucose", 210.0, "mg/dL")]
        self._wire(rows, mock_user)
        try:
            response = await async_client.get("/api/v1/fhir/Observation/$validate")
            assert response.status_code == 200
            report = response.json()
            assert report["resources"] == 1
            assert report["pass_rate"] == 1.0
            # It must not pass itself off as the HL7 validator.
            assert "not the HL7 validator" in report["validator"]
        finally:
            app.dependency_overrides.clear()

    async def test_the_capability_statement_declares_r4_and_only_what_exists(
        self, async_client
    ):
        response = await async_client.get("/api/v1/fhir/metadata")
        assert response.status_code == 200
        statement = response.json()
        assert statement["resourceType"] == "CapabilityStatement"
        assert statement["fhirVersion"] == "4.0.1"
        resources = statement["rest"][0]["resource"]
        assert [r["type"] for r in resources] == ["Observation"]
        # Read-only: no write interaction may be advertised.
        codes = {i["code"] for r in resources for i in r["interaction"]}
        assert codes == {"search-type"}
