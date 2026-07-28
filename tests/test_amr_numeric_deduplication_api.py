"""P0-5B tests for numeric-dedup persistence and API integration."""

from __future__ import annotations

import copy
import json
import shutil
import uuid
from pathlib import Path

import pytest


TEST_STORE_DIR = Path(__file__).resolve().parent / "_test_amr_numeric_dedup_api"


@pytest.fixture(autouse=True)
def isolated_store():
    from backend.amr.store import set_store_dir

    shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)
    TEST_STORE_DIR.mkdir(parents=True, exist_ok=True)
    set_store_dir(TEST_STORE_DIR)
    yield
    set_store_dir(None)  # type: ignore[arg-type]
    shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)


@pytest.fixture
def client(isolated_store):
    from backend.factor_lab_api import app

    app.config["TESTING"] = True
    return app.test_client()


def _factor_payload(
    name: str,
    formula: str,
    *,
    category: str = "price_volume",
    frequency: str = "day",
    universe: str = "csi300",
) -> dict:
    return {
        "name": name,
        "category": category,
        "formula": formula,
        "description": f"{name} test factor",
        "data_fields": ["close"],
        "source_reference": f"source:{name}",
        "frequency": frequency,
        "universe": universe,
    }


def _submit(client, name: str, formula: str, **kwargs) -> dict:
    response = client.post(
        "/api/factors",
        json=_factor_payload(name, formula, **kwargs),
    )
    assert response.status_code == 201
    return response.get_json()


def _precheck(client, factor_id: str) -> dict:
    response = client.post(f"/api/factors/{factor_id}/precheck")
    assert response.status_code == 200
    return response.get_json()


def _dataset(client, *, version: int = 1) -> dict:
    response = client.post(
        "/api/dataset-snapshots",
        json={
            "name": f"factor-values-v{version}",
            "version": version,
            "fields": [
                {
                    "name": "date",
                    "dtype": "datetime64",
                    "frequency": "daily",
                },
                {"name": "code", "dtype": "str", "frequency": "daily"},
                {
                    "name": "factor_value",
                    "dtype": "float64",
                    "frequency": "daily",
                },
            ],
            "source_type": "metadata_only",
            "data_classification": "synthetic_test_data",
            "data_verified": False,
            "supports_load": False,
        },
    )
    assert response.status_code == 201
    return response.get_json()


def _panel(values: list[float] | None = None, *, dates: int = 2) -> list[dict]:
    values = values or [float(index) for index in range(10)]
    rows: list[dict] = []
    for date_index in range(dates):
        date = f"2026-01-{date_index + 5:02d}"
        for code_index, value in enumerate(values):
            rows.append(
                {
                    "date": date,
                    "code": f"{code_index:06d}.XSHE",
                    "factor_value": float(value),
                }
            )
    return rows


def _subject_payload(
    factor: dict,
    dataset: dict,
    rows: list[dict],
) -> dict:
    return {
        "factor_id": factor["factor_id"],
        "factor_version": factor["version"],
        "dataset_id": dataset["dataset_id"],
        "dataset_version": dataset["version"],
        "factor_values": rows,
    }


def _request_payload(
    candidate: dict,
    dataset: dict,
    candidate_rows: list[dict],
    comparisons: list[tuple[dict, list[dict]]],
    *,
    thresholds: dict | None = None,
) -> dict:
    candidate_payload = _subject_payload(candidate, dataset, candidate_rows)
    candidate_payload.pop("factor_id")
    return {
        "candidate": candidate_payload,
        "comparisons": [
            _subject_payload(factor, dataset, rows)
            for factor, rows in comparisons
        ],
        "thresholds": thresholds or {},
    }


def _pair(client) -> tuple[dict, dict, dict]:
    existing = _precheck(client, _submit(client, "existing", "close + 1")["factor_id"])
    candidate = _precheck(client, _submit(client, "candidate", "close + 2")["factor_id"])
    dataset = _dataset(client)
    return existing, candidate, dataset


def _value_check(client, factor_id: str, payload: dict):
    return client.post(f"/api/factors/{factor_id}/value-check", json=payload)


class TestHappyPathAndPersistence:
    def test_positive_similarity_rejects_candidate(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        response = _value_check(client, candidate["factor_id"], payload)
        result = response.get_json()
        assert response.status_code == 200
        assert result["status"] == "rejected"
        assert result["rejection_reason"] == "high_similarity"
        assert result["value_check_result"]["status"] == "completed"
        assert result["value_check_result"]["outcome"] == "high_similarity"

    def test_negative_similarity_is_also_rejected(self, client):
        existing, candidate, dataset = _pair(client)
        negative = [-float(index) for index in range(10)]
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel(negative))]
        )
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()
        assert result["rejection_reason"] == "high_similarity"
        assert result["value_check_result"]["top_correlation"] == 1.0

    def test_low_similarity_restores_classified(self, client):
        existing, candidate, dataset = _pair(client)
        zigzag = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9]
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel(zigzag))]
        )
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()
        assert result["status"] == "classified"
        assert result["rejection_reason"] is None
        assert result["value_check_result"]["outcome"] == "not_duplicate"

    def test_no_existing_factors_persists_not_run(self, client):
        candidate = _precheck(
            client, _submit(client, "only", "close + 10")["factor_id"]
        )
        dataset = _dataset(client)
        payload = _request_payload(candidate, dataset, _panel(), [])
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()
        assert result["status"] == "classified"
        assert result["value_check_result"]["status"] == "not_run"
        assert result["value_check_result"]["outcome"] == "not_run"

    def test_result_is_visible_from_factor_detail(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        _value_check(client, candidate["factor_id"], payload)
        detail = client.get(
            f"/api/factors/{candidate['factor_id']}"
        ).get_json()
        assert detail["value_check_result"]["method_version"] == "value_check_v1"

    def test_execution_evidence_contains_no_raw_rows(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()["value_check_result"]
        evidence = result["execution_evidence"]
        assert evidence["input_mode"] == "inline_api"
        assert evidence["data_verified"] is False
        assert len(evidence["request_fingerprint"]) == 64
        assert "factor_values" not in json.dumps(result)

    def test_dataset_and_factor_versions_are_preserved(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()["value_check_result"]
        assert result["candidate_factor_version"] == "1"
        assert result["candidate_dataset_version"] == 1
        reference = result["execution_evidence"]["dataset_references"][0]
        assert reference["factor_version"] == "1"
        assert reference["dataset_version"] == 1

    def test_server_factor_name_is_authoritative(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()["value_check_result"]
        assert result["candidate_name"] == "candidate"

    def test_dashboard_counts_high_similarity_once(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        _value_check(client, candidate["factor_id"], payload)
        summary = client.get("/api/dashboard/summary").get_json()
        assert summary["duplicate_count"] == 1


class TestComparisonCompleteness:
    def test_missing_comparison_fails_closed(self, client):
        _, candidate, dataset = _pair(client)
        payload = _request_payload(candidate, dataset, _panel(), [])
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 409
        error = response.get_json()["error"]
        assert error["code"] == "COMPARISON_SET_MISMATCH"
        assert len(error["details"]["missing_factor_ids"]) == 1

    def test_unexpected_comparison_fails_closed(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        payload["comparisons"][0]["factor_id"] = str(uuid.uuid4())
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 409
        assert (
            response.get_json()["error"]["code"] == "COMPARISON_SET_MISMATCH"
        )

    def test_duplicate_comparison_id_fails_closed(self, client):
        existing, candidate, dataset = _pair(client)
        comparison = _subject_payload(existing, dataset, _panel())
        payload = _request_payload(candidate, dataset, _panel(), [])
        payload["comparisons"] = [comparison, copy.deepcopy(comparison)]
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 409
        assert (
            response.get_json()["error"]["code"] == "COMPARISON_SET_MISMATCH"
        )

    def test_other_frequency_is_not_required(self, client):
        monthly = _precheck(
            client,
            _submit(
                client,
                "monthly",
                "close + 20",
                frequency="monthly",
            )["factor_id"],
        )
        candidate = _precheck(
            client, _submit(client, "daily", "close + 21")["factor_id"]
        )
        dataset = _dataset(client)
        payload = _request_payload(candidate, dataset, _panel(), [])
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 200
        assert monthly["factor_id"] not in response.get_json()[
            "value_check_result"
        ]["execution_evidence"]["comparison_factor_ids"]

    def test_other_universe_is_not_required(self, client):
        _precheck(
            client,
            _submit(
                client,
                "other-universe",
                "close + 30",
                universe="csi500",
            )["factor_id"],
        )
        candidate = _precheck(
            client, _submit(client, "candidate", "close + 31")["factor_id"]
        )
        dataset = _dataset(client)
        payload = _request_payload(candidate, dataset, _panel(), [])
        assert _value_check(client, candidate["factor_id"], payload).status_code == 200


class TestInputAndPreconditionErrors:
    def test_invalid_factor_id_returns_400(self, client):
        response = _value_check(client, "not-a-uuid", {})
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == "INVALID_FIELD_TYPE"

    def test_missing_factor_returns_404(self, client):
        response = _value_check(client, str(uuid.uuid4()), {})
        assert response.status_code == 404
        assert response.get_json()["error"]["code"] == "FACTOR_NOT_FOUND"

    def test_invalid_json_returns_400(self, client):
        factor = _submit(client, "candidate", "close + 40")
        response = client.post(
            f"/api/factors/{factor['factor_id']}/value-check",
            data="{",
            content_type="application/json",
        )
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == "INVALID_JSON"

    def test_precheck_is_required(self, client):
        candidate = _submit(client, "candidate", "close + 41")
        response = _value_check(client, candidate["factor_id"], {})
        assert response.status_code == 409
        assert response.get_json()["error"]["code"] == "PRECHECK_REQUIRED"

    def test_exact_duplicate_is_not_processable(self, client):
        first = _precheck(
            client, _submit(client, "first", "same-formula")["factor_id"]
        )
        duplicate = _precheck(
            client, _submit(client, "duplicate", "same-formula")["factor_id"]
        )
        assert first["status"] == "classified"
        assert duplicate["status"] == "rejected"
        response = _value_check(client, duplicate["factor_id"], {})
        assert response.status_code == 409
        assert (
            response.get_json()["error"]["code"] == "FACTOR_NOT_PROCESSABLE"
        )

    def test_financial_factor_is_not_applicable(self, client):
        factor = _precheck(
            client,
            _submit(
                client,
                "financial",
                "net_income / assets",
                category="financial",
            )["factor_id"],
        )
        response = _value_check(client, factor["factor_id"], {})
        assert response.status_code == 409
        assert (
            response.get_json()["error"]["code"] == "FACTOR_NOT_PROCESSABLE"
        )

    @pytest.mark.parametrize(
        "location",
        ["root", "candidate", "row"],
    )
    def test_horizon_is_rejected_everywhere(self, client, location):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        if location == "root":
            payload["horizon"] = "1d"
        elif location == "candidate":
            payload["candidate"]["horizon"] = "1d"
        else:
            payload["candidate"]["factor_values"][0]["horizon"] = "1d"
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == "INVALID_FIELD_TYPE"

    def test_factor_version_mismatch_returns_409(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        payload["candidate"]["factor_version"] = 99
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 409
        assert response.get_json()["error"]["code"] == "FACTOR_VERSION_MISMATCH"

    def test_dataset_not_found_returns_404(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        payload["candidate"]["dataset_id"] = str(uuid.uuid4())
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 404
        assert response.get_json()["error"]["code"] == "DATASET_NOT_FOUND"

    def test_dataset_version_mismatch_returns_409(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        payload["candidate"]["dataset_version"] = 99
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 409
        assert (
            response.get_json()["error"]["code"] == "DATASET_VERSION_MISMATCH"
        )

    @pytest.mark.parametrize(
        ("mutator", "expected_code"),
        [
            (
                lambda payload: payload["candidate"].update(
                    {"factor_values": "not-a-list"}
                ),
                "INVALID_FIELD_TYPE",
            ),
            (
                lambda payload: payload["candidate"]["factor_values"][0].pop(
                    "code"
                ),
                "INVALID_FIELD_TYPE",
            ),
            (
                lambda payload: payload["candidate"]["factor_values"][0].update(
                    {"date": "not-a-date"}
                ),
                "INVALID_DATE",
            ),
            (
                lambda payload: payload["candidate"]["factor_values"][0].update(
                    {"factor_value": "abc"}
                ),
                "NON_NUMERIC_VALUE",
            ),
            (
                lambda payload: payload["candidate"]["factor_values"].append(
                    copy.deepcopy(payload["candidate"]["factor_values"][0])
                ),
                "DUPLICATE_KEY",
            ),
        ],
    )
    def test_invalid_factor_value_contract(
        self, client, mutator, expected_code
    ):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        mutator(payload)
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == expected_code

    def test_unsupported_threshold_method_returns_400(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate,
            dataset,
            _panel(),
            [(existing, _panel())],
            thresholds={"method": "cosine"},
        )
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == "UNSUPPORTED_METHOD"


class TestIdempotencyAndLifecycle:
    def test_same_request_returns_same_result_without_timestamp_change(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        first = _value_check(client, candidate["factor_id"], payload).get_json()
        second = _value_check(client, candidate["factor_id"], payload).get_json()
        assert second["updated_at"] == first["updated_at"]
        assert (
            second["value_check_result"]["completed_at"]
            == first["value_check_result"]["completed_at"]
        )

    def test_row_order_does_not_change_request_fingerprint(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        first = _value_check(client, candidate["factor_id"], payload).get_json()
        reordered = copy.deepcopy(payload)
        reordered["candidate"]["factor_values"].reverse()
        reordered["comparisons"][0]["factor_values"].reverse()
        second = _value_check(
            client, candidate["factor_id"], reordered
        ).get_json()
        first_hash = first["value_check_result"]["execution_evidence"][
            "request_fingerprint"
        ]
        second_hash = second["value_check_result"]["execution_evidence"][
            "request_fingerprint"
        ]
        assert first_hash == second_hash

    def test_different_request_cannot_overwrite_final_result(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        _value_check(client, candidate["factor_id"], payload)
        changed = copy.deepcopy(payload)
        changed["thresholds"] = {"threshold": 0.99}
        response = _value_check(client, candidate["factor_id"], changed)
        assert response.status_code == 409
        assert (
            response.get_json()["error"]["code"]
            == "VALUE_CHECK_ALREADY_FINALIZED"
        )

    def test_partial_not_duplicate_can_be_retried(self, client):
        first = _precheck(
            client, _submit(client, "first", "close + 50")["factor_id"]
        )
        second = _precheck(
            client, _submit(client, "second", "close + 51")["factor_id"]
        )
        candidate = _precheck(
            client, _submit(client, "candidate", "close + 52")["factor_id"]
        )
        dataset = _dataset(client)
        zigzag = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9]
        short_rows = _panel([0, 1, 2, 3, 4])
        initial = _request_payload(
            candidate,
            dataset,
            _panel(),
            [(first, _panel(zigzag)), (second, short_rows)],
        )
        first_result = _value_check(
            client, candidate["factor_id"], initial
        ).get_json()
        assert first_result["value_check_result"]["status"] == "partial"
        assert first_result["status"] == "classified"

        retry = _request_payload(
            candidate,
            dataset,
            _panel(),
            [(first, _panel(zigzag)), (second, _panel(zigzag))],
        )
        second_result = _value_check(
            client, candidate["factor_id"], retry
        ).get_json()
        assert second_result["value_check_result"]["status"] == "completed"
        assert second_result["value_check_result"]["outcome"] == "not_duplicate"

    def test_partial_high_similarity_is_rejected(self, client):
        first = _precheck(
            client, _submit(client, "first", "close + 60")["factor_id"]
        )
        second = _precheck(
            client, _submit(client, "second", "close + 61")["factor_id"]
        )
        candidate = _precheck(
            client, _submit(client, "candidate", "close + 62")["factor_id"]
        )
        dataset = _dataset(client)
        payload = _request_payload(
            candidate,
            dataset,
            _panel(),
            [(first, _panel()), (second, _panel([0, 1, 2, 3, 4]))],
        )
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()
        assert result["value_check_result"]["status"] == "partial"
        assert result["value_check_result"]["outcome"] == "high_similarity"
        assert result["status"] == "rejected"

    def test_precheck_cannot_overwrite_final_value_result(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )
        completed = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()["value_check_result"]
        response = client.post(
            f"/api/factors/{candidate['factor_id']}/precheck"
        )
        assert response.status_code == 409
        detail = client.get(
            f"/api/factors/{candidate['factor_id']}"
        ).get_json()
        assert detail["value_check_result"] == completed
        assert detail["status"] == "rejected"

    def test_internal_failure_clears_value_check_phase(self, client, monkeypatch):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate, dataset, _panel(), [(existing, _panel())]
        )

        def fail(_prepared):
            raise RuntimeError("forced failure")

        monkeypatch.setattr(
            "backend.amr.routes.execute_prepared_value_check", fail
        )
        response = _value_check(client, candidate["factor_id"], payload)
        assert response.status_code == 500
        detail = client.get(
            f"/api/factors/{candidate['factor_id']}"
        ).get_json()
        assert detail["status"] == "failed"
        assert detail["failed_stage"] == "value_deduplication"
        assert detail["deduplication_phase"] is None
        assert detail["value_check_result"]["outcome"] == "not_run"

    def test_thresholds_are_forwarded_to_engine(self, client):
        existing, candidate, dataset = _pair(client)
        payload = _request_payload(
            candidate,
            dataset,
            _panel(),
            [(existing, _panel())],
            thresholds={
                "threshold": 0.9,
                "method": "pearson",
                "top_k": 1,
                "min_dates": 2,
                "min_key_coverage": 0.5,
            },
        )
        result = _value_check(
            client, candidate["factor_id"], payload
        ).get_json()["value_check_result"]
        assert result["threshold"] == 0.9
        assert result["method"] == "pearson"
        assert result["thresholds_used"]["min_dates"] == 2
        assert result["thresholds_used"]["min_key_coverage"] == 0.5
