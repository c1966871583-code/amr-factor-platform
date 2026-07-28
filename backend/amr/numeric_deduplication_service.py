"""P0-5B service adapter for numeric factor-value deduplication.

The pure engine in :mod:`backend.amr.numeric_deduplication` deliberately has
no persistence or HTTP concerns.  This module validates the API payload,
resolves all authoritative factor metadata from the AMR stores, constructs
the immutable engine subjects, and creates persistence-safe execution
evidence.

Raw factor-value rows are transient.  They are never returned in execution
evidence and are never written to the AMR factor store.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import pandas as pd

from .constants import (
    ERROR_COMPARISON_SET_MISMATCH,
    ERROR_DATASET_NOT_FOUND,
    ERROR_DATASET_VERSION_MISMATCH,
    ERROR_FACTOR_NOT_FOUND,
    ERROR_FACTOR_NOT_PROCESSABLE,
    ERROR_INVALID_FIELD_TYPE,
    ERROR_PRECHECK_REQUIRED,
)
from .dataset_snapshot import get_dataset_snapshot
from .evaluation_input_contract import (
    EvaluationInputContractError,
    FactorRecord,
    FactorType,
    PriceVolumeBatch,
    ValueScope,
)
from .numeric_deduplication import (
    NumericDedupContractError,
    NumericDedupResult,
    NumericDedupSubject,
    NumericDedupThresholds,
    run_value_check,
)


INPUT_MODE = "inline_api"

_TOP_LEVEL_FIELDS = frozenset({"candidate", "comparisons", "thresholds"})
_CANDIDATE_FIELDS = frozenset(
    {"factor_version", "dataset_id", "dataset_version", "factor_values"}
)
_COMPARISON_FIELDS = frozenset(
    {
        "factor_id",
        "factor_version",
        "dataset_id",
        "dataset_version",
        "factor_values",
    }
)
_THRESHOLD_FIELDS = frozenset(
    {"threshold", "method", "top_k", "min_dates", "min_key_coverage"}
)
_VALUE_FIELDS = frozenset({"date", "code", "factor_value"})
_COMPARABLE_STATUSES = frozenset({"classified", "pending_review", "registered"})


class ValueCheckServiceError(ValueError):
    """Stable service error carrying its intended HTTP status."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = copy.deepcopy(details or {})


@dataclass(frozen=True)
class PreparedValueCheck:
    """Validated, store-resolved inputs ready for the pure P0-5A engine."""

    candidate: NumericDedupSubject
    comparisons: tuple[NumericDedupSubject, ...]
    thresholds: NumericDedupThresholds
    request_fingerprint: str
    execution_evidence: dict[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "execution_evidence", copy.deepcopy(self.execution_evidence)
        )


def prepare_value_check(
    factor_id: str,
    payload: Mapping[str, Any],
    factor_store: Mapping[str, Mapping[str, Any]],
    *,
    dataset_loader: Callable[[str], dict[str, Any] | None] = get_dataset_snapshot,
) -> PreparedValueCheck:
    """Validate an inline request and construct authoritative engine inputs."""

    if not isinstance(payload, Mapping):
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE, "请求体必须为 JSON 对象"
        )
    _reject_unknown_fields(payload, _TOP_LEVEL_FIELDS, "request")

    factor = factor_store.get(factor_id)
    if factor is None:
        raise ValueCheckServiceError(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            http_status=404,
        )
    _validate_candidate_preconditions(factor)

    candidate_payload = payload.get("candidate")
    comparisons_payload = payload.get("comparisons")
    thresholds_payload = payload.get("thresholds", {})
    if not isinstance(candidate_payload, Mapping):
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE, "candidate 必须为对象"
        )
    if not isinstance(comparisons_payload, list):
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE, "comparisons 必须为数组"
        )
    if not isinstance(thresholds_payload, Mapping):
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE, "thresholds 必须为对象"
        )

    _reject_unknown_fields(candidate_payload, _CANDIDATE_FIELDS, "candidate")
    _reject_unknown_fields(thresholds_payload, _THRESHOLD_FIELDS, "thresholds")
    thresholds = _build_thresholds(thresholds_payload)

    eligible = _eligible_comparison_records(factor_id, factor, factor_store)
    comparison_payload_by_id = _index_comparison_payloads(comparisons_payload)
    supplied_ids = set(comparison_payload_by_id)
    expected_ids = set(eligible)
    if supplied_ids != expected_ids:
        raise ValueCheckServiceError(
            ERROR_COMPARISON_SET_MISMATCH,
            "comparisons 必须与服务端计算的完整比较集合一致",
            http_status=409,
            details={
                "missing_factor_ids": sorted(expected_ids - supplied_ids),
                "unexpected_factor_ids": sorted(supplied_ids - expected_ids),
                "expected_factor_ids": sorted(expected_ids),
            },
        )

    candidate, candidate_ref = _build_subject(
        factor,
        candidate_payload,
        dataset_loader=dataset_loader,
        role="candidate",
    )

    comparison_subjects: list[NumericDedupSubject] = []
    dataset_references = [candidate_ref]
    for comparison_id in sorted(expected_ids):
        subject, dataset_ref = _build_subject(
            eligible[comparison_id],
            comparison_payload_by_id[comparison_id],
            dataset_loader=dataset_loader,
            role="comparison",
        )
        comparison_subjects.append(subject)
        dataset_references.append(dataset_ref)

    fingerprint = _request_fingerprint(
        candidate, comparison_subjects, thresholds
    )
    comparison_ids = [
        subject.factor_record.factor_id for subject in comparison_subjects
    ]
    evidence = {
        "input_mode": INPUT_MODE,
        "data_verified": False,
        "request_fingerprint": fingerprint,
        "comparison_factor_ids": comparison_ids,
        "dataset_references": dataset_references,
    }
    return PreparedValueCheck(
        candidate=candidate,
        comparisons=tuple(comparison_subjects),
        thresholds=thresholds,
        request_fingerprint=fingerprint,
        execution_evidence=evidence,
    )


def execute_prepared_value_check(
    prepared: PreparedValueCheck,
) -> dict[str, Any]:
    """Run P0-5A and enrich its stable result with non-row evidence."""

    result: NumericDedupResult = run_value_check(
        prepared.candidate,
        prepared.comparisons,
        prepared.thresholds,
    )
    payload = result.to_dict()
    payload["execution_evidence"] = copy.deepcopy(prepared.execution_evidence)
    return payload


def is_final_value_check(value_check_result: Any) -> bool:
    """Return whether a persisted result is immutable for idempotency."""

    if not isinstance(value_check_result, Mapping):
        return False
    return (
        value_check_result.get("status") == "completed"
        or value_check_result.get("outcome") == "high_similarity"
    )


def persisted_request_fingerprint(value_check_result: Any) -> str | None:
    """Read a prior fingerprint without trusting arbitrary nested values."""

    if not isinstance(value_check_result, Mapping):
        return None
    evidence = value_check_result.get("execution_evidence")
    if not isinstance(evidence, Mapping):
        return None
    fingerprint = evidence.get("request_fingerprint")
    return fingerprint if isinstance(fingerprint, str) and fingerprint else None


def _validate_candidate_preconditions(factor: Mapping[str, Any]) -> None:
    if factor.get("category") != FactorType.PRICE_VOLUME.value:
        raise ValueCheckServiceError(
            ERROR_FACTOR_NOT_PROCESSABLE,
            "数值去重当前仅支持 price_volume 因子",
            http_status=409,
        )

    precheck = factor.get("precheck_result")
    if not isinstance(precheck, Mapping):
        raise ValueCheckServiceError(
            ERROR_PRECHECK_REQUIRED,
            "执行数值去重前必须先完成定义级预检",
            http_status=409,
        )
    if precheck.get("outcome") != "not_duplicate":
        raise ValueCheckServiceError(
            ERROR_FACTOR_NOT_PROCESSABLE,
            "仅定义级预检为 not_duplicate 的因子可执行数值去重",
            http_status=409,
            details={"precheck_outcome": precheck.get("outcome")},
        )

    status = factor.get("status")
    retryable_failure = (
        status == "failed" and factor.get("failed_stage") == "value_deduplication"
    )
    prior_similarity_rejection = (
        status == "rejected"
        and factor.get("rejection_reason") == "high_similarity"
    )
    if (
        status not in _COMPARABLE_STATUSES
        and not retryable_failure
        and not prior_similarity_rejection
    ):
        raise ValueCheckServiceError(
            ERROR_FACTOR_NOT_PROCESSABLE,
            f"当前因子状态不可执行数值去重: {status}",
            http_status=409,
        )


def _eligible_comparison_records(
    factor_id: str,
    candidate: Mapping[str, Any],
    factor_store: Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    candidate_frequency = _normalize_frequency(candidate.get("frequency"))
    candidate_universe = _normalize_optional(candidate.get("universe"))

    for other_id, other in factor_store.items():
        if other_id == factor_id:
            continue
        if other.get("category") != FactorType.PRICE_VOLUME.value:
            continue
        if other.get("status") not in _COMPARABLE_STATUSES:
            continue
        precheck = other.get("precheck_result")
        if not isinstance(precheck, Mapping) or precheck.get("outcome") != "not_duplicate":
            continue
        if _normalize_frequency(other.get("frequency")) != candidate_frequency:
            continue
        other_universe = _normalize_optional(other.get("universe"))
        if (
            candidate_universe is not None
            and other_universe is not None
            and candidate_universe != other_universe
        ):
            continue
        result[other_id] = other
    return result


def _index_comparison_payloads(
    comparisons: list[Any],
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, item in enumerate(comparisons):
        if not isinstance(item, Mapping):
            raise ValueCheckServiceError(
                ERROR_INVALID_FIELD_TYPE,
                f"comparisons[{index}] 必须为对象",
            )
        _reject_unknown_fields(
            item, _COMPARISON_FIELDS, f"comparisons[{index}]"
        )
        factor_id = item.get("factor_id")
        if not isinstance(factor_id, str) or not factor_id.strip():
            raise ValueCheckServiceError(
                ERROR_INVALID_FIELD_TYPE,
                f"comparisons[{index}].factor_id 必须为非空字符串",
            )
        if factor_id in indexed:
            raise ValueCheckServiceError(
                ERROR_COMPARISON_SET_MISMATCH,
                f"比较因子重复: {factor_id}",
                http_status=409,
                details={"duplicate_factor_id": factor_id},
            )
        indexed[factor_id] = item
    return indexed


def _build_subject(
    factor: Mapping[str, Any],
    subject_payload: Mapping[str, Any],
    *,
    dataset_loader: Callable[[str], dict[str, Any] | None],
    role: str,
) -> tuple[NumericDedupSubject, dict[str, Any]]:
    factor_id = factor.get("factor_id")
    stored_factor_version = factor.get("version")
    supplied_factor_version = subject_payload.get("factor_version")
    if str(supplied_factor_version) != str(stored_factor_version):
        raise ValueCheckServiceError(
            "FACTOR_VERSION_MISMATCH",
            f"{role}.factor_version 与服务端版本不一致",
            http_status=409,
            details={
                "factor_id": factor_id,
                "expected": stored_factor_version,
                "received": supplied_factor_version,
            },
        )

    dataset_id = subject_payload.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE, f"{role}.dataset_id 必须为非空字符串"
        )
    dataset = dataset_loader(dataset_id)
    if dataset is None:
        raise ValueCheckServiceError(
            ERROR_DATASET_NOT_FOUND,
            f"数据集不存在: {dataset_id}",
            http_status=404,
        )

    dataset_version = subject_payload.get("dataset_version")
    stored_dataset_version = dataset.get("version")
    if str(dataset_version) != str(stored_dataset_version):
        raise ValueCheckServiceError(
            ERROR_DATASET_VERSION_MISMATCH,
            f"{role}.dataset_version 与数据集快照版本不一致",
            http_status=409,
            details={
                "dataset_id": dataset_id,
                "expected": stored_dataset_version,
                "received": dataset_version,
            },
        )

    rows = subject_payload.get("factor_values")
    frame = _factor_value_frame(rows, role)
    source_type = _normalize_optional(dataset.get("source_type")) or "dataset"
    source = f"{source_type}:{dataset_id}"
    version = str(stored_factor_version)
    universe = _normalize_optional(factor.get("universe"))

    try:
        record = FactorRecord(
            factor_id=str(factor_id),
            factor_name=str(factor.get("name") or factor_id),
            factor_type=FactorType.PRICE_VOLUME,
            value_scope=ValueScope.SECURITY_LEVEL,
            frequency=str(factor.get("frequency") or "day"),
            version=version,
            source=source,
            category=str(factor.get("category") or ""),
            definition=str(factor.get("formula") or ""),
            universe=universe,
            metadata={
                "source_reference": factor.get("source_reference"),
                "input_mode": INPUT_MODE,
            },
        )
        values = PriceVolumeBatch(
            factor_id=str(factor_id),
            factor_type=FactorType.PRICE_VOLUME,
            value_scope=ValueScope.SECURITY_LEVEL,
            version=version,
            source=source,
            _frame=frame,
            frequency=str(factor.get("frequency") or "day"),
            universe=universe,
            provenance={
                "input_mode": INPUT_MODE,
                "dataset_id": dataset_id,
                "dataset_version": stored_dataset_version,
            },
        )
        subject = NumericDedupSubject(
            factor_record=record,
            factor_values=values,
            dataset_id=dataset_id,
            dataset_version=stored_dataset_version,
        )
    except (EvaluationInputContractError, NumericDedupContractError) as exc:
        raise ValueCheckServiceError(
            exc.code,
            str(exc),
            details={"role": role, "factor_id": factor_id},
        ) from exc

    dataset_reference = {
        "role": role,
        "factor_id": str(factor_id),
        "factor_version": version,
        "dataset_id": dataset_id,
        "dataset_version": stored_dataset_version,
        "snapshot_validation_status": dataset.get("validation_status"),
        "snapshot_content_hash": dataset.get("content_hash"),
        "snapshot_data_verified": dataset.get("data_verified") is True,
    }
    return subject, dataset_reference


def _factor_value_frame(rows: Any, role: str) -> pd.DataFrame:
    if not isinstance(rows, list):
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE, f"{role}.factor_values 必须为数组"
        )
    normalized_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueCheckServiceError(
                ERROR_INVALID_FIELD_TYPE,
                f"{role}.factor_values[{index}] 必须为对象",
            )
        fields = set(row)
        if fields != _VALUE_FIELDS:
            raise ValueCheckServiceError(
                ERROR_INVALID_FIELD_TYPE,
                f"{role}.factor_values[{index}] 字段必须严格为 date、code、factor_value",
                details={
                    "missing_fields": sorted(_VALUE_FIELDS - fields),
                    "unexpected_fields": sorted(fields - _VALUE_FIELDS),
                },
            )
        normalized_rows.append(
            {
                "date": row["date"],
                "code": row["code"],
                "factor_value": row["factor_value"],
            }
        )
    return pd.DataFrame(
        normalized_rows, columns=["date", "code", "factor_value"]
    )


def _build_thresholds(
    payload: Mapping[str, Any],
) -> NumericDedupThresholds:
    try:
        return NumericDedupThresholds(**dict(payload))
    except NumericDedupContractError as exc:
        raise ValueCheckServiceError(exc.code, str(exc)) from exc
    except TypeError as exc:
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE, f"thresholds 参数非法: {exc}"
        ) from exc


def _reject_unknown_fields(
    payload: Mapping[str, Any], allowed: frozenset[str], label: str
) -> None:
    unexpected = sorted(set(payload) - allowed)
    if unexpected:
        raise ValueCheckServiceError(
            ERROR_INVALID_FIELD_TYPE,
            f"{label} 包含未支持字段",
            details={"unexpected_fields": unexpected},
        )


def _request_fingerprint(
    candidate: NumericDedupSubject,
    comparisons: list[NumericDedupSubject],
    thresholds: NumericDedupThresholds,
) -> str:
    canonical = {
        "candidate": _canonical_subject(candidate),
        "comparisons": [
            _canonical_subject(subject)
            for subject in sorted(
                comparisons,
                key=lambda item: (
                    item.factor_record.factor_id,
                    item.factor_record.version,
                    item.dataset_id,
                    str(item.dataset_version),
                ),
            )
        ],
        "thresholds": thresholds.to_dict(),
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonical_subject(subject: NumericDedupSubject) -> dict[str, Any]:
    frame = subject.factor_values.get_frame()[
        ["date", "code", "factor_value"]
    ].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    frame["code"] = frame["code"].astype(str)
    frame = frame.sort_values(["date", "code"], kind="mergesort")

    rows: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        value = None if pd.isna(row.factor_value) else float(row.factor_value)
        rows.append(
            {"date": row.date, "code": row.code, "factor_value": value}
        )
    return {
        "factor_id": subject.factor_record.factor_id,
        "factor_version": subject.factor_record.version,
        "dataset_id": subject.dataset_id,
        "dataset_version": subject.dataset_version,
        "factor_values": rows,
    }


def _normalize_optional(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalize_frequency(value: Any) -> str:
    normalized = (_normalize_optional(value) or "").lower()
    aliases = {
        "d": "day",
        "daily": "day",
        "1d": "day",
        "m": "month",
        "monthly": "month",
        "q": "quarter",
        "quarterly": "quarter",
    }
    return aliases.get(normalized, normalized)
