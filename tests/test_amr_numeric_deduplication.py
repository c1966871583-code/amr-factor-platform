"""P0-5A tests for the pure numeric factor-value deduplication engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.amr.evaluation_input_contract import (
    FactorRecord,
    FactorType,
    PriceVolumeBatch,
    ValueScope,
)
from backend.amr.numeric_deduplication import (
    NumericDedupContractError,
    NumericDedupOutcome,
    NumericDedupStatus,
    NumericDedupSubject,
    NumericDedupThresholds,
    run_value_check,
)


def _frame(
    transform=lambda value: value,
    *,
    dates: int = 4,
    codes: int = 20,
    date_start: str = "2024-01-02",
) -> pd.DataFrame:
    rows = []
    date_values = pd.date_range(date_start, periods=dates, freq="B")
    for date_index, date in enumerate(date_values):
        for code_index in range(codes):
            base = code_index - (codes - 1) / 2 + date_index * 0.01
            rows.append(
                {
                    "date": date.date().isoformat(),
                    "code": f"{code_index:06d}",
                    "factor_value": transform(base),
                }
            )
    return pd.DataFrame(rows)


def _subject(
    factor_id: str,
    factor_name: str,
    frame: pd.DataFrame,
    *,
    factor_version: str = "v1",
    dataset_id: str = "dataset-1",
    dataset_version: str | int = 1,
    frequency: str = "day",
    universe: str | None = "csi300",
    source: str = "unit-test",
) -> NumericDedupSubject:
    record = FactorRecord(
        factor_id=factor_id,
        factor_name=factor_name,
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        frequency=frequency,
        version=factor_version,
        source=source,
        universe=universe,
    )
    values = PriceVolumeBatch(
        factor_id=factor_id,
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        version=factor_version,
        source=source,
        frequency=frequency,
        universe=universe,
        _frame=frame,
    )
    return NumericDedupSubject(
        factor_record=record,
        factor_values=values,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
    )


class TestCorrelationDecision:
    def test_positive_spearman_high_similarity(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "alpha_b", _frame(lambda x: x * 3 + 7))

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.COMPLETED
        assert result.outcome is NumericDedupOutcome.HIGH_SIMILARITY
        assert result.has_duplicate is True
        assert result.top_correlation == pytest.approx(1.0)
        assert result.top_matches[0]["mean_correlation"] == pytest.approx(1.0)

    def test_negative_correlation_is_also_duplicate(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "alpha_inverse", _frame(lambda x: -x))

        result = run_value_check(candidate, [existing])

        assert result.has_duplicate is True
        assert result.top_correlation == pytest.approx(1.0)
        assert result.top_matches[0]["mean_correlation"] == pytest.approx(-1.0)

    def test_uncorrelated_factor_not_duplicate(self):
        candidate_frame = _frame(dates=8, codes=40)
        rng = np.random.default_rng(20260727)
        noise = candidate_frame[["date", "code"]].copy()
        noise["factor_value"] = rng.normal(size=len(noise))
        candidate = _subject("candidate", "alpha_a", candidate_frame)
        existing = _subject("noise", "alpha_noise", noise)

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.COMPLETED
        assert result.outcome is NumericDedupOutcome.NOT_DUPLICATE
        assert result.has_duplicate is False
        assert result.top_correlation < 0.7

    def test_pearson_method_is_supported(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "alpha_b", _frame(lambda x: 2 * x - 5))

        result = run_value_check(
            candidate,
            [existing],
            NumericDedupThresholds(method="pearson"),
        )

        assert result.method == "pearson"
        assert result.has_duplicate is True
        assert result.top_correlation == pytest.approx(1.0)

    def test_spearman_and_pearson_have_distinct_semantics(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        cubic = _subject("cubic", "alpha_cubic", _frame(lambda x: x**3))

        rank_result = run_value_check(
            candidate,
            [cubic],
            NumericDedupThresholds(method="spearman", threshold=0.99),
        )
        linear_result = run_value_check(
            candidate,
            [cubic],
            NumericDedupThresholds(method="pearson", threshold=0.99),
        )

        assert rank_result.has_duplicate is True
        assert linear_result.has_duplicate is False

    def test_threshold_is_inclusive(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "alpha_b", _frame())

        result = run_value_check(
            candidate,
            [existing],
            NumericDedupThresholds(threshold=1.0),
        )

        assert result.has_duplicate is True
        assert result.duplicate_count == 1


class TestAlignmentAndEvidence:
    def test_alignment_uses_date_and_code(self):
        candidate = _subject("candidate", "alpha_a", _frame(dates=2))
        reversed_codes = _frame(dates=2)
        reversed_codes["code"] = reversed_codes["code"].iloc[::-1].to_numpy()
        existing = _subject("existing", "alpha_b", reversed_codes)

        result = run_value_check(candidate, [existing])

        assert result.has_duplicate is True
        evidence = result.top_matches[0]["alignment_evidence"]
        assert evidence["key_matched_rows"] == 40
        assert evidence["candidate_key_coverage"] == pytest.approx(1.0)

    def test_no_overlapping_dates_is_not_run(self):
        candidate = _subject("candidate", "alpha_a", _frame(date_start="2024-01-02"))
        existing = _subject("existing", "alpha_b", _frame(date_start="2025-01-02"))

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert result.outcome is NumericDedupOutcome.NOT_RUN
        assert "NO_OVERLAPPING_KEYS" in result.issue_codes
        assert "NO_VALID_COMPARISONS" in result.issue_codes

    def test_missing_values_are_pairwise_dropped_and_reported(self):
        candidate_frame = _frame()
        existing_frame = _frame()
        existing_frame.loc[0, "factor_value"] = np.nan
        candidate = _subject("candidate", "alpha_a", candidate_frame)
        existing = _subject("existing", "alpha_b", existing_frame)

        result = run_value_check(candidate, [existing])

        assert result.has_duplicate is True
        assert "MISSING_VALUES_DROPPED" in result.issue_codes
        evidence = result.top_matches[0]["alignment_evidence"]
        assert evidence["valid_pair_rows"] == len(candidate_frame) - 1

    def test_small_daily_cross_section_is_not_run(self):
        candidate = _subject("candidate", "alpha_a", _frame(codes=9))
        existing = _subject("existing", "alpha_b", _frame(codes=9))

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "INSUFFICIENT_CROSS_SECTION" in result.issue_codes
        assert result.total_compared == 0

    def test_constant_candidate_is_not_run(self):
        candidate = _subject("candidate", "constant", _frame(lambda _: 1.0))
        existing = _subject("existing", "alpha_b", _frame())

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "CONSTANT_CANDIDATE_VALUES" in result.issue_codes

    def test_constant_existing_is_not_run(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "constant", _frame(lambda _: 1.0))

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "CONSTANT_EXISTING_VALUES" in result.issue_codes

    def test_min_dates_gate(self):
        candidate = _subject("candidate", "alpha_a", _frame(dates=2))
        existing = _subject("existing", "alpha_b", _frame(dates=2))

        result = run_value_check(
            candidate,
            [existing],
            NumericDedupThresholds(min_dates=3),
        )

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "INSUFFICIENT_DATES" in result.issue_codes

    def test_min_key_coverage_gate(self):
        candidate_frame = _frame(dates=4)
        existing_frame = candidate_frame[
            candidate_frame["date"].isin(candidate_frame["date"].unique()[:2])
        ].copy()
        candidate = _subject("candidate", "alpha_a", candidate_frame)
        existing = _subject("existing", "alpha_b", existing_frame)

        result = run_value_check(
            candidate,
            [existing],
            NumericDedupThresholds(min_key_coverage=0.8),
        )

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "LOW_KEY_COVERAGE" in result.issue_codes


class TestComparisonScope:
    def test_explicit_universe_mismatch_is_skipped(self):
        candidate = _subject("candidate", "alpha_a", _frame(), universe="csi300")
        existing = _subject("existing", "alpha_b", _frame(), universe="csi500")

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "UNIVERSE_MISMATCH" in result.issue_codes

    def test_frequency_mismatch_is_skipped(self):
        candidate = _subject("candidate", "alpha_a", _frame(), frequency="day")
        existing = _subject("existing", "alpha_b", _frame(), frequency="monthly")

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "FREQUENCY_MISMATCH" in result.issue_codes

    def test_frequency_aliases_are_compatible(self):
        candidate = _subject("candidate", "alpha_a", _frame(), frequency="day")
        existing = _subject("existing", "alpha_b", _frame(), frequency="daily")

        result = run_value_check(candidate, [existing])

        assert result.status is NumericDedupStatus.COMPLETED
        assert result.has_duplicate is True

    def test_self_comparison_is_skipped(self):
        candidate = _subject("same", "alpha_a", _frame())
        same = _subject("same", "alpha_a", _frame())

        result = run_value_check(candidate, [same])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert "SELF_COMPARISON_SKIPPED" in result.issue_codes

    def test_partial_when_one_of_multiple_candidates_is_incompatible(self):
        candidate = _subject("candidate", "alpha_a", _frame(), universe="csi300")
        good = _subject("good", "alpha_good", _frame(), universe="csi300")
        incompatible = _subject(
            "other", "alpha_other", _frame(), universe="csi500"
        )

        result = run_value_check(candidate, [incompatible, good])

        assert result.status is NumericDedupStatus.PARTIAL
        assert result.total_candidates == 2
        assert result.total_compared == 1
        assert result.has_duplicate is True

    def test_no_candidates_is_not_run(self):
        candidate = _subject("candidate", "alpha_a", _frame())

        result = run_value_check(candidate, [])

        assert result.status is NumericDedupStatus.NOT_RUN
        assert result.issue_codes == ["NO_COMPARISON_CANDIDATES"]


class TestOutputContract:
    def test_collaborator_field_names_and_amr_identity_are_preserved(self):
        candidate = _subject(
            "candidate",
            "alpha_a",
            _frame(),
            factor_version="v2",
            dataset_id="candidate-dataset",
            dataset_version=7,
        )
        existing = _subject(
            "existing",
            "alpha_b",
            _frame(),
            factor_version="v3",
            dataset_id="existing-dataset",
            dataset_version=8,
        )

        payload = run_value_check(candidate, [existing]).to_dict()

        collaborator_fields = {
            "candidate_name",
            "threshold",
            "method",
            "has_duplicate",
            "duplicate_count",
            "top_match",
            "top_correlation",
            "above_threshold",
            "top_matches",
            "total_compared",
        }
        assert collaborator_fields <= payload.keys()
        assert payload["candidate_factor_id"] == "candidate"
        assert payload["candidate_factor_version"] == "v2"
        assert payload["candidate_dataset_id"] == "candidate-dataset"
        match = payload["top_matches"][0]
        assert match["factor_id"] == "existing"
        assert match["factor_version"] == "v3"
        assert match["dataset_id"] == "existing-dataset"

    def test_horizon_is_not_part_of_numeric_dedup_contract(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "alpha_b", _frame())

        payload = run_value_check(candidate, [existing]).to_dict()

        assert "horizon" not in payload
        assert all("horizon" not in match for match in payload["top_matches"])

    def test_threshold_evidence_includes_collaborator_daily_minimum(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "alpha_b", _frame())

        payload = run_value_check(candidate, [existing]).to_dict()

        assert payload["method_version"] == "value_check_v1"
        assert payload["thresholds_used"]["threshold"] == 0.7
        assert payload["thresholds_used"]["min_cross_section_size"] == 10

    def test_top_k_and_order_are_deterministic(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        exact = _subject("b", "exact", _frame())
        inverse = _subject("a", "inverse", _frame(lambda x: -x))
        weaker = _subject("c", "weaker", _frame(lambda x: x + np.sin(x)))

        result = run_value_check(
            candidate,
            [weaker, exact, inverse],
            NumericDedupThresholds(top_k=2),
        )

        assert len(result.top_matches) == 2
        assert [match["factor_id"] for match in result.top_matches] == ["a", "b"]

    def test_input_frames_and_serialized_output_are_defensive_copies(self):
        candidate = _subject("candidate", "alpha_a", _frame())
        existing = _subject("existing", "alpha_b", _frame())
        candidate_before = candidate.factor_values.get_frame()
        existing_before = existing.factor_values.get_frame()

        result = run_value_check(candidate, [existing])
        payload = result.to_dict()
        payload["top_matches"][0]["factor_name"] = "mutated"

        pd.testing.assert_frame_equal(
            candidate.factor_values.get_frame(), candidate_before
        )
        pd.testing.assert_frame_equal(existing.factor_values.get_frame(), existing_before)
        assert result.top_matches[0]["factor_name"] == "alpha_b"


class TestContractValidation:
    def test_subject_requires_explicit_dataset_id(self):
        record = FactorRecord(
            factor_id="candidate",
            factor_name="alpha_a",
            factor_type=FactorType.PRICE_VOLUME,
            value_scope=ValueScope.SECURITY_LEVEL,
            frequency="day",
            version="v1",
            source="test",
        )
        values = PriceVolumeBatch(
            factor_id="candidate",
            factor_type=FactorType.PRICE_VOLUME,
            value_scope=ValueScope.SECURITY_LEVEL,
            version="v1",
            source="test",
            _frame=_frame(),
        )

        with pytest.raises(NumericDedupContractError) as exc:
            NumericDedupSubject(record, values, "", 1)

        assert exc.value.code == "MISSING_DATASET_ID"

    def test_subject_rejects_factor_version_mismatch(self):
        record = FactorRecord(
            factor_id="candidate",
            factor_name="alpha_a",
            factor_type=FactorType.PRICE_VOLUME,
            value_scope=ValueScope.SECURITY_LEVEL,
            frequency="day",
            version="v1",
            source="test",
        )
        values = PriceVolumeBatch(
            factor_id="candidate",
            factor_type=FactorType.PRICE_VOLUME,
            value_scope=ValueScope.SECURITY_LEVEL,
            version="v2",
            source="test",
            _frame=_frame(),
        )

        with pytest.raises(NumericDedupContractError) as exc:
            NumericDedupSubject(record, values, "dataset", 1)

        assert exc.value.code == "FACTOR_VERSION_MISMATCH"

    @pytest.mark.parametrize(
        ("kwargs", "code"),
        [
            ({"method": "cosine"}, "UNSUPPORTED_METHOD"),
            ({"threshold": 1.1}, "INVALID_THRESHOLD"),
            ({"top_k": 0}, "INVALID_TOP_K"),
            ({"min_dates": 0}, "INVALID_MIN_DATES"),
            ({"min_key_coverage": -0.1}, "INVALID_MIN_KEY_COVERAGE"),
        ],
    )
    def test_invalid_threshold_configuration(self, kwargs, code):
        with pytest.raises(NumericDedupContractError) as exc:
            NumericDedupThresholds(**kwargs)

        assert exc.value.code == code

    def test_numeric_strings_are_compared_numerically(self):
        candidate_frame = _frame()
        existing_frame = _frame()
        existing_frame["factor_value"] = existing_frame["factor_value"].astype(str)
        candidate = _subject("candidate", "alpha_a", candidate_frame)
        existing = _subject("existing", "alpha_b", existing_frame)

        result = run_value_check(candidate, [existing])

        assert result.has_duplicate is True
        assert result.top_correlation == pytest.approx(1.0)
