"""Tests for PV-GAP-7 process-RSS peak measurement."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = (
    REPOSITORY_ROOT
    / "tests"
    / "performance"
    / "amr_price_volume_memory.py"
)


def _run_probe(
    scales: str,
    *,
    timeout: float = 120.0,
    process_timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(PROBE_PATH),
            "--scales",
            scales,
            "--timeout",
            str(timeout),
        ],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=process_timeout,
    )


def _report(completed: subprocess.CompletedProcess[str]) -> dict[str, object]:
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert lines, completed.stderr
    decoded = json.loads(lines[-1])
    assert isinstance(decoded, dict)
    return decoded


def test_smoke_measurement_reports_process_peak_rss():
    completed = _run_probe("SMOKE")
    report = _report(completed)

    assert completed.returncode == 0, completed.stderr
    assert report["status"] == "COMPLETED"
    assert report["measurement_count"] == 1
    measurement = report["measurements"][0]
    assert measurement["status"] == "COMPLETED"
    assert measurement["scale_name"] == "SMOKE"
    assert measurement["n_days"] == 20
    assert measurement["n_codes"] == 20
    assert measurement["row_count"] == 400
    assert measurement["baseline_rss_bytes"] > 0
    assert measurement["input_ready_rss_bytes"] > 0
    assert measurement["final_rss_bytes"] > 0
    assert measurement["peak_rss_bytes"] >= measurement["baseline_rss_bytes"]
    assert measurement["incremental_peak_rss_bytes"] == max(
        measurement["peak_rss_bytes"] - measurement["baseline_rss_bytes"],
        0,
    )
    assert measurement["elapsed_seconds"] >= measurement["evaluation_seconds"]
    assert measurement["measurement_method"]
    assert measurement["peak_scope"] == "fresh_child_process_end_to_end"
    assert measurement["pipeline_status"] == "completed"
    assert measurement["child_pid"] != os.getpid()
    assert measurement["child_exit_code"] == 0
    json.dumps(report, allow_nan=False)


def test_repeated_scales_use_distinct_fresh_child_processes():
    completed = _run_probe("SMOKE,SMOKE")
    report = _report(completed)

    assert completed.returncode == 0, completed.stderr
    measurements = report["measurements"]
    assert len(measurements) == 2
    assert measurements[0]["child_pid"] != measurements[1]["child_pid"]


def test_child_timeout_is_reported_and_not_disguised_as_success():
    completed = _run_probe(
        "SMOKE",
        timeout=0.001,
        process_timeout=30.0,
    )
    report = _report(completed)

    assert completed.returncode == 1
    assert report["status"] == "FAILED"
    assert report["measurements"][0]["status"] == "FAILED"
    assert report["measurements"][0]["error_code"] == "CHILD_TIMEOUT"


def test_invalid_scale_is_reported_without_starting_a_worker():
    completed = _run_probe("UNKNOWN")
    report = _report(completed)

    assert completed.returncode == 2
    assert report["status"] == "FAILED"
    assert report["error_code"] == "INVALID_ARGUMENT"
    assert report["measurements"] == []


def test_probe_has_no_optional_profiler_network_or_dynamic_execution_dependency():
    tree = ast.parse(PROBE_PATH.read_text(encoding="utf-8"))
    imported_modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_modules.update(
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    )
    forbidden_modules = (
        "psutil",
        "memory_profiler",
        "tracemalloc",
        "requests",
        "httpx",
        "urllib",
        "socket",
        "supabase",
    )
    assert not any(
        name == forbidden or name.startswith(f"{forbidden}.")
        for name in imported_modules
        for forbidden in forbidden_modules
    )

    forbidden_calls = {"eval", "exec", "compile"}
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert called_names.isdisjoint(forbidden_calls)
