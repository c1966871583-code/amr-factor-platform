"""PV-GAP-7: process-RSS peak measurement for the price-volume pipeline.

Each requested scale runs in a fresh child process.  The worker records
process resident memory after imports, after input construction, and after the
AMR evaluation.  Peak RSS comes from the operating system rather than from
``tracemalloc``, so native NumPy/Pandas allocations are included.

Examples
--------
Smoke probe used by the formal test suite::

    python tests/performance/amr_price_volume_memory.py --scales SMOKE

Explicit performance run::

    python tests/performance/amr_price_volume_memory.py --scales S,M,L
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

SCHEMA_VERSION = "1.0"
SEED = 20260728
DEFAULT_TIMEOUT_SECONDS = 600.0
SCALE_DEFINITIONS: dict[str, tuple[int, int]] = {
    "SMOKE": (20, 20),
    "S": (250, 300),
    "M": (750, 300),
    "L": (1_000, 500),
    "XL": (1_250, 800),
}


class MemoryMeasurementError(RuntimeError):
    """Raised when the operating system cannot provide process RSS data."""


def _windows_memory_sample() -> tuple[int, int, str]:
    from ctypes import wintypes

    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCountersEx),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    success = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not success:
        raise MemoryMeasurementError(
            f"GetProcessMemoryInfo failed with error {ctypes.get_last_error()}"
        )
    return (
        int(counters.WorkingSetSize),
        int(counters.PeakWorkingSetSize),
        "windows_get_process_memory_info",
    )


def _linux_memory_sample() -> tuple[int, int, str]:
    import resource

    try:
        statm_fields = Path("/proc/self/statm").read_text(
            encoding="ascii"
        ).split()
        resident_pages = int(statm_fields[1])
    except (OSError, IndexError, ValueError) as exc:
        raise MemoryMeasurementError(
            "unable to read current RSS from /proc/self/statm"
        ) from exc

    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    current_rss = resident_pages * page_size
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return current_rss, peak_rss, "linux_procfs_resource"


def _macos_memory_sample() -> tuple[int, int, str]:
    import resource

    try:
        completed = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        current_rss = int(completed.stdout.strip()) * 1024
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise MemoryMeasurementError(
            "unable to read current RSS from the macOS process interface"
        ) from exc

    # macOS reports ru_maxrss in bytes (Linux reports KiB).
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return current_rss, peak_rss, "macos_ps_resource"


def _process_memory_sample() -> tuple[int, int, str]:
    system = platform.system()
    if system == "Windows":
        return _windows_memory_sample()
    if system == "Linux":
        return _linux_memory_sample()
    if system == "Darwin":
        return _macos_memory_sample()
    raise MemoryMeasurementError(f"unsupported operating system: {system}")


def _make_aligned(n_days: int, n_codes: int):
    from backend.amr.evaluation_alignment import AlignedEvaluationData

    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2015-01-05", periods=n_days, freq="B")
    codes = np.asarray(
        [f"{index:06d}.XSHE" for index in range(n_codes)],
        dtype=object,
    )
    row_count = n_days * n_codes
    signal = np.tile(np.arange(n_codes, dtype=float), n_days)
    frame = pd.DataFrame(
        {
            "date": np.repeat(
                dates.strftime("%Y-%m-%d").to_numpy(dtype=object),
                n_codes,
            ),
            "code": np.tile(codes, n_days),
            "factor_value": signal,
            "forward_return": (
                signal * 0.05 + rng.normal(scale=0.02, size=row_count)
            ),
            "horizon": np.full(row_count, "1", dtype=object),
        }
    )
    return AlignedEvaluationData(
        factor_id="memory-probe",
        return_set_id="r1",
        horizon="1",
        _valid_frame=frame,
        _all_matched_frame=frame,
    )


def _run_worker(scale_name: str) -> dict[str, object]:
    from backend.amr.evaluation_alignment import (
        AlignmentReport,
        GateResult,
        GateStatus,
    )
    from backend.amr.evaluation_core import (
        evaluate_price_volume_security_level,
    )

    if scale_name not in SCALE_DEFINITIONS:
        raise ValueError(f"unknown scale: {scale_name}")
    n_days, n_codes = SCALE_DEFINITIONS[scale_name]
    row_count = n_days * n_codes

    total_started = time.perf_counter()
    baseline_rss, _, measurement_method = _process_memory_sample()
    aligned = _make_aligned(n_days, n_codes)
    alignment_report = AlignmentReport(
        factor_id="memory-probe",
        factor_type="price_volume",
        value_scope="security_level",
        return_set_id="r1",
        horizon="1",
    )
    gate_result = GateResult(
        factor_id="memory-probe",
        overall_status=GateStatus.READY,
    )
    input_ready_rss, _, _ = _process_memory_sample()

    evaluation_started = time.perf_counter()
    evaluation = evaluate_price_volume_security_level(
        aligned,
        alignment_report,
        gate_result,
        min_cross_section_size=3,
    )
    evaluation_seconds = time.perf_counter() - evaluation_started
    final_rss, peak_rss, final_method = _process_memory_sample()
    if final_method != measurement_method:
        raise MemoryMeasurementError("memory measurement backend changed")

    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETED",
        "scale_name": scale_name,
        "n_days": n_days,
        "n_codes": n_codes,
        "row_count": row_count,
        "baseline_rss_bytes": baseline_rss,
        "input_ready_rss_bytes": input_ready_rss,
        "final_rss_bytes": final_rss,
        "peak_rss_bytes": peak_rss,
        "incremental_peak_rss_bytes": max(peak_rss - baseline_rss, 0),
        "elapsed_seconds": time.perf_counter() - total_started,
        "evaluation_seconds": evaluation_seconds,
        "measurement_method": measurement_method,
        "peak_scope": "fresh_child_process_end_to_end",
        "pipeline_status": evaluation.overall_status.value,
        "child_pid": os.getpid(),
        "python_version": platform.python_version(),
        "platform": platform.system(),
    }
    # Fail in the worker if any value would produce non-standard JSON.
    json.dumps(report, allow_nan=False)
    return report


def _failed_measurement(
    scale_name: str,
    *,
    error_code: str,
    message: str,
    child_exit_code: int | None = None,
) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "FAILED",
        "scale_name": scale_name,
        "error_code": error_code,
        "error_message": message,
        "child_exit_code": child_exit_code,
    }


def _decode_worker_report(stdout: str) -> dict[str, object]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("worker produced no JSON output")
    decoded = json.loads(lines[-1])
    if not isinstance(decoded, dict):
        raise ValueError("worker JSON output must be an object")
    return decoded


def _run_scale_in_child(
    scale_name: str,
    *,
    timeout_seconds: float,
) -> dict[str, object]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--scale",
        scale_name,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return _failed_measurement(
            scale_name,
            error_code="CHILD_TIMEOUT",
            message=f"worker exceeded {timeout_seconds} seconds",
        )
    except OSError as exc:
        return _failed_measurement(
            scale_name,
            error_code="CHILD_START_FAILED",
            message=str(exc),
        )

    try:
        report = _decode_worker_report(completed.stdout)
    except (json.JSONDecodeError, ValueError) as exc:
        return _failed_measurement(
            scale_name,
            error_code="INVALID_CHILD_OUTPUT",
            message=str(exc),
            child_exit_code=completed.returncode,
        )
    report["child_exit_code"] = completed.returncode
    if completed.returncode != 0 and report.get("status") != "FAILED":
        return _failed_measurement(
            scale_name,
            error_code="CHILD_FAILED",
            message=completed.stderr.strip() or "worker exited unsuccessfully",
            child_exit_code=completed.returncode,
        )
    return report


def _parse_scales(value: str) -> list[str]:
    scales = [item.strip().upper() for item in value.split(",") if item.strip()]
    if not scales:
        raise ValueError("at least one scale is required")
    unknown = [item for item in scales if item not in SCALE_DEFINITIONS]
    if unknown:
        raise ValueError(f"unknown scales: {unknown}")
    return scales


def _run_parent(
    scales: list[str],
    *,
    timeout_seconds: float,
) -> dict[str, object]:
    measurements = [
        _run_scale_in_child(
            scale_name,
            timeout_seconds=timeout_seconds,
        )
        for scale_name in scales
    ]
    completed = all(
        item.get("status") == "COMPLETED"
        and item.get("child_exit_code") == 0
        for item in measurements
    )
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETED" if completed else "FAILED",
        "measurement_count": len(measurements),
        "measurements": measurements,
    }
    json.dumps(report, allow_nan=False)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure price-volume pipeline process peak RSS",
    )
    parser.add_argument(
        "--scales",
        default="S,M,L",
        help="comma-separated parent-mode scales",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="per-child timeout in seconds",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scale", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.worker:
        try:
            if args.scale is None:
                raise ValueError("--scale is required in worker mode")
            report = _run_worker(args.scale.upper())
        except Exception as exc:
            report = _failed_measurement(
                (args.scale or "UNKNOWN").upper(),
                error_code=type(exc).__name__,
                message=str(exc),
                child_exit_code=1,
            )
            print(json.dumps(report, allow_nan=False, sort_keys=True))
            return 1
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return 0

    try:
        scales = _parse_scales(args.scales)
        if not np.isfinite(args.timeout) or args.timeout <= 0.0:
            raise ValueError("--timeout must be a finite positive number")
        report = _run_parent(scales, timeout_seconds=float(args.timeout))
    except ValueError as exc:
        report = {
            "schema_version": SCHEMA_VERSION,
            "status": "FAILED",
            "error_code": "INVALID_ARGUMENT",
            "error_message": str(exc),
            "measurements": [],
        }
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return 2

    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0 if report["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
