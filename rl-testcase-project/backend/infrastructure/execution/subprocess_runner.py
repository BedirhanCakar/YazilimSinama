from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_COVERAGE_RUNNER_SCRIPT = """import json
import sys
import time
from pathlib import Path

import coverage
import pytest


class _ResultCounter:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.errors = 0

    def pytest_runtest_logreport(self, report) -> None:
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1
        elif report.when in ("setup", "teardown") and report.failed:
            self.errors += 1

    def pytest_collectreport(self, report) -> None:
        if report.failed:
            self.errors += 1


def main() -> None:
    target_path = str(Path("target_module.py").resolve())
    cov = coverage.Coverage(branch=True, include=[target_path])
    counter = _ResultCounter()

    cov.start()
    start_t = time.perf_counter()
    exit_code = int(
        pytest.main(
            ["-q", "--no-header", "--tb=short", "test_target.py"],
            plugins=[counter],
        )
    )
    elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    cov.stop()
    cov.save()

    cov_error = None
    try:
        cov.json_report(outfile="cov.json", ignore_errors=True)
    except Exception as exc:
        cov_error = str(exc)

    total = counter.passed + counter.failed + counter.errors
    summary = {
        "exit_code": exit_code,
        "passed": counter.passed,
        "failed": counter.failed,
        "errors": counter.errors,
        "total": total,
        "execution_time_ms": round(elapsed_ms, 4),
        "cov_error": cov_error,
    }
    Path("_pytest_result.json").write_text(json.dumps(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class SubprocessCoverageRun:
    """Raw output from an isolated coverage.py + pytest subprocess run."""

    ok: bool
    timed_out: bool = False
    exit_code: int = -1
    passed: int = 0
    failed: int = 0
    errors: int = 0
    total: int = 0
    execution_time_ms: float = 0.0
    coverage_json: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


@dataclass(frozen=True)
class SubprocessTestRun:
    """Raw output from an isolated pytest-only subprocess run (used for mutants)."""

    exit_code: int
    timed_out: bool
    execution_time_ms: float
    stdout: str = ""
    stderr: str = ""


def _detect_entry_point(source_code: str) -> str | None:
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return None


def _has_pytest_test_func(test_code: str) -> bool:
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return "def test_" in test_code
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            return True
    return False


def _has_humaneval_check(test_code: str) -> bool:
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return "def check(" in test_code
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "check":
            return True
    return False


def build_isolated_test_file(
    source_code: str,
    test_code: str,
    entry_point: str | None = None,
) -> str:
    """Wrap user/dataset test code so it imports target_module and runs under pytest."""
    lines = ["from target_module import *", "", test_code, ""]
    if _has_humaneval_check(test_code) and not _has_pytest_test_func(test_code):
        target_fn = entry_point or _detect_entry_point(source_code)
        if target_fn:
            lines.extend(
                [
                    "",
                    "def test_humaneval_check():",
                    f"    check({target_fn})",
                    "",
                ]
            )
    return "\n".join(lines)


class SubprocessTestRunner:
    """Executes Python code & tests strictly in an isolated temp dir with timeout protection."""

    def __init__(self, timeout_seconds: float = 3.0) -> None:
        self.timeout_seconds = timeout_seconds

    def _build_env(self, temp_dir: Path) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(temp_dir)
        return env

    def run_with_coverage(
        self,
        source_code: str,
        test_code: str,
        entry_point: str | None = None,
    ) -> SubprocessCoverageRun:
        wrapped_test = build_isolated_test_file(source_code, test_code, entry_point)

        with tempfile.TemporaryDirectory(prefix="rl_cov_") as tmp:
            temp_dir = Path(tmp)
            (temp_dir / "target_module.py").write_text(source_code, encoding="utf-8")
            (temp_dir / "test_target.py").write_text(wrapped_test, encoding="utf-8")
            (temp_dir / "_cov_runner.py").write_text(_COVERAGE_RUNNER_SCRIPT, encoding="utf-8")

            wall_start = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, "_cov_runner.py"],
                    cwd=str(temp_dir),
                    env=self._build_env(temp_dir),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = round((time.perf_counter() - wall_start) * 1000.0, 4)
                return SubprocessCoverageRun(
                    ok=False,
                    timed_out=True,
                    execution_time_ms=elapsed_ms,
                    stdout=exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    stderr=exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                    error=f"Execution timed out after {self.timeout_seconds}s (possible infinite loop).",
                )

            wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 4)
            result_file = temp_dir / "_pytest_result.json"
            cov_file = temp_dir / "cov.json"

            if not result_file.exists():
                return SubprocessCoverageRun(
                    ok=False,
                    timed_out=False,
                    exit_code=proc.returncode,
                    execution_time_ms=wall_ms,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    error=proc.stderr.strip() or proc.stdout.strip() or "Isolated test runner failed.",
                )

            summary = json.loads(result_file.read_text(encoding="utf-8"))
            cov_data: dict[str, Any] = {}
            if cov_file.exists():
                cov_data = json.loads(cov_file.read_text(encoding="utf-8"))

            return SubprocessCoverageRun(
                ok=True,
                timed_out=False,
                exit_code=int(summary.get("exit_code", proc.returncode)),
                passed=int(summary.get("passed", 0)),
                failed=int(summary.get("failed", 0)),
                errors=int(summary.get("errors", 0)),
                total=int(summary.get("total", 0)),
                execution_time_ms=float(summary.get("execution_time_ms", wall_ms)),
                coverage_json=cov_data,
                stdout=proc.stdout,
                stderr=proc.stderr,
                error=summary.get("cov_error"),
            )

    def run_tests_only(
        self,
        source_code: str,
        test_code: str,
        entry_point: str | None = None,
    ) -> SubprocessTestRun:
        wrapped_test = build_isolated_test_file(source_code, test_code, entry_point)

        with tempfile.TemporaryDirectory(prefix="rl_mut_") as tmp:
            temp_dir = Path(tmp)
            (temp_dir / "target_module.py").write_text(source_code, encoding="utf-8")
            (temp_dir / "test_target.py").write_text(wrapped_test, encoding="utf-8")

            start_t = time.perf_counter()
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "-q",
                        "-x",
                        "--no-header",
                        "--tb=no",
                        "test_target.py",
                    ],
                    cwd=str(temp_dir),
                    env=self._build_env(temp_dir),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
                elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 4)
                return SubprocessTestRun(
                    exit_code=proc.returncode,
                    timed_out=False,
                    execution_time_ms=elapsed_ms,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 4)
                return SubprocessTestRun(
                    exit_code=-1,
                    timed_out=True,
                    execution_time_ms=elapsed_ms,
                    stdout=exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    stderr=exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                )
