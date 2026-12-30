from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_WORKER_SCRIPT = r'''import ast
import hashlib
import json
import sys
import time


_COMPILED_CACHE = {}


def _get_module_ns(source_code: str):
    key = hashlib.sha256(source_code.encode("utf-8", errors="replace")).hexdigest()
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    code_obj = compile(source_code, "<target>", "exec")
    ns = {}
    exec(code_obj, ns)
    _COMPILED_CACHE[key] = ns
    if len(_COMPILED_CACHE) > 64:
        _COMPILED_CACHE.pop(next(iter(_COMPILED_CACHE)))
    return ns


def _eval_once(req: dict) -> dict:
    source_code = req["source_code"]
    entry_point = req["entry_point"]
    args_repr = req["args_repr"]
    kwargs_repr = req.get("kwargs_repr", "{}")

    try:
        ns = _get_module_ns(source_code)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Module load error: {type(exc).__name__}: {exc}",
            "covered_lines": [],
            "covered_arcs": [],
            "execution_time_ms": 0.0,
        }

    fn = ns.get(entry_point)
    if not callable(fn):
        return {
            "ok": False,
            "error": f"Entry point '{entry_point}' is not callable.",
            "covered_lines": [],
            "covered_arcs": [],
            "execution_time_ms": 0.0,
        }

    try:
        args = ast.literal_eval(args_repr)
        kwargs = ast.literal_eval(kwargs_repr)
        if not isinstance(args, tuple):
            args = (args,)
        if not isinstance(kwargs, dict):
            kwargs = {}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Invalid argument literal: {exc}",
            "covered_lines": [],
            "covered_arcs": [],
            "execution_time_ms": 0.0,
        }

    covered_lines = set()
    covered_arcs = set()
    prev_line = [None]

    def _tracer(frame, event, arg):
        if frame.f_code.co_filename == "<target>":
            if event == "line":
                ln = frame.f_lineno
                covered_lines.add(ln)
                if prev_line[0] is not None:
                    covered_arcs.add((prev_line[0], ln))
                prev_line[0] = ln
            elif event == "return":
                prev_line[0] = None
        return _tracer

    ret_repr = None
    exc_type = None
    exc_msg = None
    raised = False

    start_t = time.perf_counter()
    sys.settrace(_tracer)
    try:
        ret = fn(*args, **kwargs)
        try:
            ret_repr = repr(ret)
            if len(ret_repr) > 500:
                ret_repr = None
        except Exception:
            ret_repr = None
    except Exception as exc:
        raised = True
        exc_type = type(exc).__name__
        exc_msg = str(exc)[:200]
    finally:
        sys.settrace(None)
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 4)

    return {
        "ok": True,
        "raised": raised,
        "exception_type": exc_type,
        "exception_msg": exc_msg,
        "return_repr": ret_repr,
        "covered_lines": sorted(covered_lines),
        "covered_arcs": [list(a) for a in sorted(covered_arcs)],
        "execution_time_ms": elapsed_ms,
    }


def main() -> None:
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
            if req.get("cmd") == "quit":
                break
            resp = _eval_once(req)
        except Exception as exc:
            resp = {
                "ok": False,
                "error": f"Worker error: {type(exc).__name__}: {exc}",
                "covered_lines": [],
                "covered_arcs": [],
                "execution_time_ms": 0.0,
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class FastEvalResult:
    """Result from one isolated fast-worker execution step."""

    ok: bool
    timed_out: bool = False
    raised: bool = False
    exception_type: str | None = None
    exception_msg: str | None = None
    return_repr: str | None = None
    covered_lines: set[int] = field(default_factory=set)
    covered_arcs: set[tuple[int, int]] = field(default_factory=set)
    execution_time_ms: float = 0.0
    error: str | None = None


class FastIsolatedWorker:
    """Timeout-protected persistent subprocess worker for fast RL step evaluation.

    All user/dataset Python code executes strictly inside this isolated child process.
    If any call hangs (infinite loop), the worker process is killed and restarted cleanly.
    """

    def __init__(self, timeout_seconds: float = 0.5) -> None:
        self.timeout_seconds = timeout_seconds
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="rl_fast_worker_")
        self._script_path = Path(self._tmp_dir.name) / "_rl_worker.py"
        self._script_path.write_text(_WORKER_SCRIPT, encoding="utf-8")
        self._proc: subprocess.Popen[str] | None = None
        self._out_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._start_worker()

    def _start_worker(self) -> None:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self._out_queue = queue.Queue()
        self._proc = subprocess.Popen(
            [sys.executable, "-u", str(self._script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=self._tmp_dir.name,
            env=env,
        )
        self._reader_thread = threading.Thread(
            target=self._read_stdout,
            args=(self._proc.stdout, self._out_queue),
            daemon=True,
        )
        self._reader_thread.start()

    @staticmethod
    def _read_stdout(stream: Any, out_q: queue.Queue[str | None]) -> None:
        try:
            for line in stream:
                out_q.put(line)
        except OSError as exc:
            logging.getLogger(__name__).debug("Worker stdout stream closed: %s", exc)
        finally:
            out_q.put(None)

    def _restart_worker(self) -> None:
        self._kill_worker()
        self._start_worker()

    def _kill_worker(self) -> None:
        if self._proc is not None:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                self._proc.kill()
                self._proc.wait(timeout=1.0)
            self._proc = None

    def evaluate(
        self,
        source_code: str,
        entry_point: str,
        args_repr: str,
        kwargs_repr: str = "{}",
    ) -> FastEvalResult:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start_worker()

            payload = json.dumps(
                {
                    "cmd": "eval",
                    "source_code": source_code,
                    "entry_point": entry_point,
                    "args_repr": args_repr,
                    "kwargs_repr": kwargs_repr,
                }
            )
            start_t = time.perf_counter()
            try:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
            except Exception:
                self._restart_worker()
                return FastEvalResult(
                    ok=False,
                    error="Worker pipe broken; restarted.",
                    execution_time_ms=round((time.perf_counter() - start_t) * 1000.0, 4),
                )

            try:
                line = self._out_queue.get(timeout=self.timeout_seconds)
            except queue.Empty:
                elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
                self._restart_worker()
                return FastEvalResult(
                    ok=False,
                    timed_out=True,
                    execution_time_ms=elapsed,
                    error=f"Step timed out after {self.timeout_seconds}s; worker restarted.",
                )

            if line is None:
                elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
                self._restart_worker()
                return FastEvalResult(
                    ok=False,
                    execution_time_ms=elapsed,
                    error="Worker terminated unexpectedly; restarted.",
                )

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                self._restart_worker()
                return FastEvalResult(
                    ok=False,
                    execution_time_ms=round((time.perf_counter() - start_t) * 1000.0, 4),
                    error="Invalid JSON response from worker; restarted.",
                )

            return FastEvalResult(
                ok=bool(data.get("ok", False)),
                timed_out=False,
                raised=bool(data.get("raised", False)),
                exception_type=data.get("exception_type"),
                exception_msg=data.get("exception_msg"),
                return_repr=data.get("return_repr"),
                covered_lines=set(int(x) for x in data.get("covered_lines", [])),
                covered_arcs={(int(a[0]), int(a[1])) for a in data.get("covered_arcs", [])},
                execution_time_ms=float(data.get("execution_time_ms", 0.0)),
                error=data.get("error"),
            )

    def close(self) -> None:
        with self._lock:
            self._kill_worker()
            with contextlib.suppress(OSError):
                self._tmp_dir.cleanup()
