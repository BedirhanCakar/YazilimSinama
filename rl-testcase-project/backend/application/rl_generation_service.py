from __future__ import annotations

import ast
import json
import threading
import time
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from backend.application.coverage_service import CoverageEvaluationService
from backend.application.mutation_service import (
    MutationEvaluationService,
    compute_compilation_rate,
)
from backend.domain.entities import RLGenerationResult, RLStepHistoryItem
from backend.domain.interfaces import AnalysisRepositoryInterface
from backend.infrastructure.execution.subprocess_runner import SubprocessTestRunner
from backend.infrastructure.rl.fast_worker import FastIsolatedWorker
from backend.infrastructure.rl.testgen_env import TestGenEnv


DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "ppo_testgen.zip"
DEFAULT_REPORT_PATH = DEFAULT_MODELS_DIR / "rl_training_report.json"

ACTION_NAMES: dict[int, str] = {
    0: "ast_constant_boundary",
    1: "type_edge_value",
    2: "small_mutation",
    3: "large_mutation_or_flip",
    4: "crossover",
    5: "collection_mutation",
    6: "multi_param_boundary",
    7: "random_typed_input",
}


class RLModelLoader:
    """Thread-safe Singleton that loads and caches the trained PPO model (ppo_testgen.zip)."""

    _instance: RLModelLoader | None = None
    _lock = threading.Lock()

    def __new__(cls, model_path: Path | str | None = None) -> RLModelLoader:
        with cls._lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
                inst._report_path = DEFAULT_REPORT_PATH
                inst._model: PPO | None = None
                cls._instance = inst
        return cls._instance

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def report_path(self) -> Path:
        return self._report_path

    def get_model(self) -> PPO:
        with self._lock:
            if self._model is None:
                if not self._model_path.exists():
                    raise FileNotFoundError(
                        f"Trained PPO model not found at {self._model_path}. "
                        "Run backend/scripts/train_rl_agent.py first."
                    )
                self._model = PPO.load(str(self._model_path), device="cpu")
            return self._model

    def get_model_info(self) -> dict[str, Any]:
        exists = self._model_path.exists()
        size_kb = round(self._model_path.stat().st_size / 1024.0, 2) if exists else 0.0
        report: dict[str, Any] | None = None
        if self._report_path.exists():
            try:
                report = json.loads(self._report_path.read_text(encoding="utf-8"))
            except Exception:
                report = None
        return {
            "model_loaded": self._model is not None,
            "model_exists": exists,
            "model_path": str(self._model_path),
            "model_size_kb": size_kb,
            "algorithm": "PPO (MlpPolicy, Stable-Baselines3, CPU)",
            "training_report": report,
        }


class RLGenerationService:
    """Live RL (PPO) test case generator verified by real SubprocessTestRunner."""

    def __init__(
        self,
        model_loader: RLModelLoader | None = None,
        repository: AnalysisRepositoryInterface | None = None,
        subprocess_timeout: float = 3.0,
    ) -> None:
        self._loader = model_loader or RLModelLoader()
        self._repository = repository
        self._subprocess_timeout = subprocess_timeout

    def get_model_info(self) -> dict[str, Any]:
        return self._loader.get_model_info()

    def generate(
        self,
        source_code: str,
        existing_test_code: str | None = None,
        entry_point: str | None = None,
        max_steps: int = 20,
        include_mutation: bool = False,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> RLGenerationResult:
        start_t = time.perf_counter()

        if not isinstance(source_code, str) or not source_code.strip():
            result = RLGenerationResult(valid=False, error="Source code is empty.")
            self._persist(source_code or "", result, dataset_name, external_id)
            return result

        try:
            ast.parse(source_code)
        except SyntaxError as exc:
            result = RLGenerationResult(
                valid=False,
                error=f"Source code SyntaxError at line {exc.lineno}, offset {exc.offset}: {exc.msg}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        try:
            model = self._loader.get_model()
        except FileNotFoundError as exc:
            result = RLGenerationResult(valid=False, error=str(exc))
            self._persist(source_code, result, dataset_name, external_id)
            return result

        worker = FastIsolatedWorker(timeout_seconds=1.0)
        try:
            try:
                env = TestGenEnv(
                    functions=[(source_code, entry_point)],
                    max_steps=max_steps,
                    worker=worker,
                    seed=42,
                )
            except ValueError as exc:
                result = RLGenerationResult(valid=False, error=str(exc))
                self._persist(source_code, result, dataset_name, external_id)
                return result

            obs, _ = env.reset(seed=42, options={"profile_index": 0})
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=False)
                obs, _reward, terminated, truncated, _info = env.step(int(action))
                done = terminated or truncated

            fn_name = env.current_profile.function_name
            generated_code = env.build_pytest_code()
            step_history = [
                RLStepHistoryItem(
                    step=h.step,
                    action=h.action,
                    action_name=ACTION_NAMES.get(h.action, f"action_{h.action}"),
                    args_repr=h.args_repr,
                    new_lines=h.new_lines,
                    new_arcs=h.new_arcs,
                    cumulative_line_coverage=h.cumulative_line_coverage,
                    cumulative_branch_coverage=h.cumulative_branch_coverage,
                    reward=h.reward,
                )
                for h in env.history
            ]
        finally:
            worker.close()

        combined_tests = (
            f"{existing_test_code.rstrip()}\n\n{generated_code}"
            if existing_test_code and existing_test_code.strip()
            else generated_code
        )

        # Verify generated tests with Stage 2 real SubprocessTestRunner
        runner = SubprocessTestRunner(timeout_seconds=self._subprocess_timeout)
        cov_service = CoverageEvaluationService(runner=runner, repository=None)
        cov_res = cov_service.evaluate(
            source_code=source_code,
            test_code=combined_tests,
            entry_point=fn_name,
        )
        comp_res = compute_compilation_rate(combined_tests)

        mutation_score: float | None = None
        if include_mutation and cov_res.valid:
            mut_service = MutationEvaluationService(runner=runner, repository=None)
            mut_res = mut_service.evaluate(
                source_code=source_code,
                test_code=combined_tests,
                entry_point=fn_name,
                max_mutants=30,
            )
            if mut_res.valid:
                mutation_score = mut_res.mutation_score

        total_ms = round((time.perf_counter() - start_t) * 1000.0, 4)

        result = RLGenerationResult(
            valid=cov_res.valid,
            timed_out=cov_res.timed_out,
            function_name=fn_name,
            generated_test_code=generated_code,
            step_history=step_history,
            line_coverage=cov_res.line_coverage,
            branch_coverage=cov_res.branch_coverage,
            total_lines=cov_res.total_lines,
            covered_lines=cov_res.covered_lines,
            missed_lines=cov_res.missed_lines,
            covered_line_numbers=cov_res.covered_line_numbers,
            missed_line_numbers=cov_res.missed_line_numbers,
            total_tests=cov_res.total_tests,
            passed_tests=cov_res.passed_tests,
            failed_tests=cov_res.failed_tests,
            compilation_rate=comp_res.compilation_rate,
            execution_time_ms=total_ms,
            mutation_score=mutation_score,
            error=cov_res.error,
        )
        self._persist(source_code, result, dataset_name, external_id)
        return result

    def _persist(
        self,
        source_code: str,
        result: RLGenerationResult,
        dataset_name: str | None,
        external_id: str | None,
    ) -> None:
        if self._repository is not None:
            self._repository.save_rl_generation(
                source_code=source_code,
                result=result,
                dataset_name=dataset_name,
                external_id=external_id,
            )
