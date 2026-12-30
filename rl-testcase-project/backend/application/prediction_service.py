from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.application.metrics_service import RadonMetricsService
from backend.domain.entities import CodePredictionResult


DEFAULT_PREDICTOR_PATH = Path(__file__).resolve().parents[1] / "models" / "test_predictor.joblib"


class PredictorModelLoader:
    """Thread-safe Singleton loading the trained scikit-learn code metrics predictor."""

    _instance: PredictorModelLoader | None = None
    _lock = threading.Lock()

    def __new__(cls, model_path: Path | str | None = None) -> PredictorModelLoader:
        with cls._lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._model_path = Path(model_path) if model_path else DEFAULT_PREDICTOR_PATH
                inst._bundle: dict[str, Any] | None = None
                cls._instance = inst
        return cls._instance

    def get_bundle(self) -> dict[str, Any]:
        with self._lock:
            if self._bundle is None:
                if not self._model_path.exists():
                    raise FileNotFoundError(
                        f"Trained predictor model not found at {self._model_path}. "
                        "Run backend/scripts/train_predictor.py first."
                    )
                self._bundle = joblib.load(self._model_path)
            return self._bundle


class CodePredictionService:
    """Predicts optimum test count and estimated defect count from real Radon metrics."""

    def __init__(
        self,
        metrics_service: RadonMetricsService | None = None,
        model_loader: PredictorModelLoader | None = None,
    ) -> None:
        self._metrics = metrics_service or RadonMetricsService(repository=None)
        self._loader = model_loader or PredictorModelLoader()

    def predict(self, source_code: str) -> CodePredictionResult:
        m = self._metrics.analyze(source_code)
        if not m.valid:
            return CodePredictionResult(
                valid=False,
                error=m.error or "Failed to compute code metrics.",
            )

        try:
            bundle = self._loader.get_bundle()
        except FileNotFoundError as exc:
            return CodePredictionResult(valid=False, error=str(exc))

        features = np.array(
            [
                [
                    float(m.loc),
                    float(m.lloc),
                    float(m.cyclomatic_complexity),
                    float(m.halstead_volume),
                    float(m.halstead_difficulty),
                    float(m.halstead_effort),
                    float(m.maintainability_index),
                ]
            ],
            dtype=np.float64,
        )

        raw_test_pred = float(bundle["test_count_model"].predict(features)[0])
        raw_defect_pred = float(bundle["defect_count_model"].predict(features)[0])

        est_tests = max(1, int(round(raw_test_pred)))
        halstead_b = round(m.halstead_volume / 3000.0, 4)
        est_defects = round(max(0.0, raw_defect_pred), 4)

        if m.cyclomatic_complexity >= 10 or m.maintainability_index < 50 or est_defects >= 0.5:
            risk = "High"
        elif m.cyclomatic_complexity >= 5 or m.maintainability_index < 70 or est_defects >= 0.15:
            risk = "Medium"
        else:
            risk = "Low"

        factors: dict[str, float | int | str] = {
            "loc": m.loc,
            "lloc": m.lloc,
            "cyclomatic_complexity": m.cyclomatic_complexity,
            "halstead_volume": m.halstead_volume,
            "halstead_difficulty": m.halstead_difficulty,
            "halstead_effort": m.halstead_effort,
            "maintainability_index": m.maintainability_index,
            "halstead_b_v_div_3000": halstead_b,
            "training_samples": int(bundle.get("sample_count", 0)),
        }

        return CodePredictionResult(
            valid=True,
            estimated_optimum_test_count=est_tests,
            estimated_defect_count=est_defects,
            halstead_defect_estimate=halstead_b,
            risk_level=risk,
            model_used=str(bundle.get("model_name", "Ridge Regression")),
            factors=factors,
            error=None,
        )
