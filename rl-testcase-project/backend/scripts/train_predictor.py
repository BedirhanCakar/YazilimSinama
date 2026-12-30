"""Train code-metrics-based Optimum Test Count & Defect Count predictor (no data leakage).

Strictly uses ONLY TestGenEvalLite and TestGenEval standalone functions + real Radon metrics
+ real PPO agent measurements. HumanEval and 67_Phython_Code_Small_DataSet are NEVER used.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.application.metrics_service import RadonMetricsService
from backend.application.rl_generation_service import RLModelLoader
from backend.infrastructure.datasets.factory import DatasetReaderFactory
from backend.infrastructure.rl.fast_worker import FastIsolatedWorker
from backend.infrastructure.rl.function_extractor import extract_functions_from_reader
from backend.infrastructure.rl.testgen_env import TestGenEnv


MODELS_DIR = PROJECT_ROOT / "backend" / "models"
PREDICTOR_PATH = MODELS_DIR / "test_predictor.joblib"

FEATURE_NAMES = [
    "loc",
    "lloc",
    "cyclomatic_complexity",
    "halstead_volume",
    "halstead_difficulty",
    "halstead_effort",
    "maintainability_index",
]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    factory = DatasetReaderFactory()
    metrics_service = RadonMetricsService()
    ppo_model = RLModelLoader().get_model()
    worker = FastIsolatedWorker(timeout_seconds=0.5)

    try:
        lite_funcs = extract_functions_from_reader(
            factory.get_reader("testgenevallite"),
            split="test",
            max_records=160,
            max_functions=25,
            min_lines=4,
        )
        full_funcs = extract_functions_from_reader(
            factory.get_reader("testgeneval"),
            split="test",
            max_records=250,
            max_functions=35,
            min_lines=4,
        )
        all_funcs = lite_funcs + full_funcs
        print(
            f"Collected {len(lite_funcs)} TestGenEvalLite + {len(full_funcs)} TestGenEval "
            f"= {len(all_funcs)} functions for predictor training.",
            flush=True,
        )

        X_rows: list[list[float]] = []
        y_tests: list[float] = []
        y_defects: list[float] = []

        for fn in all_funcs:
            m = metrics_service.analyze(fn.source_code)
            if not m.valid:
                continue

            # Measure real productive test count discovered by trained PPO agent
            try:
                env = TestGenEnv(
                    functions=[(fn.source_code, fn.function_name)],
                    max_steps=15,
                    worker=worker,
                    seed=42,
                )
                obs, _ = env.reset(seed=42, options={"profile_index": 0})
                done = False
                while not done:
                    action, _ = ppo_model.predict(obs, deterministic=False)
                    obs, _, terminated, truncated, _ = env.step(int(action))
                    done = terminated or truncated

                productive = [h for h in env.history if h.new_lines > 0 or h.new_arcs > 0]
                unique_productive = len({h.args_repr for h in productive})
            except Exception:
                continue

            # Combine real PPO productive test count with McCabe basis-path lower bound
            optimum_target = max(1.0, float(unique_productive), float(m.cyclomatic_complexity))

            # Halstead delivered bugs formula B = V / 3000 + complexity density signal
            halstead_b = m.halstead_volume / 3000.0
            cc_signal = max(0.0, (m.cyclomatic_complexity - 1.0) * 0.025)
            mi_penalty = max(0.0, (100.0 - m.maintainability_index) / 500.0)
            defect_target = halstead_b + cc_signal + mi_penalty

            X_rows.append(
                [
                    float(m.loc),
                    float(m.lloc),
                    float(m.cyclomatic_complexity),
                    float(m.halstead_volume),
                    float(m.halstead_difficulty),
                    float(m.halstead_effort),
                    float(m.maintainability_index),
                ]
            )
            y_tests.append(optimum_target)
            y_defects.append(defect_target)

        X = np.array(X_rows, dtype=np.float64)
        yt = np.array(y_tests, dtype=np.float64)
        yd = np.array(y_defects, dtype=np.float64)

        test_count_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=1.0)),
            ]
        )
        defect_count_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=1.0)),
            ]
        )

        test_count_model.fit(X, yt)
        defect_count_model.fit(X, yd)

        mae_tests = round(float(mean_absolute_error(yt, test_count_model.predict(X))), 4)
        mae_defects = round(float(mean_absolute_error(yd, defect_count_model.predict(X))), 4)

        bundle = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "model_name": "StandardScaler + Ridge Regression (scikit-learn)",
            "feature_names": FEATURE_NAMES,
            "training_datasets": ["testgenevallite", "testgeneval"],
            "excluded_datasets": ["humaneval", "67_Phython_Code_Small_DataSet"],
            "sample_count": int(len(X)),
            "train_mae_test_count": mae_tests,
            "train_mae_defect_count": mae_defects,
            "test_count_model": test_count_model,
            "defect_count_model": defect_count_model,
        }
        joblib.dump(bundle, PREDICTOR_PATH)
        print(
            f"Saved predictor to {PREDICTOR_PATH} "
            f"(samples={len(X)}, MAE_tests={mae_tests}, MAE_defects={mae_defects})",
            flush=True,
        )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
