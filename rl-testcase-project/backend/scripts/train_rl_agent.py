"""Two-stage data-leakage-free RL training script (KURALLAR.md compliant).

Stage A (Reward Tuning): Strictly uses TestGenEvalLite ONLY.
Stage B (Main PPO Training): Strictly uses TestGenEval ONLY.
HumanEval and 67_Phython_Code_Small_DataSet are NEVER loaded or touched here.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from backend.infrastructure.datasets.factory import DatasetReaderFactory
from backend.infrastructure.rl.fast_worker import FastIsolatedWorker
from backend.infrastructure.rl.function_extractor import extract_functions_from_reader
from backend.infrastructure.rl.testgen_env import RewardConfig, TestGenEnv


MODELS_DIR = PROJECT_ROOT / "backend" / "models"
MODEL_PATH = MODELS_DIR / "ppo_testgen.zip"
REPORT_PATH = MODELS_DIR / "rl_training_report.json"


class EpisodeMetricsCallback(BaseCallback):
    """Logs real episode rewards and line coverage progression during PPO training."""

    def __init__(self, log_interval: int = 2000) -> None:
        super().__init__()
        self.log_interval = log_interval
        self.episode_rewards: list[float] = []
        self.episode_coverages: list[float] = []
        self.learning_curve: list[dict[str, float | int]] = []
        self._cur_reward = 0.0
        self._last_log_step = 0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])

        if len(rewards) > 0:
            self._cur_reward += float(rewards[0])
        if len(dones) > 0 and bool(dones[0]):
            self.episode_rewards.append(self._cur_reward)
            cov = float(infos[0].get("line_coverage", 0.0)) if infos else 0.0
            self.episode_coverages.append(cov)
            self._cur_reward = 0.0

        if self.num_timesteps - self._last_log_step >= self.log_interval and self.episode_rewards:
            self._last_log_step = self.num_timesteps
            recent_r = self.episode_rewards[-25:]
            recent_c = self.episode_coverages[-25:]
            entry = {
                "timesteps": int(self.num_timesteps),
                "episodes": len(self.episode_rewards),
                "mean_reward_last_25": round(float(np.mean(recent_r)), 4),
                "mean_line_coverage_last_25": round(float(np.mean(recent_c)), 2),
            }
            self.learning_curve.append(entry)
            print(
                f"  [PPO step={entry['timesteps']}] episodes={entry['episodes']} "
                f"mean_reward={entry['mean_reward_last_25']} "
                f"mean_cov={entry['mean_line_coverage_last_25']}%",
                flush=True,
            )
        return True


def evaluate_policy_on_env(model: PPO, env: TestGenEnv, episodes: int = 20) -> dict[str, float]:
    rewards: list[float] = []
    coverages: list[float] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=100 + ep)
        done = False
        ep_r = 0.0
        last_cov = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(int(action))
            ep_r += float(r)
            last_cov = float(info.get("line_coverage", last_cov))
            done = terminated or truncated
        rewards.append(ep_r)
        coverages.append(last_cov)
    return {
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_line_coverage": round(float(np.mean(coverages)), 2),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    factory = DatasetReaderFactory()
    worker = FastIsolatedWorker(timeout_seconds=0.5)

    try:
        # ------------------------------------------------------------------
        # STAGE A: Reward Tuning strictly on TestGenEvalLite
        # ------------------------------------------------------------------
        print("=== Stage A: Extracting standalone functions from TestGenEvalLite ===", flush=True)
        lite_reader = factory.get_reader("testgenevallite")
        lite_funcs = extract_functions_from_reader(
            lite_reader, split="test", max_records=160, max_functions=30, min_lines=4
        )
        print(f"Extracted {len(lite_funcs)} standalone functions from TestGenEvalLite.", flush=True)
        if not lite_funcs:
            raise RuntimeError("Failed to extract standalone functions from TestGenEvalLite.")

        lite_pairs = [(f.source_code, f.function_name) for f in lite_funcs]

        candidate_configs = [
            RewardConfig(
                name="coverage_heavy",
                line_weight=12.0,
                branch_weight=4.0,
                completion_bonus=3.0,
                repeat_penalty=0.2,
                error_penalty=0.5,
            ),
            RewardConfig(
                name="balanced_branch",
                line_weight=10.0,
                branch_weight=8.0,
                completion_bonus=4.0,
                repeat_penalty=0.3,
                error_penalty=0.6,
            ),
            RewardConfig(
                name="strict_efficiency",
                line_weight=8.0,
                branch_weight=6.0,
                completion_bonus=5.0,
                repeat_penalty=0.5,
                error_penalty=0.8,
            ),
        ]

        tuning_results: list[dict] = []
        best_config = candidate_configs[0]
        best_score = -1e9

        for cfg in candidate_configs:
            t0 = time.perf_counter()
            env_lite = TestGenEnv(
                functions=lite_pairs,
                max_steps=16,
                reward_config=cfg,
                worker=worker,
                seed=42,
            )
            model_lite = PPO(
                "MlpPolicy",
                env_lite,
                device="cpu",
                learning_rate=3e-4,
                n_steps=256,
                batch_size=64,
                n_epochs=5,
                gamma=0.95,
                verbose=0,
                seed=42,
            )
            model_lite.learn(total_timesteps=2048)
            eval_metrics = evaluate_policy_on_env(model_lite, env_lite, episodes=min(20, len(lite_pairs)))
            elapsed_s = round(time.perf_counter() - t0, 2)

            record = {
                "config": asdict(cfg),
                "tuning_timesteps": 2048,
                "eval_mean_line_coverage": eval_metrics["mean_line_coverage"],
                "eval_mean_reward": eval_metrics["mean_reward"],
                "duration_seconds": elapsed_s,
            }
            tuning_results.append(record)
            print(
                f"  [Tuning {cfg.name}] mean_cov={eval_metrics['mean_line_coverage']}% "
                f"mean_reward={eval_metrics['mean_reward']} ({elapsed_s}s)",
                flush=True,
            )
            if eval_metrics["mean_line_coverage"] > best_score:
                best_score = eval_metrics["mean_line_coverage"]
                best_config = cfg

        print(f"Selected best reward config from TestGenEvalLite: {best_config.name}", flush=True)

        # ------------------------------------------------------------------
        # STAGE B: Main PPO Training strictly on TestGenEval
        # ------------------------------------------------------------------
        print("\n=== Stage B: Extracting standalone functions from TestGenEval ===", flush=True)
        full_reader = factory.get_reader("testgeneval")
        train_funcs = extract_functions_from_reader(
            full_reader, split="test", max_records=300, max_functions=60, min_lines=4
        )
        print(f"Extracted {len(train_funcs)} standalone functions from TestGenEval.", flush=True)
        if not train_funcs:
            raise RuntimeError("Failed to extract standalone functions from TestGenEval.")

        train_pairs = [(f.source_code, f.function_name) for f in train_funcs]

        train_env = TestGenEnv(
            functions=train_pairs,
            max_steps=20,
            reward_config=best_config,
            worker=worker,
            seed=42,
        )

        total_timesteps = 16384
        callback = EpisodeMetricsCallback(log_interval=2048)

        print(
            f"Training PPO ('MlpPolicy', device='cpu') for {total_timesteps} timesteps on TestGenEval...",
            flush=True,
        )
        train_start = time.perf_counter()
        ppo_model = PPO(
            "MlpPolicy",
            train_env,
            device="cpu",
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            n_epochs=8,
            gamma=0.95,
            ent_coef=0.01,
            verbose=0,
            seed=42,
        )
        ppo_model.learn(total_timesteps=total_timesteps, callback=callback)
        train_duration = round(time.perf_counter() - train_start, 2)

        post_eval = evaluate_policy_on_env(ppo_model, train_env, episodes=min(30, len(train_pairs)))
        ppo_model.save(str(MODEL_PATH))

        report = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "algorithm": "PPO (MlpPolicy, Stable-Baselines3, CPU)",
            "data_leakage_policy": {
                "reward_tuning_dataset": "testgenevallite",
                "training_dataset": "testgeneval",
                "excluded_external_test_datasets": [
                    "humaneval",
                    "67_Phython_Code_Small_DataSet",
                ],
            },
            "stage_a_reward_tuning": {
                "dataset": "testgenevallite",
                "extracted_function_count": len(lite_funcs),
                "selected_config": asdict(best_config),
                "experiments": tuning_results,
            },
            "stage_b_main_training": {
                "dataset": "testgeneval",
                "extracted_function_count": len(train_funcs),
                "total_timesteps": total_timesteps,
                "episodes_completed": len(callback.episode_rewards),
                "training_duration_seconds": train_duration,
                "final_eval_mean_line_coverage": post_eval["mean_line_coverage"],
                "final_eval_mean_reward": post_eval["mean_reward"],
                "learning_curve": callback.learning_curve,
            },
            "model_path": str(MODEL_PATH),
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nSaved trained PPO model to: {MODEL_PATH}", flush=True)
        print(f"Saved training report to:   {REPORT_PATH}", flush=True)
        print(
            f"Final eval on TestGenEval: mean_cov={post_eval['mean_line_coverage']}%, "
            f"mean_reward={post_eval['mean_reward']}, duration={train_duration}s",
            flush=True,
        )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
