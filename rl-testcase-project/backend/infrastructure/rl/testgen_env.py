from __future__ import annotations

import ast
import random
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from backend.application.metrics_service import RadonMetricsService
from backend.infrastructure.rl.fast_worker import FastEvalResult, FastIsolatedWorker


_STANDARD_EXCEPTIONS = frozenset(
    {
        "ValueError",
        "TypeError",
        "ZeroDivisionError",
        "IndexError",
        "KeyError",
        "AssertionError",
        "OverflowError",
        "AttributeError",
        "RuntimeError",
    }
)


@dataclass(frozen=True)
class RewardConfig:
    """Configurable reward weights tuned strictly on TestGenEvalLite."""

    name: str = "balanced"
    line_weight: float = 10.0
    branch_weight: float = 5.0
    completion_bonus: float = 3.0
    repeat_penalty: float = 0.25
    error_penalty: float = 0.6


@dataclass(frozen=True)
class ParamSpec:
    name: str
    inferred_type: str  # "int", "float", "str", "bool", "list_int", "list_float", "list_str", "dict", "any"


@dataclass(frozen=True)
class FunctionProfile:
    function_name: str
    source_code: str
    params: list[ParamSpec]
    int_constants: list[int]
    float_constants: list[float]
    str_constants: list[str]
    executable_lines: set[int]
    estimated_arcs: int
    loc: int
    cyclomatic_complexity: float
    halstead_volume: float


@dataclass(frozen=True)
class GeneratedTestCase:
    step: int
    action: int
    args_repr: str
    raised: bool
    exception_type: str | None
    return_repr: str | None
    new_lines: int
    new_arcs: int
    cumulative_line_coverage: float
    cumulative_branch_coverage: float
    reward: float


def _infer_type_from_annotation(ann: ast.AST | None) -> str | None:
    if ann is None:
        return None
    ann_str = ast.unparse(ann).lower()
    if "list" in ann_str or "sequence" in ann_str or "iterable" in ann_str:
        if "float" in ann_str:
            return "list_float"
        if "str" in ann_str:
            return "list_str"
        return "list_int"
    if "dict" in ann_str or "mapping" in ann_str:
        return "dict"
    if "bool" in ann_str:
        return "bool"
    if "float" in ann_str:
        return "float"
    if "int" in ann_str:
        return "int"
    if "str" in ann_str:
        return "str"
    return None


def _infer_type_from_name(param_name: str) -> str:
    low = param_name.lower()
    if any(k in low for k in ("nums", "numbers", "arr", "lst", "list", "seq", "items", "values")):
        return "list_int"
    if any(k in low for k in ("threshold", "weight", "height", "rate", "ratio", "score", "salary", "price", "eps")):
        return "float"
    if any(k in low for k in ("str", "text", "word", "name", "char", "msg", "path", "key", "prefix", "suffix", "s")):
        if low == "s" or len(low) > 2:
            return "str"
    if any(k in low for k in ("flag", "is_", "has_", "enable", "reverse")):
        return "bool"
    if any(k in low for k in ("dict", "map", "mapping", "cfg", "config")):
        return "dict"
    return "int"


def extract_function_profile(
    source_code: str,
    entry_point: str | None = None,
) -> FunctionProfile:
    """AST Seed Extractor + Radon static summary for a target Python function."""
    tree = ast.parse(source_code)
    target_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if entry_point is None or node.name == entry_point:
                target_fn = node
                break

    if target_fn is None:
        raise ValueError(f"No target function found (entry_point={entry_point!r}).")

    all_args = target_fn.args.posonlyargs + target_fn.args.args
    params: list[ParamSpec] = []
    for arg in all_args:
        if arg.arg in ("self", "cls"):
            continue
        inferred = _infer_type_from_annotation(arg.annotation) or _infer_type_from_name(arg.arg)
        params.append(ParamSpec(name=arg.arg, inferred_type=inferred))

    int_consts: set[int] = set()
    float_consts: set[float] = set()
    str_consts: set[str] = set()
    exec_lines: set[int] = set()
    branch_nodes = 0

    docstring_node = (
        target_fn.body[0]
        if target_fn.body
        and isinstance(target_fn.body[0], ast.Expr)
        and isinstance(target_fn.body[0].value, ast.Constant)
        and isinstance(target_fn.body[0].value.value, str)
        else None
    )

    for node in ast.walk(target_fn):
        if node is docstring_node:
            continue
        if isinstance(node, (ast.If, ast.For, ast.While, ast.IfExp, ast.Try)):
            branch_nodes += 1
        elif isinstance(node, ast.BoolOp):
            branch_nodes += max(1, len(node.values) - 1)
        if isinstance(node, ast.stmt) and hasattr(node, "lineno"):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            exec_lines.add(int(node.lineno))
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                continue
            if isinstance(v, int) and abs(v) <= 100_000:
                int_consts.add(v)
            elif isinstance(v, float) and abs(v) <= 100_000:
                float_consts.add(v)
            elif isinstance(v, str) and len(v) <= 40:
                if docstring_node is None or v != docstring_node.value.value:
                    str_consts.add(v)

    metrics = RadonMetricsService().analyze(source_code)
    loc = metrics.loc if metrics.valid else len(source_code.splitlines())
    cc = metrics.cyclomatic_complexity if metrics.valid else float(max(1, branch_nodes + 1))
    h_vol = metrics.halstead_volume if metrics.valid else 0.0

    return FunctionProfile(
        function_name=target_fn.name,
        source_code=source_code,
        params=params,
        int_constants=sorted(int_consts)[:30],
        float_constants=sorted(float_consts)[:30],
        str_constants=sorted(str_consts)[:20],
        executable_lines=exec_lines or {int(target_fn.lineno)},
        estimated_arcs=max(2, branch_nodes * 2 + 2),
        loc=loc,
        cyclomatic_complexity=cc,
        halstead_volume=h_vol,
    )


def _safe_literal(value: Any) -> Any:
    """Ensure generated Python values can round-trip cleanly via repr() and ast.literal_eval()."""
    if isinstance(value, (int, float, bool, str, type(None))):
        return value
    if isinstance(value, list):
        return [_safe_literal(v) for v in value[:12]]
    if isinstance(value, tuple):
        return tuple(_safe_literal(v) for v in value[:12])
    if isinstance(value, dict):
        return {str(k): _safe_literal(v) for k, v in list(value.items())[:8]}
    return str(value)


class TestGenEnv(gym.Env):
    """Real Gymnasium environment for RL-based Python unit test generation (no LLM)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        functions: list[tuple[str, str | None]],
        max_steps: int = 20,
        reward_config: RewardConfig | None = None,
        worker: FastIsolatedWorker | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not functions:
            raise ValueError("TestGenEnv requires at least one target function.")

        self._profiles: list[FunctionProfile] = []
        for src, ep in functions:
            try:
                self._profiles.append(extract_function_profile(src, entry_point=ep))
            except Exception:
                continue
        if not self._profiles:
            raise ValueError("No valid target functions could be parsed for TestGenEnv.")

        self.max_steps = max_steps
        self.reward_config = reward_config or RewardConfig()
        self._owns_worker = worker is None
        self._worker = worker or FastIsolatedWorker(timeout_seconds=0.5)
        self._rng = random.Random(seed)

        # 8 discrete input-generation / mutation strategies
        self.action_space = spaces.Discrete(8)
        # 10 normalized float32 observation features in [0, 1]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(10,),
            dtype=np.float32,
        )

        self._profile_idx = 0
        self._current_profile: FunctionProfile = self._profiles[0]
        self._step_count = 0
        self._covered_lines: set[int] = set()
        self._covered_arcs: set[tuple[int, int]] = set()
        self._seen_args: set[str] = set()
        self._productive_inputs: list[tuple[Any, ...]] = []
        self._history: list[GeneratedTestCase] = []
        self._last_valid = 1.0
        self._last_line_gain = 0.0
        self._last_branch_gain = 0.0
        self._completed_bonus_given = False

    @property
    def current_profile(self) -> FunctionProfile:
        return self._current_profile

    @property
    def history(self) -> list[GeneratedTestCase]:
        return list(self._history)

    def _get_obs(self) -> np.ndarray:
        p = self._current_profile
        total_l = max(1, len(p.executable_lines))
        line_cov = min(1.0, len(self._covered_lines) / total_l)
        branch_cov = min(1.0, len(self._covered_arcs) / max(1, p.estimated_arcs))
        norm_loc = min(1.0, p.loc / 100.0)
        norm_cc = min(1.0, p.cyclomatic_complexity / 25.0)
        norm_hvol = min(1.0, p.halstead_volume / 1000.0)
        test_ratio = min(1.0, len(self._productive_inputs) / max(1, self.max_steps))
        step_prog = min(1.0, self._step_count / max(1, self.max_steps))

        return np.array(
            [
                line_cov,
                branch_cov,
                norm_loc,
                norm_cc,
                norm_hvol,
                test_ratio,
                step_prog,
                self._last_valid,
                min(1.0, self._last_line_gain),
                min(1.0, self._last_branch_gain),
            ],
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)

        if options and "profile_index" in options:
            self._profile_idx = int(options["profile_index"]) % len(self._profiles)
        else:
            self._profile_idx = self._rng.randrange(len(self._profiles))

        self._current_profile = self._profiles[self._profile_idx]
        self._step_count = 0
        self._covered_lines = set()
        self._covered_arcs = set()
        self._seen_args = set()
        self._productive_inputs = []
        self._history = []
        self._last_valid = 1.0
        self._last_line_gain = 0.0
        self._last_branch_gain = 0.0
        self._completed_bonus_given = False

        return self._get_obs(), {"function_name": self._current_profile.function_name}

    def _gen_value_for_type(self, ptype: str, action: int) -> Any:
        p = self._current_profile
        rng = self._rng

        # Action 0: AST constants boundary values (c-1, c, c+1)
        if action == 0:
            if ptype == "int":
                seeds = p.int_constants or [0, 1, 5, 10]
                c = rng.choice(seeds)
                return c + rng.choice([-1, 0, 1])
            if ptype == "float":
                seeds = p.float_constants or [float(x) for x in p.int_constants] or [0.0, 0.5, 1.0]
                c = rng.choice(seeds)
                return round(c + rng.choice([-0.5, -0.1, 0.0, 0.1, 0.5]), 4)
            if ptype == "str":
                seeds = p.str_constants or ["a", "test", ""]
                s = rng.choice(seeds)
                return rng.choice([s, "", s + "a", s.upper()])
            if ptype == "bool":
                return rng.choice([True, False])
            if ptype == "list_float":
                seeds = p.float_constants or [float(x) for x in p.int_constants] or [0.0, 1.0, 2.0]
                base = rng.choice(seeds)
                return [round(base, 3), round(base + 0.1, 3), round(base + 1.0, 3)]
            if ptype == "list_int":
                seeds = p.int_constants or [0, 1, 2, 3]
                c = rng.choice(seeds)
                return [c - 1, c, c + 1]
            if ptype == "list_str":
                seeds = p.str_constants or ["a", "b"]
                return [rng.choice(seeds), "x"]
            if ptype == "dict":
                return {"a": 1, "b": 0}
            return rng.choice([0, 1, -1])

        # Action 1: Type-based edge values
        if action == 1:
            if ptype == "int":
                return rng.choice([0, -1, 1, -100, 100, 2])
            if ptype == "float":
                return rng.choice([0.0, -1.0, 1.0, 0.001, -0.001, 100.0])
            if ptype == "str":
                return rng.choice(["", " ", "a", "0", "abc", "AaBb"])
            if ptype == "bool":
                return rng.choice([False, True])
            if ptype in ("list_int", "list_float", "list_str"):
                return rng.choice([[], [0], [1], [1.0, 1.0]] if ptype != "list_str" else [[], [""], ["a"]])
            if ptype == "dict":
                return rng.choice([{}, {"k": 0}])
            return rng.choice([None, 0, "", []])

        # Action 5: Collection/list length & element mutation
        if action == 5:
            length = rng.choice([0, 1, 2, 3, 4, 5])
            if ptype == "list_float":
                vals = [round(rng.uniform(-5.0, 5.0), 2) for _ in range(length)]
                if length >= 2 and rng.random() < 0.5:
                    vals[1] = round(vals[0] + rng.choice([0.0, 0.05, 0.5]), 3)
                return vals
            if ptype == "list_int":
                vals = [rng.randint(-5, 10) for _ in range(length)]
                if rng.random() < 0.4:
                    vals.sort()
                return vals
            if ptype == "list_str":
                return [rng.choice(["", "a", "bb", "ccc", "123"]) for _ in range(length)]
            if ptype == "str":
                return "".join(rng.choice("abcXYZ01 ") for _ in range(length))
            if ptype == "dict":
                return {f"k{i}": i for i in range(length)}
            return rng.randint(-5, 10)

        # Action 6: Multi-parameter boundary combination
        if action == 6:
            if ptype == "list_float":
                return rng.choice(
                    [
                        [1.0, 1.05, 5.0],
                        [1.0, 2.0, 3.0],
                        [0.0, 0.0],
                        [-1.0, 1.0],
                        [1.0],
                        [],
                    ]
                )
            if ptype == "list_int":
                return rng.choice([[1, 2, 3], [1, 1], [3, 2, 1], [0], [-1, 0, 1], []])
            if ptype == "float":
                return rng.choice([0.0, 0.1, 0.5, 1.0, 2.0, -0.5])
            if ptype == "int":
                return rng.choice([-1, 0, 1, 2, 5, 10, 100])
            if ptype == "str":
                return rng.choice(["", "a", "ab", "aba", "hello"])
            if ptype == "bool":
                return rng.choice([True, False])
            return rng.choice([0, 1, -1])

        # Action 7 (default): Random typed input
        if ptype == "int":
            return rng.randint(-50, 150)
        if ptype == "float":
            return round(rng.uniform(-20.0, 120.0), 3)
        if ptype == "str":
            return "".join(rng.choice("abcdef0123 ") for _ in range(rng.randint(0, 8)))
        if ptype == "bool":
            return rng.choice([True, False])
        if ptype == "list_float":
            return [round(rng.uniform(-10.0, 10.0), 2) for _ in range(rng.randint(0, 5))]
        if ptype == "list_int":
            return [rng.randint(-10, 10) for _ in range(rng.randint(0, 5))]
        if ptype == "list_str":
            return [rng.choice(["a", "b", "c", ""]) for _ in range(rng.randint(0, 4))]
        if ptype == "dict":
            return {f"k{i}": rng.randint(0, 5) for i in range(rng.randint(0, 3))}
        return rng.choice([0, 1, -1, 0.5, "a", [1, 2]])

    def _mutate_value(self, val: Any, small: bool) -> Any:
        rng = self._rng
        if isinstance(val, bool):
            return not val
        if isinstance(val, int):
            if small:
                return val + rng.choice([-2, -1, 1, 2])
            return rng.choice([-val, val * 10, 0, -1, val + 50])
        if isinstance(val, float):
            if small:
                return round(val + rng.choice([-0.5, -0.1, 0.1, 0.5]), 4)
            return round(rng.choice([-val, val * 5.0, 0.0, -1.0]), 4)
        if isinstance(val, str):
            if small:
                return val + "a" if val else "a"
            return rng.choice(["", val[::-1], val.upper() + "123"])
        if isinstance(val, list):
            new_list = list(val)
            if not new_list:
                return [0]
            if small:
                idx = rng.randrange(len(new_list))
                new_list[idx] = self._mutate_value(new_list[idx], small=True)
                return new_list
            op = rng.choice(["pop", "dup", "reverse", "empty"])
            if op == "pop":
                return new_list[:-1]
            if op == "dup":
                return (new_list + [new_list[0]])[:8]
            if op == "reverse":
                return list(reversed(new_list))
            return []
        return val

    def _generate_args(self, action: int) -> tuple[Any, ...]:
        params = self._current_profile.params
        if not params:
            return ()

        # Action 2: Small mutation on productive input
        if action == 2 and self._productive_inputs:
            base = self._rng.choice(self._productive_inputs)
            mutated = list(base)
            idx = self._rng.randrange(len(mutated))
            mutated[idx] = self._mutate_value(mutated[idx], small=True)
            return tuple(_safe_literal(v) for v in mutated)

        # Action 3: Large mutation / sign or type flip
        if action == 3 and self._productive_inputs:
            base = self._rng.choice(self._productive_inputs)
            mutated = [self._mutate_value(v, small=False) for v in base]
            return tuple(_safe_literal(v) for v in mutated)

        # Action 4: Crossover between two productive inputs
        if action == 4 and len(self._productive_inputs) >= 2:
            p1, p2 = self._rng.sample(self._productive_inputs, 2)
            child = [
                p1[i] if self._rng.random() < 0.5 else p2[i]
                for i in range(len(params))
            ]
            return tuple(_safe_literal(v) for v in child)

        # Otherwise generate per-parameter values according to action
        effective_action = action if action in (0, 1, 5, 6, 7) else 0
        return tuple(
            _safe_literal(self._gen_value_for_type(param.inferred_type, effective_action))
            for param in params
        )

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        self._step_count += 1
        p = self._current_profile
        rc = self.reward_config

        args = self._generate_args(action_int)
        args_repr = repr(args)
        is_duplicate = args_repr in self._seen_args
        self._seen_args.add(args_repr)

        eval_res: FastEvalResult = self._worker.evaluate(
            source_code=p.source_code,
            entry_point=p.function_name,
            args_repr=args_repr,
        )

        # Filter traced lines to executable lines inside target function
        hit_lines = eval_res.covered_lines & p.executable_lines
        new_lines = hit_lines - self._covered_lines
        new_arcs = eval_res.covered_arcs - self._covered_arcs

        self._covered_lines.update(new_lines)
        self._covered_arcs.update(new_arcs)

        total_l = max(1, len(p.executable_lines))
        line_cov = min(1.0, len(self._covered_lines) / total_l)
        branch_cov = min(1.0, len(self._covered_arcs) / max(1, p.estimated_arcs))

        reward = 0.0
        if eval_res.timed_out or not eval_res.ok:
            self._last_valid = 0.0
            self._last_line_gain = 0.0
            self._last_branch_gain = 0.0
            reward -= rc.error_penalty
        else:
            self._last_valid = 1.0
            line_gain = len(new_lines) / total_l
            branch_gain = len(new_arcs) / max(1, p.estimated_arcs)
            self._last_line_gain = line_gain
            self._last_branch_gain = branch_gain

            if new_lines or new_arcs:
                reward += rc.line_weight * line_gain + rc.branch_weight * branch_gain
                self._productive_inputs.append(args)
                if not self._completed_bonus_given and len(self._covered_lines) >= len(p.executable_lines):
                    reward += rc.completion_bonus
                    self._completed_bonus_given = True
            else:
                reward -= rc.repeat_penalty * (1.5 if is_duplicate else 1.0)

        # Record history for valid non-timeout runs
        if eval_res.ok and not eval_res.timed_out:
            self._history.append(
                GeneratedTestCase(
                    step=self._step_count,
                    action=action_int,
                    args_repr=args_repr,
                    raised=eval_res.raised,
                    exception_type=eval_res.exception_type,
                    return_repr=eval_res.return_repr,
                    new_lines=len(new_lines),
                    new_arcs=len(new_arcs),
                    cumulative_line_coverage=round(line_cov * 100.0, 2),
                    cumulative_branch_coverage=round(branch_cov * 100.0, 2),
                    reward=round(reward, 4),
                )
            )

        terminated = len(self._covered_lines) >= len(p.executable_lines) and self._step_count >= 5
        truncated = self._step_count >= self.max_steps

        info = {
            "function_name": p.function_name,
            "line_coverage": round(line_cov * 100.0, 2),
            "branch_coverage": round(branch_cov * 100.0, 2),
            "new_lines": len(new_lines),
            "new_arcs": len(new_arcs),
            "timed_out": eval_res.timed_out,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def build_pytest_code(self) -> str:
        """Synthesize a clean, compilable pytest file from productive RL-discovered inputs."""
        fn = self._current_profile.function_name
        # Keep productive cases (that increased coverage), fallback to first few valid cases
        selected = [h for h in self._history if h.new_lines > 0 or h.new_arcs > 0]
        if not selected:
            selected = self._history[:3]

        # Deduplicate by args_repr
        unique: list[GeneratedTestCase] = []
        seen: set[str] = set()
        for item in selected:
            if item.args_repr not in seen:
                seen.add(item.args_repr)
                unique.append(item)

        needs_pytest = any(
            item.raised and item.exception_type in _STANDARD_EXCEPTIONS
            for item in unique
        )

        lines: list[str] = []
        if needs_pytest:
            lines.append("import pytest")
            lines.append("")

        test_idx = 0
        for item in unique:
            try:
                parsed_args = ast.literal_eval(item.args_repr)
                if not isinstance(parsed_args, tuple):
                    parsed_args = (parsed_args,)
            except Exception:
                continue

            call_args = ", ".join(repr(a) for a in parsed_args)
            test_idx += 1

            if item.raised and item.exception_type in _STANDARD_EXCEPTIONS:
                lines.append(f"def test_rl_{test_idx}():")
                lines.append(f"    with pytest.raises({item.exception_type}):")
                lines.append(f"        {fn}({call_args})")
                lines.append("")
            elif not item.raised:
                can_assert = False
                if item.return_repr is not None:
                    try:
                        ast.literal_eval(item.return_repr)
                        can_assert = True
                    except Exception:
                        can_assert = False
                lines.append(f"def test_rl_{test_idx}():")
                if can_assert:
                    lines.append(f"    result = {fn}({call_args})")
                    lines.append(f"    assert result == {item.return_repr}")
                else:
                    lines.append(f"    {fn}({call_args})")
                lines.append("")

        if test_idx == 0:
            lines.append("def test_rl_1():")
            lines.append(f"    assert callable({fn})")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def close(self) -> None:
        if self._owns_worker and self._worker is not None:
            self._worker.close()
