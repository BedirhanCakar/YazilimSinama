from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
from typing import Iterable

from backend.domain.interfaces import DatasetReaderStrategy


_SAFE_STDLIB_MODULES = frozenset(
    {
        "bisect",
        "collections",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
    }
)

_BUILTIN_NAMES = frozenset(dir(builtins))


@dataclass(frozen=True)
class ExtractedFunction:
    """A self-contained, executable Python function extracted from a dataset record."""

    dataset: str
    item_id: str
    function_name: str
    source_code: str
    num_params: int
    executable_lines: int
    branch_count: int


def _collect_bound_names(fn: ast.FunctionDef) -> set[str]:
    bound: set[str] = {fn.name}
    for arg in (
        fn.args.posonlyargs
        + fn.args.args
        + fn.args.kwonlyargs
        + ([fn.args.vararg] if fn.args.vararg else [])
        + ([fn.args.kwarg] if fn.args.kwarg else [])
    ):
        bound.add(arg.arg)

    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
    return bound


def _collect_loaded_names(fn: ast.FunctionDef) -> set[str]:
    loaded: set[str] = set()
    # Walk only body statements (skip annotations so typing names don't falsely fail)
    for stmt in fn.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
    return loaded


def _collect_safe_imports(tree: ast.Module) -> dict[str, str]:
    """Map imported symbol -> import statement for safe stdlib imports at module top level."""
    imports: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split(".")[0]
                if root in _SAFE_STDLIB_MODULES:
                    bound = alias.asname or root
                    imports[bound] = (
                        f"import {alias.name} as {alias.asname}"
                        if alias.asname
                        else f"import {alias.name}"
                    )
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.level == 0:
            root = stmt.module.split(".")[0]
            if root in _SAFE_STDLIB_MODULES:
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    imports[bound] = (
                        f"from {stmt.module} import {alias.name} as {alias.asname}"
                        if alias.asname
                        else f"from {stmt.module} import {alias.name}"
                    )
    return imports


def _count_branches_and_lines(fn: ast.FunctionDef) -> tuple[int, int]:
    branches = 0
    lines: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.IfExp, ast.Try)):
            branches += 1
        elif isinstance(node, ast.BoolOp):
            branches += max(1, len(node.values) - 1)
        if isinstance(node, ast.stmt) and hasattr(node, "lineno"):
            # Skip docstring Expr
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            lines.add(int(node.lineno))
    return len(lines), branches


def extract_standalone_functions(
    source_code: str,
    dataset: str = "custom",
    item_id: str = "custom",
    min_lines: int = 3,
    max_params: int = 5,
) -> list[ExtractedFunction]:
    """Extract self-contained, dependency-free Python functions from source_code via AST."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    safe_imports = _collect_safe_imports(tree)
    extracted: list[ExtractedFunction] = []

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name.startswith("__"):
            continue
        if node.decorator_list:
            continue

        all_args = node.args.posonlyargs + node.args.args
        if not all_args or len(all_args) > max_params:
            continue
        if all_args[0].arg in ("self", "cls"):
            continue

        # Skip functions with nested non-stdlib imports or yield (generators need iteration)
        has_bad_construct = False
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await)):
                has_bad_construct = True
                break
            if isinstance(sub, ast.Import):
                if any(a.name.split(".")[0] not in _SAFE_STDLIB_MODULES for a in sub.names):
                    has_bad_construct = True
                    break
            if isinstance(sub, ast.ImportFrom):
                if sub.level > 0 or not sub.module or sub.module.split(".")[0] not in _SAFE_STDLIB_MODULES:
                    has_bad_construct = True
                    break
        if has_bad_construct:
            continue

        bound = _collect_bound_names(node)
        loaded = _collect_loaded_names(node)
        external_refs = loaded - bound - _BUILTIN_NAMES

        # Every external ref must be satisfied by a safe stdlib import
        if not external_refs.issubset(safe_imports.keys()):
            continue

        needed_imports = sorted({safe_imports[name] for name in external_refs})
        # Also include typing imports if annotations reference typing symbols
        ann_names: set[str] = set()
        for arg in all_args + node.args.kwonlyargs:
            if arg.annotation is not None:
                for sub in ast.walk(arg.annotation):
                    if isinstance(sub, ast.Name):
                        ann_names.add(sub.id)
        if node.returns is not None:
            for sub in ast.walk(node.returns):
                if isinstance(sub, ast.Name):
                    ann_names.add(sub.id)
        for an in ann_names:
            if an in safe_imports and safe_imports[an] not in needed_imports:
                needed_imports.append(safe_imports[an])

        exec_lines, branches = _count_branches_and_lines(node)
        if exec_lines < min_lines:
            continue

        fn_code = ast.unparse(node)
        full_code = ("\n".join(needed_imports) + "\n\n" + fn_code) if needed_imports else fn_code

        try:
            compile(full_code, filename=f"<extracted:{node.name}>", mode="exec")
        except Exception:
            continue

        extracted.append(
            ExtractedFunction(
                dataset=dataset,
                item_id=item_id,
                function_name=node.name,
                source_code=full_code,
                num_params=len(all_args),
                executable_lines=exec_lines,
                branch_count=branches,
            )
        )

    return extracted


def extract_functions_from_reader(
    reader: DatasetReaderStrategy,
    split: str = "test",
    max_records: int = 200,
    max_functions: int = 40,
    min_lines: int = 4,
) -> list[ExtractedFunction]:
    """Stream records from a dataset reader and collect unique standalone functions."""
    results: list[ExtractedFunction] = []
    seen_code_hashes: set[str] = set()

    batch_size = 50
    offset = 0
    while offset < max_records and len(results) < max_functions:
        items = reader.read_items(split=split, offset=offset, limit=min(batch_size, max_records - offset))
        if not items:
            break
        offset += len(items)
        for item in items:
            funcs = extract_standalone_functions(
                source_code=item.source_code,
                dataset=item.dataset,
                item_id=item.item_id,
                min_lines=min_lines,
            )
            for fn in funcs:
                key = f"{fn.function_name}:{len(fn.source_code)}"
                if key in seen_code_hashes:
                    continue
                seen_code_hashes.add(key)
                results.append(fn)
                if len(results) >= max_functions:
                    break
            if len(results) >= max_functions:
                break

    return results
