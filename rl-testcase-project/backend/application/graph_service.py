from __future__ import annotations

import ast
import networkx as nx

from backend.domain.entities import GraphAnalysisResult, GraphEdge, GraphNode
from backend.domain.interfaces import AnalysisRepositoryInterface, GraphAnalyzerInterface


def _resolve_call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _resolve_call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _resolve_call_name(node.func)
    return "<dynamic_call>"


def _extract_args(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    args: list[str] = [a.arg for a in func_node.args.posonlyargs]
    args.extend(a.arg for a in func_node.args.args)
    if func_node.args.vararg:
        args.append(f"*{func_node.args.vararg.arg}")
    args.extend(a.arg for a in func_node.args.kwonlyargs)
    if func_node.args.kwarg:
        args.append(f"**{func_node.args.kwarg.arg}")
    return args


class _CallGraphVisitor(ast.NodeVisitor):
    """AST visitor populating a NetworkX DiGraph of definitions and function calls."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._scope_stack: list[str] = ["<module>"]
        self._defined_symbols: dict[str, str] = {}
        self.graph.add_node(
            "<module>",
            label="<module>",
            node_type="module",
            lineno=1,
            args=[],
        )

    @property
    def _current_scope(self) -> str:
        return self._scope_stack[-1]

    def _register_definitions_first(self, tree: ast.AST) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                self._defined_symbols[node.name] = node.name
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qual = f"{node.name}.{item.name}"
                        self._defined_symbols[qual] = qual
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._defined_symbols.setdefault(node.name, node.name)

    def build(self, tree: ast.AST) -> nx.DiGraph:
        self._register_definitions_first(tree)
        self.visit(tree)
        return self.graph

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent = self._current_scope
        class_id = node.name if parent == "<module>" else f"{parent}.{node.name}"
        self.graph.add_node(
            class_id,
            label=node.name,
            node_type="class",
            lineno=node.lineno,
            args=[],
        )
        self.graph.add_edge(parent, class_id, edge_type="defines", lineno=node.lineno)
        self._scope_stack.append(class_id)
        self.generic_visit(node)
        self._scope_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent = self._current_scope
        parent_type = self.graph.nodes[parent].get("node_type")
        is_method = parent_type == "class"
        func_id = node.name if parent == "<module>" else f"{parent}.{node.name}"
        self.graph.add_node(
            func_id,
            label=node.name,
            node_type="method" if is_method else "function",
            lineno=node.lineno,
            args=_extract_args(node),
        )
        self.graph.add_edge(parent, func_id, edge_type="defines", lineno=node.lineno)
        self._scope_stack.append(func_id)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        caller = self._current_scope
        raw_callee = _resolve_call_name(node.func)

        if raw_callee.startswith("self.") and "." in caller:
            class_prefix = caller.split(".", 1)[0]
            candidate = f"{class_prefix}.{raw_callee.split('.', 1)[1]}"
            target_id = self._defined_symbols.get(candidate, raw_callee)
        else:
            target_id = self._defined_symbols.get(raw_callee, raw_callee)

        if target_id not in self.graph:
            self.graph.add_node(
                target_id,
                label=target_id,
                node_type="external_call",
                lineno=node.lineno,
                args=[],
            )
        self.graph.add_edge(caller, target_id, edge_type="calls", lineno=node.lineno)
        self.generic_visit(node)


class AstGraphService(GraphAnalyzerInterface):
    """US-1: Builds a directed call/structure graph from Python code via ast + networkx."""

    def __init__(self, repository: AnalysisRepositoryInterface | None = None) -> None:
        self._repository = repository

    def analyze(
        self,
        source_code: str,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> GraphAnalysisResult:
        if not isinstance(source_code, str) or not source_code.strip():
            result = GraphAnalysisResult(
                valid=False,
                error="Source code is empty.",
            )
            self._persist(source_code or "", result, dataset_name, external_id)
            return result

        try:
            tree = ast.parse(source_code)
        except SyntaxError as exc:
            result = GraphAnalysisResult(
                valid=False,
                error=f"SyntaxError at line {exc.lineno}, offset {exc.offset}: {exc.msg}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result
        except Exception as exc:  # pragma: no cover - defensive crash guard
            result = GraphAnalysisResult(
                valid=False,
                error=f"Failed to parse source code: {exc}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        visitor = _CallGraphVisitor()
        digraph = visitor.build(tree)

        nodes = [
            GraphNode(
                id=str(node_id),
                label=str(attrs.get("label", node_id)),
                node_type=str(attrs.get("node_type", "unknown")),
                lineno=attrs.get("lineno"),
                args=list(attrs.get("args", [])),
            )
            for node_id, attrs in digraph.nodes(data=True)
        ]
        edges = [
            GraphEdge(
                source=str(src),
                target=str(dst),
                edge_type=str(attrs.get("edge_type", "calls")),
                lineno=attrs.get("lineno"),
            )
            for src, dst, attrs in digraph.edges(data=True)
        ]

        result = GraphAnalysisResult(
            valid=True,
            nodes=nodes,
            edges=edges,
            node_count=digraph.number_of_nodes(),
            edge_count=digraph.number_of_edges(),
            error=None,
        )
        self._persist(source_code, result, dataset_name, external_id)
        return result

    def _persist(
        self,
        source_code: str,
        result: GraphAnalysisResult,
        dataset_name: str | None,
        external_id: str | None,
    ) -> None:
        if self._repository is not None:
            self._repository.save_graph_analysis(
                source_code=source_code,
                result=result,
                dataset_name=dataset_name,
                external_id=external_id,
            )
