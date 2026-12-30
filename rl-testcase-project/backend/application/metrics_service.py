from __future__ import annotations

import ast
from radon.complexity import cc_rank, cc_visit
from radon.metrics import h_visit, mi_visit
from radon.raw import analyze as raw_analyze

from backend.domain.entities import CodeMetricsResult, FunctionComplexity
from backend.domain.interfaces import AnalysisRepositoryInterface, MetricsAnalyzerInterface


class RadonMetricsService(MetricsAnalyzerInterface):
    """US-2: Computes all 14 real Radon metrics without mock or hardcoded values."""

    def __init__(self, repository: AnalysisRepositoryInterface | None = None) -> None:
        self._repository = repository

    def analyze(
        self,
        source_code: str,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> CodeMetricsResult:
        if not isinstance(source_code, str) or not source_code.strip():
            result = CodeMetricsResult(
                valid=False,
                error="Source code is empty.",
            )
            self._persist(source_code or "", result, dataset_name, external_id)
            return result

        try:
            ast.parse(source_code)
        except SyntaxError as exc:
            result = CodeMetricsResult(
                valid=False,
                error=f"SyntaxError at line {exc.lineno}, offset {exc.offset}: {exc.msg}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        try:
            raw = raw_analyze(source_code)
            halstead = h_visit(source_code).total
            cc_blocks = cc_visit(source_code)
            mi_score = float(mi_visit(source_code, multi=True))
        except Exception as exc:  # pragma: no cover - defensive crash guard
            result = CodeMetricsResult(
                valid=False,
                error=f"Radon analysis failed: {exc}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        blocks = [
            FunctionComplexity(
                name=block.name,
                block_type=type(block).__name__.lower(),
                lineno=int(block.lineno),
                complexity=int(block.complexity),
                rank=cc_rank(block.complexity),
            )
            for block in cc_blocks
        ]

        total_cc = float(sum(b.complexity for b in blocks))

        result = CodeMetricsResult(
            valid=True,
            loc=int(raw.loc),
            lloc=int(raw.lloc),
            sloc=int(raw.sloc),
            comments=int(raw.comments),
            multi=int(raw.multi),
            blank=int(raw.blank),
            halstead_difficulty=round(float(halstead.difficulty), 4),
            halstead_effort=round(float(halstead.effort), 4),
            halstead_length=int(halstead.length),
            halstead_time=round(float(halstead.time), 4),
            halstead_vocabulary=int(halstead.vocabulary),
            halstead_volume=round(float(halstead.volume), 4),
            cyclomatic_complexity=round(total_cc, 4),
            maintainability_index=round(mi_score, 4),
            blocks=blocks,
            error=None,
        )
        self._persist(source_code, result, dataset_name, external_id)
        return result

    def _persist(
        self,
        source_code: str,
        result: CodeMetricsResult,
        dataset_name: str | None,
        external_id: str | None,
    ) -> None:
        if self._repository is not None:
            self._repository.save_metrics_analysis(
                source_code=source_code,
                result=result,
                dataset_name=dataset_name,
                external_id=external_id,
            )
