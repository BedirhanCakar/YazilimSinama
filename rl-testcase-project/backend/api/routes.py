from __future__ import annotations

from dataclasses import asdict
import time

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from backend.api.schemas import (
    AnalyzeCodeRequest,
    BatchRunSummaryResponse,
    BatchStartRequest,
    CodeMetricsResponse,
    CodePredictionRequest,
    CodePredictionResponse,
    CoverageEvaluationResponse,
    DatasetItemResponse,
    DatasetSummaryResponse,
    EvaluateRequest,
    FullEvaluationResponse,
    GraphAnalysisResponse,
    MutationEvaluationResponse,
    RLGenerateRequest,
    RLGenerationResponse,
    RLModelInfoResponse,
)
from backend.application.batch_evaluation_service import BatchEvaluationService
from backend.application.coverage_service import CoverageEvaluationService
from backend.application.dataset_service import DatasetService
from backend.application.graph_service import AstGraphService
from backend.application.metrics_service import RadonMetricsService
from backend.application.mutation_service import MutationEvaluationService
from backend.application.prediction_service import CodePredictionService
from backend.application.rl_generation_service import RLGenerationService, RLModelLoader
from backend.infrastructure.database import DatabaseManager
from backend.infrastructure.datasets.factory import DatasetReaderFactory
from backend.infrastructure.execution.subprocess_runner import SubprocessTestRunner
from backend.infrastructure.repositories import SQLiteAnalysisRepository

router = APIRouter(prefix="/api", tags=["analysis"])


def get_repository() -> SQLiteAnalysisRepository:
    return SQLiteAnalysisRepository(DatabaseManager())


def get_dataset_service(
    repo: SQLiteAnalysisRepository = Depends(get_repository),
) -> DatasetService:
    return DatasetService(factory=DatasetReaderFactory(), repository=repo)


def get_graph_service(
    repo: SQLiteAnalysisRepository = Depends(get_repository),
) -> AstGraphService:
    return AstGraphService(repository=repo)


def get_metrics_service(
    repo: SQLiteAnalysisRepository = Depends(get_repository),
) -> RadonMetricsService:
    return RadonMetricsService(repository=repo)


def get_coverage_service(
    repo: SQLiteAnalysisRepository = Depends(get_repository),
) -> CoverageEvaluationService:
    return CoverageEvaluationService(
        runner=SubprocessTestRunner(timeout_seconds=3.0),
        repository=repo,
    )


def get_mutation_service(
    repo: SQLiteAnalysisRepository = Depends(get_repository),
) -> MutationEvaluationService:
    return MutationEvaluationService(
        runner=SubprocessTestRunner(timeout_seconds=3.0),
        repository=repo,
    )


def get_rl_service(
    repo: SQLiteAnalysisRepository = Depends(get_repository),
) -> RLGenerationService:
    return RLGenerationService(
        model_loader=RLModelLoader(),
        repository=repo,
        subprocess_timeout=3.0,
    )


def get_batch_service(
    repo: SQLiteAnalysisRepository = Depends(get_repository),
) -> BatchEvaluationService:
    return BatchEvaluationService(
        factory=DatasetReaderFactory(),
        repository=repo,
    )


def get_prediction_service() -> CodePredictionService:
    return CodePredictionService()


@router.get("/datasets", response_model=list[DatasetSummaryResponse])
def list_datasets(
    service: DatasetService = Depends(get_dataset_service),
) -> list[DatasetSummaryResponse]:
    summaries = service.list_datasets()
    return [
        DatasetSummaryResponse(
            name=s.name,
            role=s.role.value,
            file_path=s.file_path,
            file_exists=s.file_exists,
            splits=s.splits,
            total_items=s.total_items,
            file_size_mb=s.file_size_mb,
        )
        for s in summaries
    ]


@router.get("/datasets/{dataset_name}/samples", response_model=list[DatasetItemResponse])
def get_dataset_samples(
    dataset_name: str,
    split: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=100),
    service: DatasetService = Depends(get_dataset_service),
) -> list[DatasetItemResponse]:
    try:
        items = service.get_samples(
            dataset_name=dataset_name,
            split=split,
            offset=offset,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return [DatasetItemResponse(**asdict(item)) for item in items]


@router.post("/analyze/graph", response_model=GraphAnalysisResponse)
def analyze_graph(
    payload: AnalyzeCodeRequest,
    service: AstGraphService = Depends(get_graph_service),
) -> GraphAnalysisResponse:
    result = service.analyze(
        source_code=payload.source_code,
        dataset_name=payload.dataset_name,
        external_id=payload.external_id,
    )
    return GraphAnalysisResponse(**asdict(result))


@router.post("/analyze/metrics", response_model=CodeMetricsResponse)
def analyze_metrics(
    payload: AnalyzeCodeRequest,
    service: RadonMetricsService = Depends(get_metrics_service),
) -> CodeMetricsResponse:
    result = service.analyze(
        source_code=payload.source_code,
        dataset_name=payload.dataset_name,
        external_id=payload.external_id,
    )
    return CodeMetricsResponse(**asdict(result))


@router.post("/evaluate/coverage", response_model=CoverageEvaluationResponse)
def evaluate_coverage(
    payload: EvaluateRequest,
    service: CoverageEvaluationService = Depends(get_coverage_service),
) -> CoverageEvaluationResponse:
    result = service.evaluate(
        source_code=payload.source_code,
        test_code=payload.test_code,
        entry_point=payload.entry_point,
        dataset_name=payload.dataset_name,
        external_id=payload.external_id,
    )
    return CoverageEvaluationResponse(**asdict(result))


@router.post("/evaluate/mutation", response_model=MutationEvaluationResponse)
def evaluate_mutation(
    payload: EvaluateRequest,
    service: MutationEvaluationService = Depends(get_mutation_service),
) -> MutationEvaluationResponse:
    result = service.evaluate(
        source_code=payload.source_code,
        test_code=payload.test_code,
        entry_point=payload.entry_point,
        max_mutants=payload.max_mutants,
        dataset_name=payload.dataset_name,
        external_id=payload.external_id,
    )
    return MutationEvaluationResponse(**asdict(result))


@router.post("/evaluate/full", response_model=FullEvaluationResponse)
def evaluate_full(
    payload: EvaluateRequest,
    coverage_service: CoverageEvaluationService = Depends(get_coverage_service),
    mutation_service: MutationEvaluationService = Depends(get_mutation_service),
) -> FullEvaluationResponse:
    start_t = time.perf_counter()
    cov_result = coverage_service.evaluate(
        source_code=payload.source_code,
        test_code=payload.test_code,
        entry_point=payload.entry_point,
        dataset_name=payload.dataset_name,
        external_id=payload.external_id,
    )
    mut_result = mutation_service.evaluate(
        source_code=payload.source_code,
        test_code=payload.test_code,
        entry_point=payload.entry_point,
        max_mutants=payload.max_mutants,
        dataset_name=payload.dataset_name,
        external_id=payload.external_id,
    )
    total_ms = round((time.perf_counter() - start_t) * 1000.0, 4)
    overall_valid = cov_result.valid and mut_result.valid
    error_msg = cov_result.error or mut_result.error
    return FullEvaluationResponse(
        valid=overall_valid,
        coverage=CoverageEvaluationResponse(**asdict(cov_result)),
        mutation=MutationEvaluationResponse(**asdict(mut_result)),
        total_execution_time_ms=total_ms,
        error=error_msg,
    )


@router.get("/rl/model-info", response_model=RLModelInfoResponse)
def get_rl_model_info(
    service: RLGenerationService = Depends(get_rl_service),
) -> RLModelInfoResponse:
    return RLModelInfoResponse(**service.get_model_info())


@router.post("/rl/generate", response_model=RLGenerationResponse)
def generate_rl_tests(
    payload: RLGenerateRequest,
    service: RLGenerationService = Depends(get_rl_service),
) -> RLGenerationResponse:
    result = service.generate(
        source_code=payload.source_code,
        existing_test_code=payload.existing_test_code,
        entry_point=payload.entry_point,
        max_steps=payload.max_steps,
        include_mutation=payload.include_mutation,
        dataset_name=payload.dataset_name,
        external_id=payload.external_id,
    )
    return RLGenerationResponse(**asdict(result))


@router.post("/batch/start", response_model=BatchRunSummaryResponse)
def start_batch_evaluation(
    payload: BatchStartRequest,
    service: BatchEvaluationService = Depends(get_batch_service),
) -> BatchRunSummaryResponse:
    try:
        summary = service.start_batch(
            dataset_name=payload.dataset_name,
            split=payload.split,
            limit=payload.limit,
            include_mutation=payload.include_mutation,
            max_steps=payload.max_steps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return BatchRunSummaryResponse(**asdict(summary))


@router.get("/batch/jobs", response_model=list[BatchRunSummaryResponse])
def list_batch_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    service: BatchEvaluationService = Depends(get_batch_service),
) -> list[BatchRunSummaryResponse]:
    return [BatchRunSummaryResponse(**asdict(j)) for j in service.list_jobs(limit=limit)]


@router.get("/batch/comparison", response_model=list[BatchRunSummaryResponse])
def get_batch_comparison(
    service: BatchEvaluationService = Depends(get_batch_service),
) -> list[BatchRunSummaryResponse]:
    return [BatchRunSummaryResponse(**asdict(j)) for j in service.get_comparison()]


@router.get("/batch/jobs/{job_id}", response_model=BatchRunSummaryResponse)
def get_batch_job_detail(
    job_id: int,
    service: BatchEvaluationService = Depends(get_batch_service),
) -> BatchRunSummaryResponse:
    job = service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Batch job {job_id} not found.")
    return BatchRunSummaryResponse(**asdict(job))


@router.get("/batch/jobs/{job_id}/export")
def export_batch_job(
    job_id: int,
    format: str = Query(default="csv", alias="format"),
    service: BatchEvaluationService = Depends(get_batch_service),
) -> Response:
    try:
        content, media_type, filename = service.export_job(job_id=job_id, fmt=format)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/analyze/predict", response_model=CodePredictionResponse)
def predict_code_metrics(
    payload: CodePredictionRequest,
    service: CodePredictionService = Depends(get_prediction_service),
) -> CodePredictionResponse:
    result = service.predict(source_code=payload.source_code)
    return CodePredictionResponse(**asdict(result))
