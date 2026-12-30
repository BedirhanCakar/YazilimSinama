from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.api.schemas import (
    AnalyzeCodeRequest,
    CodeMetricsResponse,
    DatasetItemResponse,
    DatasetSummaryResponse,
    GraphAnalysisResponse,
)
from backend.application.dataset_service import DatasetService
from backend.application.graph_service import AstGraphService
from backend.application.metrics_service import RadonMetricsService
from backend.infrastructure.database import DatabaseManager
from backend.infrastructure.datasets.factory import DatasetReaderFactory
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
