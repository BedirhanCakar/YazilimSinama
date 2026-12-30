import type {
  BatchRunSummary,
  CodeMetricsResponse,
  CodePredictionResponse,
  CoverageEvaluationResponse,
  DatasetItem,
  DatasetSummary,
  FullEvaluationResponse,
  GraphAnalysisResponse,
  MutationEvaluationResponse,
  RLGenerationResponse,
  RLModelInfoResponse,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${text || resp.statusText}`);
  }
  return (await resp.json()) as T;
}

export const apiClient = {
  getDatasets(): Promise<DatasetSummary[]> {
    return requestJson<DatasetSummary[]>("/api/datasets");
  },

  getDatasetSamples(
    datasetName: string,
    offset = 0,
    limit = 20,
    split?: string
  ): Promise<DatasetItem[]> {
    const params = new URLSearchParams({
      offset: String(offset),
      limit: String(limit),
    });
    if (split) params.set("split", split);
    return requestJson<DatasetItem[]>(
      `/api/datasets/${encodeURIComponent(datasetName)}/samples?${params.toString()}`
    );
  },

  analyzeGraph(
    sourceCode: string,
    datasetName?: string | null,
    externalId?: string | null
  ): Promise<GraphAnalysisResponse> {
    return requestJson<GraphAnalysisResponse>("/api/analyze/graph", {
      method: "POST",
      body: JSON.stringify({
        source_code: sourceCode,
        dataset_name: datasetName ?? null,
        external_id: externalId ?? null,
      }),
    });
  },

  analyzeMetrics(
    sourceCode: string,
    datasetName?: string | null,
    externalId?: string | null
  ): Promise<CodeMetricsResponse> {
    return requestJson<CodeMetricsResponse>("/api/analyze/metrics", {
      method: "POST",
      body: JSON.stringify({
        source_code: sourceCode,
        dataset_name: datasetName ?? null,
        external_id: externalId ?? null,
      }),
    });
  },

  predictCode(sourceCode: string): Promise<CodePredictionResponse> {
    return requestJson<CodePredictionResponse>("/api/analyze/predict", {
      method: "POST",
      body: JSON.stringify({ source_code: sourceCode }),
    });
  },

  evaluateCoverage(
    sourceCode: string,
    testCode: string,
    entryPoint?: string | null,
    datasetName?: string | null,
    externalId?: string | null
  ): Promise<CoverageEvaluationResponse> {
    return requestJson<CoverageEvaluationResponse>("/api/evaluate/coverage", {
      method: "POST",
      body: JSON.stringify({
        source_code: sourceCode,
        test_code: testCode,
        entry_point: entryPoint ?? null,
        dataset_name: datasetName ?? null,
        external_id: externalId ?? null,
      }),
    });
  },

  evaluateMutation(
    sourceCode: string,
    testCode: string,
    entryPoint?: string | null,
    maxMutants = 50,
    datasetName?: string | null,
    externalId?: string | null
  ): Promise<MutationEvaluationResponse> {
    return requestJson<MutationEvaluationResponse>("/api/evaluate/mutation", {
      method: "POST",
      body: JSON.stringify({
        source_code: sourceCode,
        test_code: testCode,
        entry_point: entryPoint ?? null,
        max_mutants: maxMutants,
        dataset_name: datasetName ?? null,
        external_id: externalId ?? null,
      }),
    });
  },

  evaluateFull(
    sourceCode: string,
    testCode: string,
    entryPoint?: string | null,
    maxMutants = 50,
    datasetName?: string | null,
    externalId?: string | null
  ): Promise<FullEvaluationResponse> {
    return requestJson<FullEvaluationResponse>("/api/evaluate/full", {
      method: "POST",
      body: JSON.stringify({
        source_code: sourceCode,
        test_code: testCode,
        entry_point: entryPoint ?? null,
        max_mutants: maxMutants,
        dataset_name: datasetName ?? null,
        external_id: externalId ?? null,
      }),
    });
  },

  getRlModelInfo(): Promise<RLModelInfoResponse> {
    return requestJson<RLModelInfoResponse>("/api/rl/model-info");
  },

  generateRlTests(params: {
    sourceCode: string;
    existingTestCode?: string | null;
    entryPoint?: string | null;
    maxSteps?: number;
    includeMutation?: boolean;
    datasetName?: string | null;
    externalId?: string | null;
  }): Promise<RLGenerationResponse> {
    return requestJson<RLGenerationResponse>("/api/rl/generate", {
      method: "POST",
      body: JSON.stringify({
        source_code: params.sourceCode,
        existing_test_code: params.existingTestCode ?? null,
        entry_point: params.entryPoint ?? null,
        max_steps: params.maxSteps ?? 20,
        include_mutation: params.includeMutation ?? false,
        dataset_name: params.datasetName ?? null,
        external_id: params.externalId ?? null,
      }),
    });
  },

  startBatch(params: {
    datasetName: string;
    limit: number | null;
    includeMutation: boolean;
    maxSteps?: number;
  }): Promise<BatchRunSummary> {
    return requestJson<BatchRunSummary>("/api/batch/start", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: params.datasetName,
        limit: params.limit,
        include_mutation: params.includeMutation,
        max_steps: params.maxSteps ?? 15,
      }),
    });
  },

  listBatchJobs(): Promise<BatchRunSummary[]> {
    return requestJson<BatchRunSummary[]>("/api/batch/jobs");
  },

  getBatchJob(jobId: number): Promise<BatchRunSummary> {
    return requestJson<BatchRunSummary>(`/api/batch/jobs/${jobId}`);
  },

  getBatchComparison(): Promise<BatchRunSummary[]> {
    return requestJson<BatchRunSummary[]>("/api/batch/comparison");
  },

  getBatchExportUrl(jobId: number, format: "csv" | "json"): string {
    return `${API_BASE}/api/batch/jobs/${jobId}/export?format=${format}`;
  },
};
