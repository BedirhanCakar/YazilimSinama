export interface DatasetSummary {
  name: string;
  role: string;
  file_path: string;
  file_exists: boolean;
  splits: string[];
  total_items: number | null;
  file_size_mb: number;
}

export interface DatasetItem {
  dataset: string;
  item_id: string;
  source_code: string;
  entry_point: string | null;
  split: string;
  reference_test: string | null;
  metadata: Record<string, unknown>;
}

export interface GraphNode {
  id: string;
  label: string;
  node_type: string;
  lineno: number | null;
  args: string[];
}

export interface GraphEdge {
  source: string;
  target: string;
  edge_type: string;
  lineno: number | null;
}

export interface GraphAnalysisResponse {
  valid: boolean;
  nodes: GraphNode[];
  edges: GraphEdge[];
  node_count: number;
  edge_count: number;
  error: string | null;
}

export interface FunctionComplexity {
  name: string;
  block_type: string;
  lineno: number;
  complexity: number;
  rank: string;
}

export interface CodeMetricsResponse {
  valid: boolean;
  loc: number;
  lloc: number;
  sloc: number;
  comments: number;
  multi: number;
  blank: number;
  halstead_difficulty: number;
  halstead_effort: number;
  halstead_length: number;
  halstead_time: number;
  halstead_vocabulary: number;
  halstead_volume: number;
  cyclomatic_complexity: number;
  maintainability_index: number;
  blocks: FunctionComplexity[];
  error: string | null;
}

export interface CodePredictionResponse {
  valid: boolean;
  estimated_optimum_test_count: number;
  estimated_defect_count: number;
  halstead_defect_estimate: number;
  risk_level: "Low" | "Medium" | "High" | string;
  model_used: string;
  factors: Record<string, number | string>;
  error: string | null;
}

export interface FunctionCoverageItem {
  name: string;
  node_type: string;
  start_line: number;
  end_line: number;
  total_lines: number;
  covered_lines: number;
  missed_lines: number;
  line_coverage: number;
  covered_line_numbers: number[];
  missed_line_numbers: number[];
}

export interface CoverageEvaluationResponse {
  valid: boolean;
  timed_out: boolean;
  total_lines: number;
  covered_lines: number;
  missed_lines: number;
  covered_line_numbers: number[];
  missed_line_numbers: number[];
  line_coverage: number;
  branch_coverage: number;
  total_branches: number;
  covered_branches: number;
  function_tree: FunctionCoverageItem[];
  total_tests: number;
  passed_tests: number;
  failed_tests: number;
  error_tests: number;
  execution_time_ms: number;
  stdout: string;
  stderr: string;
  error: string | null;
}

export interface CompilationCheckItem {
  name: string;
  lineno: number;
  compiled: boolean;
  error: string | null;
}

export interface MutantDetail {
  mutant_id: number;
  lineno: number;
  operator: string;
  original: string;
  mutated: string;
  status: "killed" | "survived" | "timeout" | string;
  execution_time_ms: number;
}

export interface MutationEvaluationResponse {
  valid: boolean;
  timed_out: boolean;
  compilation_rate: number;
  compiled_tests: number;
  total_test_functions: number;
  total_mutants: number;
  killed_mutants: number;
  survived_mutants: number;
  timeout_mutants: number;
  mutation_score: number;
  execution_time_ms: number;
  mutants: MutantDetail[];
  compilation_details: CompilationCheckItem[];
  error: string | null;
}

export interface FullEvaluationResponse {
  valid: boolean;
  coverage: CoverageEvaluationResponse;
  mutation: MutationEvaluationResponse;
  total_execution_time_ms: number;
  error: string | null;
}

export interface RLStepHistoryItem {
  step: number;
  action: number;
  action_name: string;
  args_repr: string;
  new_lines: number;
  new_arcs: number;
  cumulative_line_coverage: number;
  cumulative_branch_coverage: number;
  reward: number;
}

export interface RLGenerationResponse {
  valid: boolean;
  timed_out: boolean;
  function_name: string | null;
  generated_test_code: string;
  step_history: RLStepHistoryItem[];
  line_coverage: number;
  branch_coverage: number;
  total_lines: number;
  covered_lines: number;
  missed_lines: number;
  covered_line_numbers: number[];
  missed_line_numbers: number[];
  total_tests: number;
  passed_tests: number;
  failed_tests: number;
  compilation_rate: number;
  execution_time_ms: number;
  mutation_score: number | null;
  error: string | null;
}

export interface RLModelInfoResponse {
  model_loaded: boolean;
  model_exists: boolean;
  model_path: string;
  model_size_kb: number;
  algorithm: string;
  training_report: Record<string, unknown> | null;
}

export interface BatchRunItem {
  external_id: string;
  function_name: string | null;
  status: string;
  line_coverage: number;
  branch_coverage: number;
  test_count: number;
  passed_tests: number;
  failed_tests: number;
  compilation_rate: number;
  mutation_score: number | null;
  execution_time_ms: number;
  error_message: string | null;
  generated_test_code: string;
}

export interface BatchRunSummary {
  job_id: number;
  dataset_name: string;
  dataset_role: string;
  split: string;
  status: "queued" | "running" | "completed" | "failed" | string;
  include_mutation: boolean;
  total_items: number;
  processed_items: number;
  progress_percent: number;
  success_count: number;
  error_count: number;
  avg_line_coverage: number;
  avg_branch_coverage: number;
  avg_test_count: number;
  avg_compilation_rate: number;
  avg_mutation_score: number | null;
  total_execution_time_ms: number;
  avg_execution_time_ms: number;
  started_at: string;
  finished_at: string | null;
  error_message: string | null;
  items: BatchRunItem[];
}
