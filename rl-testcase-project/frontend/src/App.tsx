import React, { useCallback, useEffect, useState } from "react";
import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import {
  Activity,
  BarChart3,
  Cpu,
  GitBranch,
  Layers,
  Moon,
  Play,
  Sun,
  Terminal,
  Zap,
} from "lucide-react";
import { apiClient } from "./api/client";
import { BatchReportsView } from "./components/BatchReportsView";
import { BottomTestResultsPanel } from "./components/BottomTestResultsPanel";
import { CallGraphPanel } from "./components/CallGraphPanel";
import { CodeEditorSplit } from "./components/CodeEditorSplit";
import { DatasetExplorer } from "./components/DatasetExplorer";
import { MetricsPredictPanel } from "./components/MetricsPredictPanel";
import { RLProgressPanel } from "./components/RLProgressPanel";
import type {
  CodeMetricsResponse,
  CodePredictionResponse,
  CoverageEvaluationResponse,
  DatasetItem,
  DatasetSummary,
  GraphAnalysisResponse,
  MutationEvaluationResponse,
  RLGenerationResponse,
  RLModelInfoResponse,
} from "./types/api";

type AppMode = "workbench" | "batch";
type RightTab = "graph" | "metrics" | "rl";

const PAGE_SIZE = 20;

export default function App() {
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [mode, setMode] = useState<AppMode>("workbench");
  const [rightTab, setRightTab] = useState<RightTab>("graph");

  // Backend & PPO model status
  const [modelInfo, setModelInfo] = useState<RLModelInfoResponse | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);

  // Dataset explorer state
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<string>("humaneval");
  const [samples, setSamples] = useState<DatasetItem[]>([]);
  const [offset, setOffset] = useState<number>(0);
  const [loadingSamples, setLoadingSamples] = useState<boolean>(false);

  // Active editor state
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [activeEntryPoint, setActiveEntryPoint] = useState<string | null>(null);
  const [sourceCode, setSourceCode] = useState<string>("");
  const [testCode, setTestCode] = useState<string>("");
  const [jumpToLine, setJumpToLine] = useState<number | null>(null);

  // Live backend analysis results (strictly real API outputs)
  const [graphResult, setGraphResult] = useState<GraphAnalysisResponse | null>(null);
  const [metricsResult, setMetricsResult] = useState<CodeMetricsResponse | null>(null);
  const [predictionResult, setPredictionResult] = useState<CodePredictionResponse | null>(null);
  const [coverageResult, setCoverageResult] = useState<CoverageEvaluationResponse | null>(null);
  const [mutationResult, setMutationResult] = useState<MutationEvaluationResponse | null>(null);
  const [rlResult, setRlResult] = useState<RLGenerationResponse | null>(null);

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [globalError, setGlobalError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const loadInitialData = useCallback(async () => {
    try {
      const [dsList, rlInfo] = await Promise.all([
        apiClient.getDatasets(),
        apiClient.getRlModelInfo(),
      ]);
      setDatasets(dsList);
      setModelInfo(rlInfo);
      setBackendOnline(true);
    } catch (err) {
      setBackendOnline(false);
      setGlobalError(
        err instanceof Error
          ? `Backend bağlantısı kurulamadı: ${err.message}`
          : "Backend bağlantısı kurulamadı."
      );
    }
  }, []);

  useEffect(() => {
    loadInitialData();
  }, [loadInitialData]);

  useEffect(() => {
    let cancelled = false;
    const fetchSamples = async () => {
      setLoadingSamples(true);
      try {
        const list = await apiClient.getDatasetSamples(
          selectedDataset,
          offset,
          PAGE_SIZE
        );
        if (!cancelled) {
          setSamples(list);
          // Load first real sample into editor on initial startup
          if (!sourceCode && list.length > 0 && selectedSampleId === null) {
            const first = list[0];
            setSelectedSampleId(first.item_id);
            setActiveEntryPoint(first.entry_point);
            setSourceCode(first.source_code);
            setTestCode(first.reference_test ?? "");
          }
        }
      } catch (err) {
        if (!cancelled) {
          setGlobalError(
            err instanceof Error ? err.message : "Veri seti örnekleri okunamadı."
          );
        }
      } finally {
        if (!cancelled) setLoadingSamples(false);
      }
    };
    fetchSamples();
    return () => {
      cancelled = true;
    };
  }, [selectedDataset, offset]);

  const handleSelectDataset = (name: string) => {
    setSelectedDataset(name);
    setOffset(0);
  };

  const handleSelectSample = (item: DatasetItem) => {
    setSelectedSampleId(item.item_id);
    setActiveEntryPoint(item.entry_point);
    setSourceCode(item.source_code);
    setTestCode(item.reference_test ?? "");
    setGraphResult(null);
    setMetricsResult(null);
    setPredictionResult(null);
    setCoverageResult(null);
    setMutationResult(null);
    setRlResult(null);
    setGlobalError(null);
  };

  const handleNewCustomCode = () => {
    setSelectedSampleId(null);
    setActiveEntryPoint(null);
    setSourceCode("");
    setTestCode("");
    setGraphResult(null);
    setMetricsResult(null);
    setPredictionResult(null);
    setCoverageResult(null);
    setMutationResult(null);
    setRlResult(null);
    setGlobalError(null);
  };

  const handleAnalyzeStatic = async () => {
    setGlobalError(null);
    setBusyAction("static");
    try {
      const [g, m, p] = await Promise.all([
        apiClient.analyzeGraph(sourceCode, selectedDataset, selectedSampleId),
        apiClient.analyzeMetrics(sourceCode, selectedDataset, selectedSampleId),
        apiClient.predictCode(sourceCode),
      ]);
      setGraphResult(g);
      setMetricsResult(m);
      setPredictionResult(p);
      if (!g.valid && g.error) setGlobalError(g.error);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Statik analiz hatası.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleEvaluateCovMut = async () => {
    setGlobalError(null);
    setBusyAction("eval");
    try {
      const full = await apiClient.evaluateFull(
        sourceCode,
        testCode,
        activeEntryPoint,
        50,
        selectedDataset,
        selectedSampleId
      );
      setCoverageResult(full.coverage);
      setMutationResult(full.mutation);
      if (!full.valid && full.error) setGlobalError(full.error);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Değerlendirme hatası.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleGenerateRl = async () => {
    setGlobalError(null);
    setBusyAction("rl");
    try {
      const rl = await apiClient.generateRlTests({
        sourceCode,
        entryPoint: activeEntryPoint,
        maxSteps: 20,
        includeMutation: false,
        datasetName: selectedDataset,
        externalId: selectedSampleId,
      });
      setRlResult(rl);
      setRightTab("rl");
      if (rl.valid) {
        setTestCode(rl.generated_test_code);
        // Immediately run full coverage so bottom tree & line highlights stay 100% synced
        const cov = await apiClient.evaluateCoverage(
          sourceCode,
          rl.generated_test_code,
          rl.function_name ?? activeEntryPoint,
          selectedDataset,
          selectedSampleId
        );
        setCoverageResult(cov);
      } else if (rl.error) {
        setGlobalError(rl.error);
      }
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "RL test üretim hatası.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleFullPipeline = async () => {
    setGlobalError(null);
    setBusyAction("full");
    try {
      const [g, m, p] = await Promise.all([
        apiClient.analyzeGraph(sourceCode, selectedDataset, selectedSampleId),
        apiClient.analyzeMetrics(sourceCode, selectedDataset, selectedSampleId),
        apiClient.predictCode(sourceCode),
      ]);
      setGraphResult(g);
      setMetricsResult(m);
      setPredictionResult(p);

      let effectiveTestCode = testCode;
      if (!effectiveTestCode.trim()) {
        const rl = await apiClient.generateRlTests({
          sourceCode,
          entryPoint: activeEntryPoint,
          maxSteps: 20,
          includeMutation: false,
          datasetName: selectedDataset,
          externalId: selectedSampleId,
        });
        setRlResult(rl);
        if (rl.valid) {
          effectiveTestCode = rl.generated_test_code;
          setTestCode(rl.generated_test_code);
        }
      }

      if (effectiveTestCode.trim()) {
        const full = await apiClient.evaluateFull(
          sourceCode,
          effectiveTestCode,
          activeEntryPoint,
          50,
          selectedDataset,
          selectedSampleId
        );
        setCoverageResult(full.coverage);
        setMutationResult(full.mutation);
        if (!full.valid && full.error) setGlobalError(full.error);
      }
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Tam analiz hatası.");
    } finally {
      setBusyAction(null);
    }
  };

  const coveredLines = coverageResult?.valid
    ? coverageResult.covered_line_numbers
    : rlResult?.valid
      ? rlResult.covered_line_numbers
      : [];

  const missedLines = coverageResult?.valid
    ? coverageResult.missed_line_numbers
    : rlResult?.valid
      ? rlResult.missed_line_numbers
      : [];

  return (
    <div className="ide-shell">
      {/* 40px Top Engineering Toolbar */}
      <header className="ide-toolbar">
        <div className="toolbar-group">
          <div className="brand-title">
            <Terminal size={14} />
            <span>RL TestGen Workbench</span>
          </div>

          <div className="mode-tabs">
            <button
              className={`mode-tab ${mode === "workbench" ? "active" : ""}`}
              onClick={() => setMode("workbench")}
            >
              <Layers size={13} />
              1. Kod Analiz & RL Workbench
            </button>
            <button
              className={`mode-tab ${mode === "batch" ? "active" : ""}`}
              onClick={() => setMode("batch")}
            >
              <BarChart3 size={13} />
              2. Toplu Test & Veri Seti Raporları (US-6)
            </button>
          </div>
        </div>

        {mode === "workbench" && (
          <div className="toolbar-group">
            <button
              className="btn"
              disabled={busyAction !== null || !sourceCode.trim()}
              onClick={handleAnalyzeStatic}
            >
              <GitBranch size={12} />
              {busyAction === "static" ? "Analiz..." : "Analiz Et (Graph + Metrik)"}
            </button>
            <button
              className="btn"
              disabled={
                busyAction !== null || !sourceCode.trim() || !testCode.trim()
              }
              onClick={handleEvaluateCovMut}
            >
              <Activity size={12} />
              {busyAction === "eval" ? "Ölçülüyor..." : "Coverage & Mutation Ölç"}
            </button>
            <button
              className="btn btn-primary"
              disabled={busyAction !== null || !sourceCode.trim()}
              onClick={handleGenerateRl}
            >
              <Cpu size={12} />
              {busyAction === "rl" ? "PPO Üretiyor..." : "RL ile Test Üret"}
            </button>
            <button
              className="btn"
              disabled={busyAction !== null || !sourceCode.trim()}
              onClick={handleFullPipeline}
            >
              <Zap size={12} />
              {busyAction === "full" ? "Çalışıyor..." : "Tam Analiz"}
            </button>
          </div>
        )}

        <div className="toolbar-group">
          <div
            className="status-chip mono"
            title={
              modelInfo
                ? `${modelInfo.algorithm} | ${modelInfo.model_size_kb} KB`
                : "Backend bağlantısı"
            }
          >
            <span
              className={`status-dot ${
                backendOnline && modelInfo?.model_exists ? "ok" : "err"
              }`}
            />
            <span>
              {backendOnline
                ? modelInfo?.model_exists
                  ? `PPO Ready (${modelInfo.model_size_kb.toFixed(0)} KB)`
                  : "Model Yok"
                : "Backend Offline"}
            </span>
          </div>

          <button
            className="btn btn-icon"
            title={theme === "dark" ? "Açık Tema" : "Koyu Tema"}
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          >
            {theme === "dark" ? <Sun size={13} /> : <Moon size={13} />}
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="ide-main">
        {mode === "workbench" ? (
          <PanelGroup direction="horizontal" style={{ height: "100%", width: "100%" }}>
            {/* Left Sidebar: Dataset Explorer */}
            <Panel defaultSize={19} minSize={14} maxSize={30}>
              <DatasetExplorer
                datasets={datasets}
                selectedDataset={selectedDataset}
                samples={samples}
                selectedSampleId={selectedSampleId}
                offset={offset}
                pageSize={PAGE_SIZE}
                loadingSamples={loadingSamples}
                onSelectDataset={handleSelectDataset}
                onSelectSample={handleSelectSample}
                onChangeOffset={setOffset}
                onNewCustomCode={handleNewCustomCode}
                onRefreshDatasets={loadInitialData}
              />
            </Panel>

            <PanelResizeHandle className="resize-handle-v" />

            {/* Center + Bottom Workspace */}
            <Panel defaultSize={53} minSize={30}>
              <PanelGroup direction="vertical" style={{ height: "100%", width: "100%" }}>
                <Panel defaultSize={64} minSize={25}>
                  <CodeEditorSplit
                    theme={theme}
                    sourceCode={sourceCode}
                    testCode={testCode}
                    activeLabel={selectedSampleId ?? "Özel Kod"}
                    coveredLines={coveredLines}
                    missedLines={missedLines}
                    jumpToLine={jumpToLine}
                    onSourceChange={setSourceCode}
                    onTestChange={setTestCode}
                  />
                </Panel>

                <PanelResizeHandle className="resize-handle-h" />

                <Panel defaultSize={36} minSize={18}>
                  <BottomTestResultsPanel
                    coverage={coverageResult}
                    mutation={mutationResult}
                    globalError={globalError}
                    onJumpToLine={(ln) => setJumpToLine(ln)}
                  />
                </Panel>
              </PanelGroup>
            </Panel>

            <PanelResizeHandle className="resize-handle-v" />

            {/* Right Sidebar: Call Graph, Metrics+Predict, RL Step History */}
            <Panel defaultSize={28} minSize={20} maxSize={45}>
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-tabs">
                    <button
                      className={`panel-tab ${rightTab === "graph" ? "active" : ""}`}
                      onClick={() => setRightTab("graph")}
                    >
                      Call Graph
                    </button>
                    <button
                      className={`panel-tab ${rightTab === "metrics" ? "active" : ""}`}
                      onClick={() => setRightTab("metrics")}
                    >
                      Metrikler & Tahmin
                    </button>
                    <button
                      className={`panel-tab ${rightTab === "rl" ? "active" : ""}`}
                      onClick={() => setRightTab("rl")}
                    >
                      RL İlerleme
                    </button>
                  </div>
                </div>

                <div className="panel-body">
                  {rightTab === "graph" && (
                    <CallGraphPanel
                      graph={graphResult}
                      theme={theme}
                      onNodeClickLine={(ln) => setJumpToLine(ln)}
                    />
                  )}
                  {rightTab === "metrics" && (
                    <MetricsPredictPanel
                      metrics={metricsResult}
                      prediction={predictionResult}
                    />
                  )}
                  {rightTab === "rl" && <RLProgressPanel rlResult={rlResult} />}
                </div>
              </div>
            </Panel>
          </PanelGroup>
        ) : (
          <BatchReportsView />
        )}
      </main>
    </div>
  );
}
