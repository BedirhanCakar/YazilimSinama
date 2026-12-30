import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import type {
  CoverageEvaluationResponse,
  MutationEvaluationResponse,
} from "../types/api";

interface BottomTestResultsPanelProps {
  coverage: CoverageEvaluationResponse | null;
  mutation: MutationEvaluationResponse | null;
  globalError: string | null;
  onJumpToLine: (lineno: number) => void;
}

export const BottomTestResultsPanel: React.FC<BottomTestResultsPanelProps> = ({
  coverage,
  mutation,
  globalError,
  onJumpToLine,
}) => {
  const [activeTab, setActiveTab] = useState<"coverage" | "mutation">("coverage");

  const covBarClass = (pct: number) => {
    if (pct >= 80) return "cov-bar-fill";
    if (pct >= 50) return "cov-bar-fill warn";
    return "cov-bar-fill low";
  };

  const mutantStatusTag = (status: string) => {
    if (status === "killed") return "tag tag-green";
    if (status === "timeout") return "tag tag-amber";
    return "tag tag-red";
  };

  return (
    <div className="panel">
      <div className="panel-header">
        <div className="panel-tabs">
          <button
            className={`panel-tab ${activeTab === "coverage" ? "active" : ""}`}
            onClick={() => setActiveTab("coverage")}
          >
            <CheckCircle2 size={12} />
            Coverage Ağacı & Testler (US-3 / US-4)
          </button>
          <button
            className={`panel-tab ${activeTab === "mutation" ? "active" : ""}`}
            onClick={() => setActiveTab("mutation")}
          >
            <ShieldAlert size={12} />
            Mutation, Süre & Derlenme (US-5)
          </button>
        </div>

        <div className="toolbar-group mono" style={{ fontSize: 11 }}>
          {coverage?.valid && (
            <span className="tag tag-green">
              Line: {coverage.line_coverage.toFixed(1)}%
            </span>
          )}
          {mutation?.valid && (
            <span className="tag tag-neutral">
              Mutation: {mutation.mutation_score.toFixed(1)}%
            </span>
          )}
        </div>
      </div>

      {globalError && (
        <div className="error-banner mono">
          <span>
            <AlertTriangle size={13} style={{ marginRight: 6, verticalAlign: "middle" }} />
            {globalError}
          </span>
        </div>
      )}

      <div className="panel-body">
        {activeTab === "coverage" ? (
          !coverage ? (
            <div className="empty-state">
              Gerçek coverage ve test sonuçlarını görmek için{" "}
              <strong>Coverage & Mutation Ölç</strong> veya{" "}
              <strong>RL ile Test Üret</strong> butonunu kullanın.
            </div>
          ) : !coverage.valid ? (
            <div className="error-banner mono">
              {coverage.timed_out ? "[TIMEOUT] " : "[HATA] "}
              {coverage.error || "Coverage ölçümü başarısız."}
            </div>
          ) : (
            <div>
              <div className="kpi-strip">
                <div className="kpi-cell">
                  <span className="kpi-label">Line Coverage</span>
                  <span className="kpi-value mono">
                    {coverage.line_coverage.toFixed(2)}%
                  </span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Branch Coverage</span>
                  <span className="kpi-value mono">
                    {coverage.branch_coverage.toFixed(2)}% ({coverage.covered_branches}/
                    {coverage.total_branches})
                  </span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Satırlar (Kapsanan/Kaçırılan)</span>
                  <span className="kpi-value mono">
                    <span style={{ color: "var(--green)" }}>{coverage.covered_lines}</span> /{" "}
                    <span style={{ color: "var(--red)" }}>{coverage.missed_lines}</span> (
                    {coverage.total_lines})
                  </span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Testler (Geçen/Kalan)</span>
                  <span className="kpi-value mono">
                    <span style={{ color: "var(--green)" }}>{coverage.passed_tests}</span> /{" "}
                    <span style={{ color: coverage.failed_tests > 0 ? "var(--red)" : "var(--text-secondary)" }}>
                      {coverage.failed_tests}
                    </span>{" "}
                    ({coverage.total_tests})
                  </span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Çalışma Süresi</span>
                  <span className="kpi-value mono">
                    {coverage.execution_time_ms.toFixed(2)} ms
                  </span>
                </div>
              </div>

              <table className="ide-table">
                <thead>
                  <tr>
                    <th>Öğe / Fonksiyon</th>
                    <th>Tür</th>
                    <th>Satır Aralığı</th>
                    <th>Coverage Çubuğu</th>
                    <th style={{ textAlign: "right" }}>Line %</th>
                    <th style={{ textAlign: "right" }}>Kapsanan</th>
                    <th style={{ textAlign: "right" }}>Kaçırılan</th>
                    <th style={{ textAlign: "right" }}>Toplam</th>
                  </tr>
                </thead>
                <tbody>
                  {coverage.function_tree.map((fn) => (
                    <tr key={`${fn.name}-${fn.start_line}`}>
                      <td className="mono">
                        <button
                          type="button"
                          className="link-btn mono"
                          onClick={() => onJumpToLine(fn.start_line)}
                        >
                          {fn.name}
                        </button>
                      </td>
                      <td className="mono" style={{ color: "var(--text-secondary)" }}>
                        {fn.node_type}
                      </td>
                      <td className="mono">
                        L{fn.start_line}–L{fn.end_line}
                      </td>
                      <td>
                        <span className="cov-bar-track">
                          <span
                            className={covBarClass(fn.line_coverage)}
                            style={{ width: `${Math.min(100, fn.line_coverage)}%`, display: "block" }}
                          />
                        </span>
                      </td>
                      <td className="mono" style={{ textAlign: "right", fontWeight: 600 }}>
                        {fn.line_coverage.toFixed(1)}%
                      </td>
                      <td className="mono" style={{ textAlign: "right", color: "var(--green)" }}>
                        {fn.covered_lines}
                      </td>
                      <td className="mono" style={{ textAlign: "right", color: "var(--red)" }}>
                        {fn.missed_lines}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {fn.total_lines}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {coverage.stdout && (
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: "8px 10px",
                    fontSize: 11,
                    color: "var(--text-secondary)",
                    background: "var(--bg-root)",
                    borderTop: "1px solid var(--border)",
                    whiteSpace: "pre-wrap",
                  }}
                >
                  {coverage.stdout.trim()}
                </pre>
              )}
            </div>
          )
        ) : !mutation ? (
          <div className="empty-state">
            Gerçek AST Mutation Score ve Compilation Rate hesaplamak için{" "}
            <strong>Coverage & Mutation Ölç</strong> veya <strong>Tam Analiz</strong>{" "}
            butonuna basın.
          </div>
        ) : !mutation.valid ? (
          <div className="error-banner mono">
            {mutation.timed_out ? "[TIMEOUT] " : "[HATA] "}
            {mutation.error || "Mutation analizi başarısız."}
          </div>
        ) : (
          <div>
            <div className="kpi-strip">
              <div className="kpi-cell">
                <span className="kpi-label">Mutation Score</span>
                <span className="kpi-value mono">
                  {mutation.mutation_score.toFixed(2)}%
                </span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">Compilation Rate</span>
                <span className="kpi-value mono">
                  {mutation.compilation_rate.toFixed(2)}% ({mutation.compiled_tests}/
                  {mutation.total_test_functions})
                </span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">Killed / Survived / Timeout</span>
                <span className="kpi-value mono">
                  <span style={{ color: "var(--green)" }}>{mutation.killed_mutants}</span> /{" "}
                  <span style={{ color: "var(--red)" }}>{mutation.survived_mutants}</span> /{" "}
                  <span style={{ color: "var(--amber)" }}>{mutation.timeout_mutants}</span>
                </span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">Toplam Mutant</span>
                <span className="kpi-value mono">{mutation.total_mutants}</span>
              </div>
              <div className="kpi-cell">
                <span className="kpi-label">Toplam Süre</span>
                <span className="kpi-value mono">
                  {mutation.execution_time_ms.toFixed(2)} ms
                </span>
              </div>
            </div>

            <table className="ide-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Satır</th>
                  <th>Operatör</th>
                  <th>Dönüşüm (Orijinal → Mutant)</th>
                  <th>Durum</th>
                  <th style={{ textAlign: "right" }}>Süre (ms)</th>
                </tr>
              </thead>
              <tbody>
                {mutation.mutants.map((m) => (
                  <tr key={m.mutant_id}>
                    <td className="mono">{m.mutant_id}</td>
                    <td className="mono">
                      <button
                        type="button"
                        className="link-btn mono"
                        onClick={() => onJumpToLine(m.lineno)}
                      >
                        L{m.lineno}
                      </button>
                    </td>
                    <td className="mono" style={{ color: "var(--text-secondary)" }}>
                      {m.operator}
                    </td>
                    <td className="mono">
                      {m.original} -&gt; {m.mutated}
                    </td>
                    <td>
                      <span className={mutantStatusTag(m.status)}>{m.status}</span>
                    </td>
                    <td className="mono" style={{ textAlign: "right" }}>
                      {m.execution_time_ms.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
