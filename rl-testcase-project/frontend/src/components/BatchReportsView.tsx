import React, { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Download, Play, RefreshCw } from "lucide-react";
import { apiClient } from "../api/client";
import type { BatchRunSummary } from "../types/api";

const ALL_DATASETS = [
  { key: "testgenevallite", label: "TestGenEvalLite", role: "reward_tuning" },
  { key: "testgeneval", label: "TestGenEval", role: "main_experiment" },
  { key: "humaneval", label: "HumanEval", role: "external_test" },
  { key: "small_dataset", label: "67_Phython_Code_Small_DataSet", role: "external_test" },
];

export const BatchReportsView: React.FC = () => {
  const [selectedDatasets, setSelectedDatasets] = useState<string[]>(["humaneval"]);
  const [limitOption, setLimitOption] = useState<string>("5");
  const [includeMutation, setIncludeMutation] = useState<boolean>(false);
  const [starting, setStarting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [jobs, setJobs] = useState<BatchRunSummary[]>([]);
  const [comparison, setComparison] = useState<BatchRunSummary[]>([]);
  const [activeJobId, setActiveJobId] = useState<number | null>(null);
  const [activeJobDetail, setActiveJobDetail] = useState<BatchRunSummary | null>(null);

  const refreshLists = useCallback(async () => {
    try {
      const [allJobs, comp] = await Promise.all([
        apiClient.listBatchJobs(),
        apiClient.getBatchComparison(),
      ]);
      setJobs(allJobs);
      setComparison(comp);
      if (activeJobId === null && allJobs.length > 0) {
        setActiveJobId(allJobs[0].job_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Toplu test verileri alınamadı.");
    }
  }, [activeJobId]);

  useEffect(() => {
    refreshLists();
  }, [refreshLists]);

  useEffect(() => {
    if (activeJobId === null) return;
    let cancelled = false;

    const fetchDetail = async () => {
      try {
        const detail = await apiClient.getBatchJob(activeJobId);
        if (!cancelled) {
          setActiveJobDetail(detail);
          if (detail.status === "completed" || detail.status === "failed") {
            const [allJobs, comp] = await Promise.all([
              apiClient.listBatchJobs(),
              apiClient.getBatchComparison(),
            ]);
            if (!cancelled) {
              setJobs(allJobs);
              setComparison(comp);
            }
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "İş detayı alınamadı.");
        }
      }
    };

    fetchDetail();
    const timer = window.setInterval(() => {
      if (
        activeJobDetail &&
        (activeJobDetail.status === "completed" || activeJobDetail.status === "failed")
      ) {
        return;
      }
      fetchDetail();
    }, 2000);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJobId, activeJobDetail?.status]);

  const toggleDataset = (key: string) => {
    setSelectedDatasets((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  };

  const handleStartBatch = async () => {
    if (selectedDatasets.length === 0) {
      setError("En az bir veri seti seçin.");
      return;
    }
    setError(null);
    setStarting(true);
    try {
      const limitVal = limitOption === "all" ? null : Number(limitOption);
      let lastJobId: number | null = null;
      for (const ds of selectedDatasets) {
        const created = await apiClient.startBatch({
          datasetName: ds,
          limit: limitVal,
          includeMutation,
          maxSteps: 15,
        });
        lastJobId = created.job_id;
      }
      if (lastJobId !== null) {
        setActiveJobId(lastJobId);
      }
      await refreshLists();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Toplu test başlatılamadı.");
    } finally {
      setStarting(false);
    }
  };

  const statusTag = (status: string) => {
    if (status === "completed" || status === "success") return "tag tag-green";
    if (status === "running" || status === "queued" || status === "timeout")
      return "tag tag-amber";
    return "tag tag-red";
  };

  const chartData = comparison.map((c) => ({
    name: c.dataset_name,
    line_cov: c.avg_line_coverage,
    branch_cov: c.avg_branch_coverage,
    comp_rate: c.avg_compilation_rate,
  }));

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        width: "100%",
        overflow: "auto",
        background: "var(--bg-root)",
      }}
    >
      {/* Top Control Strip */}
      <div
        style={{
          background: "var(--bg-panel)",
          borderBottom: "1px solid var(--border)",
          padding: "8px 12px",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 10,
        }}
      >
        <div className="toolbar-group" style={{ flexWrap: "wrap" }}>
          <span className="panel-title" style={{ marginRight: 6 }}>
            Veri Setleri:
          </span>
          {ALL_DATASETS.map((ds) => {
            const checked = selectedDatasets.includes(ds.key);
            return (
              <label
                key={ds.key}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 5,
                  padding: "3px 7px",
                  border: `1px solid ${checked ? "var(--accent)" : "var(--border)"}`,
                  borderRadius: 3,
                  background: checked ? "var(--bg-active)" : "var(--bg-root)",
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggleDataset(ds.key)}
                />
                <span className="mono">{ds.label}</span>
                <span className="role-badge mono">{ds.role}</span>
              </label>
            );
          })}
        </div>

        <div className="toolbar-group">
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span>Örnek Limiti:</span>
            <select
              className="ide-select mono"
              value={limitOption}
              onChange={(e) => setLimitOption(e.target.value)}
            >
              <option value="5">5</option>
              <option value="10">10</option>
              <option value="20">20</option>
              <option value="all">Tümü</option>
            </select>
          </label>

          <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={includeMutation}
              onChange={(e) => setIncludeMutation(e.target.checked)}
            />
            <span>Mutation Score dahil et</span>
          </label>

          <button
            className="btn btn-primary"
            disabled={starting}
            onClick={handleStartBatch}
          >
            <Play size={12} />
            {starting ? "Başlatılıyor..." : "Toplu Testi Başlat"}
          </button>

          <button className="btn btn-icon" title="Yenile" onClick={refreshLists}>
            <RefreshCw size={12} />
          </button>
        </div>
      </div>

      {error && <div className="error-banner mono">{error}</div>}

      {/* Data Leakage Isolation Notice */}
      <div
        style={{
          padding: "6px 12px",
          background: "var(--bg-header)",
          borderBottom: "1px solid var(--border)",
          fontSize: 11,
          color: "var(--text-secondary)",
        }}
      >
        Veri Sızıntısı İzolasyonu:{" "}
        <span className="mono">testgenevallite = reward_tuning</span> |{" "}
        <span className="mono">testgeneval = main_experiment</span> |{" "}
        <span className="mono">humaneval &amp; 67_Phython_Code_Small_DataSet = external_test</span>
      </div>

      {/* 4-Dataset Comparison Panel */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1.4fr 1fr",
          gap: 1,
          background: "var(--border)",
          borderBottom: "1px solid var(--border)",
        }}
      >
        <div className="panel" style={{ minHeight: 220 }}>
          <div className="panel-header">
            <span className="panel-title">4 Veri Seti Karşılaştırma Tablosu (En Güncel Koşular)</span>
          </div>
          <div className="panel-body">
            {comparison.length === 0 ? (
              <div className="empty-state">
                Henüz tamamlanmış toplu test koşusu yok. Yukarıdan veri seti seçip başlatın.
              </div>
            ) : (
              <table className="ide-table">
                <thead>
                  <tr>
                    <th>Veri Seti</th>
                    <th>Deney Rolü</th>
                    <th style={{ textAlign: "right" }}>Örnek</th>
                    <th style={{ textAlign: "right" }}>Line Cov</th>
                    <th style={{ textAlign: "right" }}>Branch Cov</th>
                    <th style={{ textAlign: "right" }}>Ort. Test</th>
                    <th style={{ textAlign: "right" }}>Comp %</th>
                    <th style={{ textAlign: "right" }}>Mut %</th>
                    <th style={{ textAlign: "right" }}>Ort. Süre</th>
                  </tr>
                </thead>
                <tbody>
                  {comparison.map((row) => (
                    <tr key={row.job_id}>
                      <td className="mono">
                        <button
                          type="button"
                          className="link-btn mono"
                          onClick={() => setActiveJobId(row.job_id)}
                        >
                          {row.dataset_name}
                        </button>
                      </td>
                      <td>
                        <span className="role-badge mono">{row.dataset_role}</span>
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {row.success_count}/{row.total_items}
                      </td>
                      <td className="mono" style={{ textAlign: "right", color: "var(--green)" }}>
                        {row.avg_line_coverage.toFixed(1)}%
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {row.avg_branch_coverage.toFixed(1)}%
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {row.avg_test_count.toFixed(2)}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {row.avg_compilation_rate.toFixed(1)}%
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {row.avg_mutation_score !== null
                          ? `${row.avg_mutation_score.toFixed(1)}%`
                          : "—"}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {row.avg_execution_time_ms.toFixed(0)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        <div className="panel" style={{ minHeight: 220 }}>
          <div className="panel-header">
            <span className="panel-title">Veri Seti Bazlı Coverage Karşılaştırması (%)</span>
          </div>
          <div style={{ flex: 1, padding: "8px 10px 4px 0", minHeight: 185 }}>
            {chartData.length === 0 ? (
              <div className="empty-state">Karşılaştırma grafiği için tamamlanmış koşu bekleniyor.</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
                  <XAxis dataKey="name" tick={{ fill: "var(--text-secondary)", fontSize: 10 }} />
                  <YAxis domain={[0, 100]} tick={{ fill: "var(--text-secondary)", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--bg-header)",
                      border: "1px solid var(--border-strong)",
                      borderRadius: 2,
                      fontSize: 11,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="line_cov" name="Line Cov (%)" fill="#2EA043" />
                  <Bar dataKey="branch_cov" name="Branch Cov (%)" fill="#2F81F7" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* Bottom Split: Past Jobs + Live Selected Job Detail */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "0.95fr 1.55fr",
          gap: 1,
          background: "var(--border)",
          flex: 1,
          minHeight: 280,
        }}
      >
        {/* Past Jobs */}
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Geçmiş Toplu Koşular ({jobs.length})</span>
          </div>
          <div className="panel-body">
            {jobs.length === 0 ? (
              <div className="empty-state">Kayıtlı koşu yok.</div>
            ) : (
              <table className="ide-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Veri Seti</th>
                    <th>Durum</th>
                    <th style={{ textAlign: "right" }}>İlerleme</th>
                    <th style={{ textAlign: "right" }}>Line %</th>
                    <th>Dışa Aktar</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((j) => (
                    <tr
                      key={j.job_id}
                      style={{
                        background:
                          activeJobId === j.job_id ? "var(--bg-active)" : undefined,
                      }}
                    >
                      <td className="mono">
                        <button
                          type="button"
                          className="link-btn mono"
                          onClick={() => setActiveJobId(j.job_id)}
                        >
                          #{j.job_id}
                        </button>
                      </td>
                      <td className="mono">{j.dataset_name}</td>
                      <td>
                        <span className={statusTag(j.status)}>{j.status}</span>
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {j.processed_items}/{j.total_items}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {j.avg_line_coverage.toFixed(1)}%
                      </td>
                      <td>
                        <div className="toolbar-group">
                          <a
                            className="btn"
                            style={{ textDecoration: "none", height: 22, padding: "0 6px", fontSize: 11 }}
                            href={apiClient.getBatchExportUrl(j.job_id, "csv")}
                            download
                          >
                            <Download size={10} />
                            CSV
                          </a>
                          <a
                            className="btn"
                            style={{ textDecoration: "none", height: 22, padding: "0 6px", fontSize: 11 }}
                            href={apiClient.getBatchExportUrl(j.job_id, "json")}
                            download
                          >
                            <Download size={10} />
                            JSON
                          </a>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        {/* Live Selected Job Detail */}
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              {activeJobDetail
                ? `Koşu #${activeJobDetail.job_id} — ${activeJobDetail.dataset_name} (${activeJobDetail.dataset_role})`
                : "Canlı Koşu Detayı"}
            </span>
            {activeJobDetail && (
              <div className="toolbar-group mono" style={{ fontSize: 11 }}>
                <span className={statusTag(activeJobDetail.status)}>
                  {activeJobDetail.status}
                </span>
                <span>
                  {activeJobDetail.processed_items}/{activeJobDetail.total_items} (
                  {activeJobDetail.progress_percent.toFixed(0)}%)
                </span>
              </div>
            )}
          </div>

          {activeJobDetail && (
            <div
              style={{
                height: 4,
                width: "100%",
                background: "var(--bg-root)",
                borderBottom: "1px solid var(--border)",
              }}
            >
              <div
                style={{
                  height: "100%",
                  width: `${Math.min(100, activeJobDetail.progress_percent)}%`,
                  background: "var(--accent)",
                  transition: "width 0.2s",
                }}
              />
            </div>
          )}

          <div className="panel-body">
            {!activeJobDetail ? (
              <div className="empty-state">Detay görmek için soldan bir koşu seçin.</div>
            ) : activeJobDetail.items.length === 0 ? (
              <div className="empty-state">Örnekler işleniyor...</div>
            ) : (
              <table className="ide-table">
                <thead>
                  <tr>
                    <th>Örnek ID</th>
                    <th>Fonksiyon</th>
                    <th>Durum</th>
                    <th style={{ textAlign: "right" }}>Line %</th>
                    <th style={{ textAlign: "right" }}>Branch %</th>
                    <th style={{ textAlign: "right" }}>Test</th>
                    <th style={{ textAlign: "right" }}>Comp %</th>
                    <th style={{ textAlign: "right" }}>Mut %</th>
                    <th style={{ textAlign: "right" }}>Süre (ms)</th>
                  </tr>
                </thead>
                <tbody>
                  {activeJobDetail.items.map((it, idx) => (
                    <tr key={`${it.external_id}-${idx}`}>
                      <td className="mono">{it.external_id}</td>
                      <td className="mono">{it.function_name ?? "—"}</td>
                      <td>
                        <span className={statusTag(it.status)}>{it.status}</span>
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {it.line_coverage.toFixed(1)}%
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {it.branch_coverage.toFixed(1)}%
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {it.passed_tests}/{it.test_count}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {it.compilation_rate.toFixed(1)}%
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {it.mutation_score !== null
                          ? `${it.mutation_score.toFixed(1)}%`
                          : "—"}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {it.execution_time_ms.toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
