import React, { useMemo, useState } from "react";
import { Database, FileCode, Plus, RefreshCw, Search } from "lucide-react";
import type { DatasetItem, DatasetSummary } from "../types/api";

interface DatasetExplorerProps {
  datasets: DatasetSummary[];
  selectedDataset: string;
  samples: DatasetItem[];
  selectedSampleId: string | null;
  offset: number;
  pageSize: number;
  loadingSamples: boolean;
  onSelectDataset: (name: string) => void;
  onSelectSample: (item: DatasetItem) => void;
  onChangeOffset: (nextOffset: number) => void;
  onNewCustomCode: () => void;
  onRefreshDatasets: () => void;
}

const ROLE_LABELS: Record<string, string> = {
  reward_tuning: "reward_tuning",
  rl_training: "main_experiment",
  main_experiment: "main_experiment",
  external_test: "external_test",
};

export const DatasetExplorer: React.FC<DatasetExplorerProps> = ({
  datasets,
  selectedDataset,
  samples,
  selectedSampleId,
  offset,
  pageSize,
  loadingSamples,
  onSelectDataset,
  onSelectSample,
  onChangeOffset,
  onNewCustomCode,
  onRefreshDatasets,
}) => {
  const [searchQuery, setSearchQuery] = useState("");

  const filteredSamples = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return samples;
    return samples.filter(
      (s) =>
        s.item_id.toLowerCase().includes(q) ||
        (s.entry_point ?? "").toLowerCase().includes(q)
    );
  }, [samples, searchQuery]);

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-title">
          <Database size={13} />
          Veri Seti Gezgini
        </span>
        <div className="toolbar-group">
          <button
            className="btn btn-icon"
            title="Veri setlerini yenile"
            onClick={onRefreshDatasets}
          >
            <RefreshCw size={12} />
          </button>
          <button
            className="btn"
            title="Yeni / Özel Python Kodu"
            onClick={onNewCustomCode}
          >
            <Plus size={12} />
            Özel Kod
          </button>
        </div>
      </div>

      <div className="explorer-section">
        {datasets.length === 0 ? (
          <div className="empty-state">Veri setleri yükleniyor...</div>
        ) : (
          datasets.map((ds) => {
            const isActive = ds.name === selectedDataset;
            return (
              <button
                type="button"
                key={ds.name}
                className={`dataset-row ${isActive ? "active" : ""}`}
                onClick={() => onSelectDataset(ds.name)}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 4,
                    width: "100%",
                  }}
                >
                  <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>
                    {ds.name}
                  </span>
                  <span className="role-badge mono">
                    {ROLE_LABELS[ds.role] ?? ds.role}
                  </span>
                </div>
                <div
                  className="mono"
                  style={{
                    fontSize: 11,
                    color: "var(--text-secondary)",
                    display: "flex",
                    justifyContent: "space-between",
                    width: "100%",
                  }}
                >
                  <span>
                    {ds.total_items !== null ? `${ds.total_items} kayıt` : "stream"}
                  </span>
                  <span>{ds.file_size_mb.toFixed(2)} MB</span>
                </div>
              </button>
            );
          })
        )}
      </div>

      <div
        className="explorer-section"
        style={{ display: "flex", alignItems: "center", gap: 6 }}
      >
        <Search size={13} color="var(--text-secondary)" />
        <input
          className="ide-input"
          style={{ flex: 1, minWidth: 0 }}
          placeholder="Örnek ID veya fonksiyon ara..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
        />
      </div>

      <div className="panel-body">
        {loadingSamples ? (
          <div className="empty-state">Örnekler okunuyor...</div>
        ) : filteredSamples.length === 0 ? (
          <div className="empty-state">Kayıt bulunamadı.</div>
        ) : (
          filteredSamples.map((item) => {
            const isSelected = selectedSampleId === item.item_id;
            return (
              <button
                type="button"
                key={item.item_id}
                className={`sample-row ${isSelected ? "active" : ""}`}
                onClick={() => onSelectSample(item)}
              >
                <div style={{ minWidth: 0 }}>
                  <div
                    className="mono"
                    style={{
                      fontSize: 11,
                      fontWeight: 600,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    <FileCode
                      size={11}
                      style={{ marginRight: 4, verticalAlign: "middle" }}
                    />
                    {item.item_id}
                  </div>
                  {item.entry_point && (
                    <div
                      className="mono"
                      style={{
                        fontSize: 11,
                        color: "var(--text-secondary)",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {item.entry_point}
                    </div>
                  )}
                </div>
                {item.reference_test && (
                  <span className="tag tag-neutral mono">test</span>
                )}
              </button>
            );
          })
        )}
      </div>

      <div
        className="panel-header"
        style={{
          borderTop: "1px solid var(--border)",
          borderBottom: "none",
          justifyContent: "space-between",
        }}
      >
        <button
          className="btn"
          disabled={offset === 0 || loadingSamples}
          onClick={() => onChangeOffset(Math.max(0, offset - pageSize))}
        >
          Önceki
        </button>
        <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
          {offset + 1} - {offset + samples.length}
        </span>
        <button
          className="btn"
          disabled={samples.length < pageSize || loadingSamples}
          onClick={() => onChangeOffset(offset + pageSize)}
        >
          Sonraki
        </button>
      </div>
    </div>
  );
};
