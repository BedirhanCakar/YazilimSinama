import React from "react";
import type { CodeMetricsResponse, CodePredictionResponse } from "../types/api";

interface MetricsPredictPanelProps {
  metrics: CodeMetricsResponse | null;
  prediction: CodePredictionResponse | null;
}

export const MetricsPredictPanel: React.FC<MetricsPredictPanelProps> = ({
  metrics,
  prediction,
}) => {
  if (!metrics && !prediction) {
    return (
      <div className="empty-state">
        14 Radon metriğini ve optimum test / hata tahminini hesaplamak için{" "}
        <strong>Analiz Et</strong> butonuna basın.
      </div>
    );
  }

  if (metrics && !metrics.valid) {
    return (
      <div className="error-banner mono">
        {metrics.error || "Metrik analizi başarısız."}
      </div>
    );
  }

  const metricRows: Array<[string, string | number, string]> = metrics
    ? [
        ["LOC (Toplam Satır)", metrics.loc, "Ham Metrik"],
        ["LLOC (Mantıksal Satır)", metrics.lloc, "Ham Metrik"],
        ["SLOC (Kaynak Satır)", metrics.sloc, "Ham Metrik"],
        ["Yorumlar (Comments)", metrics.comments, "Ham Metrik"],
        ["Çoklu (Multi-line)", metrics.multi, "Ham Metrik"],
        ["Boş (Blank)", metrics.blank, "Ham Metrik"],
        ["Halstead Zorluk (Difficulty)", metrics.halstead_difficulty, "Halstead"],
        ["Halstead Çaba (Effort)", metrics.halstead_effort, "Halstead"],
        ["Halstead Uzunluk (Length)", metrics.halstead_length, "Halstead"],
        ["Halstead Zaman (Time)", metrics.halstead_time, "Halstead"],
        ["Halstead Kelime Haznesi (Vocabulary)", metrics.halstead_vocabulary, "Halstead"],
        ["Halstead Hacim (Volume)", metrics.halstead_volume, "Halstead"],
        ["Çevrimsel Karmaşıklık (CC)", metrics.cyclomatic_complexity, "Karmaşıklık"],
        ["Sürdürülebilirlik İndeksi (MI)", metrics.maintainability_index, "Bakım"],
      ]
    : [];

  const riskTagClass = (risk: string) => {
    if (risk === "High") return "tag tag-red";
    if (risk === "Medium") return "tag tag-amber";
    return "tag tag-green";
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", overflow: "auto" }}>
      {metrics && (
        <>
          <div className="panel-header" style={{ background: "var(--bg-root)" }}>
            <span className="panel-title">Radon 14 Kod Metriği (US-2)</span>
          </div>
          <table className="ide-table">
            <thead>
              <tr>
                <th>Metrik</th>
                <th>Kategori</th>
                <th style={{ textAlign: "right" }}>Değer</th>
              </tr>
            </thead>
            <tbody>
              {metricRows.map(([label, val, cat]) => (
                <tr key={label}>
                  <td>{label}</td>
                  <td style={{ color: "var(--text-secondary)" }}>{cat}</td>
                  <td className="mono" style={{ textAlign: "right", fontWeight: 600 }}>
                    {val}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {metrics.blocks.length > 0 && (
            <>
              <div
                className="panel-header"
                style={{ background: "var(--bg-root)", borderTop: "1px solid var(--border)" }}
              >
                <span className="panel-title">Fonksiyon Bazlı Karmaşıklık</span>
              </div>
              <table className="ide-table">
                <thead>
                  <tr>
                    <th>Blok</th>
                    <th>Satır</th>
                    <th style={{ textAlign: "right" }}>CC</th>
                    <th style={{ textAlign: "right" }}>Derece</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.blocks.map((b) => (
                    <tr key={`${b.name}-${b.lineno}`}>
                      <td className="mono">{b.name}</td>
                      <td className="mono">L{b.lineno}</td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        {b.complexity}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>
                        <span className="tag tag-neutral">{b.rank}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </>
      )}

      {prediction && prediction.valid && (
        <>
          <div
            className="panel-header"
            style={{ background: "var(--bg-root)", borderTop: "1px solid var(--border)" }}
          >
            <span className="panel-title">Kod Metrikleri Temelli Tahmin (Opsiyonel)</span>
            <span className={riskTagClass(prediction.risk_level)}>
              Risk: {prediction.risk_level}
            </span>
          </div>
          <div className="kpi-strip">
            <div className="kpi-cell">
              <span className="kpi-label">Optimum Test Sayısı</span>
              <span className="kpi-value mono">
                {prediction.estimated_optimum_test_count}
              </span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Tahmini Hata Sayısı</span>
              <span className="kpi-value mono">
                {prediction.estimated_defect_count}
              </span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Halstead B (V/3000)</span>
              <span className="kpi-value mono">
                {prediction.halstead_defect_estimate}
              </span>
            </div>
          </div>
          <div
            style={{
              padding: "6px 8px",
              fontSize: 11,
              color: "var(--text-secondary)",
              borderBottom: "1px solid var(--border)",
            }}
          >
            Model: <span className="mono">{prediction.model_used}</span>
          </div>
          <table className="ide-table">
            <thead>
              <tr>
                <th>Gerekçe Faktörü</th>
                <th style={{ textAlign: "right" }}>Ölçülen Değer</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(prediction.factors).map(([k, v]) => (
                <tr key={k}>
                  <td className="mono">{k}</td>
                  <td className="mono" style={{ textAlign: "right" }}>
                    {String(v)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
};
