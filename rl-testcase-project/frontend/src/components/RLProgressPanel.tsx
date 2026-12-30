import React from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RLGenerationResponse } from "../types/api";

interface RLProgressPanelProps {
  rlResult: RLGenerationResponse | null;
}

export const RLProgressPanel: React.FC<RLProgressPanelProps> = ({ rlResult }) => {
  if (!rlResult) {
    return (
      <div className="empty-state">
        PPO ajanının adım adım aksiyonlarını ve coverage artışını görmek için{" "}
        <strong>RL ile Test Üret</strong> butonuna basın.
      </div>
    );
  }

  if (!rlResult.valid) {
    return (
      <div className="error-banner mono">
        {rlResult.error || "RL test üretimi başarısız."}
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", overflow: "auto" }}>
      <div className="kpi-strip">
        <div className="kpi-cell">
          <span className="kpi-label">Line Coverage</span>
          <span className="kpi-value mono">{rlResult.line_coverage.toFixed(1)}%</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">Branch Coverage</span>
          <span className="kpi-value mono">{rlResult.branch_coverage.toFixed(1)}%</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">Üretilen Test</span>
          <span className="kpi-value mono">
            {rlResult.passed_tests}/{rlResult.total_tests}
          </span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">Derlenme Oranı</span>
          <span className="kpi-value mono">{rlResult.compilation_rate.toFixed(1)}%</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">Süre</span>
          <span className="kpi-value mono">{rlResult.execution_time_ms.toFixed(1)} ms</span>
        </div>
      </div>

      {rlResult.step_history.length > 0 && (
        <div
          style={{
            height: 190,
            padding: "8px 10px 4px 0",
            borderBottom: "1px solid var(--border)",
          }}
        >
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rlResult.step_history}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
              <XAxis
                dataKey="step"
                tick={{ fill: "var(--text-secondary)", fontSize: 10 }}
              />
              <YAxis
                domain={[0, 100]}
                tick={{ fill: "var(--text-secondary)", fontSize: 10 }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "var(--bg-header)",
                  border: "1px solid var(--border-strong)",
                  borderRadius: 2,
                  fontSize: 11,
                }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line
                type="stepAfter"
                dataKey="cumulative_line_coverage"
                name="Line Cov (%)"
                stroke="#2EA043"
                strokeWidth={2}
                dot={{ r: 2 }}
              />
              <Line
                type="stepAfter"
                dataKey="cumulative_branch_coverage"
                name="Branch Cov (%)"
                stroke="#2F81F7"
                strokeWidth={1.5}
                dot={{ r: 2 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      <table className="ide-table">
        <thead>
          <tr>
            <th>Adım</th>
            <th>Aksiyon</th>
            <th>Girdi</th>
            <th style={{ textAlign: "right" }}>+Satır</th>
            <th style={{ textAlign: "right" }}>+Dal</th>
            <th style={{ textAlign: "right" }}>Line %</th>
            <th style={{ textAlign: "right" }}>Ödül</th>
          </tr>
        </thead>
        <tbody>
          {rlResult.step_history.map((s) => (
            <tr key={s.step}>
              <td className="mono">{s.step}</td>
              <td className="mono">
                [{s.action}] {s.action_name}
              </td>
              <td
                className="mono"
                style={{
                  maxWidth: 160,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
                title={s.args_repr}
              >
                {s.args_repr}
              </td>
              <td className="mono" style={{ textAlign: "right" }}>
                {s.new_lines > 0 ? (
                  <span style={{ color: "var(--green)", fontWeight: 600 }}>
                    +{s.new_lines}
                  </span>
                ) : (
                  "0"
                )}
              </td>
              <td className="mono" style={{ textAlign: "right" }}>
                {s.new_arcs > 0 ? `+${s.new_arcs}` : "0"}
              </td>
              <td className="mono" style={{ textAlign: "right" }}>
                {s.cumulative_line_coverage.toFixed(1)}%
              </td>
              <td className="mono" style={{ textAlign: "right" }}>
                {s.reward.toFixed(2)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
