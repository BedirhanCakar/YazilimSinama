import React, { useEffect, useRef } from "react";
import cytoscape, { type Core } from "cytoscape";
import dagre from "cytoscape-dagre";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import type { GraphAnalysisResponse } from "../types/api";

cytoscape.use(dagre);

interface CallGraphPanelProps {
  graph: GraphAnalysisResponse | null;
  theme: "dark" | "light";
  onNodeClickLine: (lineno: number) => void;
}

export const CallGraphPanel: React.FC<CallGraphPanelProps> = ({
  graph,
  theme,
  onNodeClickLine,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    if (!containerRef.current || !graph || !graph.valid) {
      if (cyRef.current) {
        cyRef.current.destroy();
        cyRef.current = null;
      }
      return;
    }

    const isDark = theme === "dark";
    const bgNode = isDark ? "#1C2128" : "#FFFFFF";
    const borderNode = isDark ? "#30363D" : "#B6C0CA";
    const textNode = isDark ? "#E6EDF3" : "#1F2328";
    const accent = isDark ? "#2F81F7" : "#0969DA";
    const edgeColor = isDark ? "#6E7681" : "#57606A";

    const elements = [
      ...graph.nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.lineno ? `${n.label} (L${n.lineno})` : n.label,
          nodeType: n.node_type,
          lineno: n.lineno ?? 0,
        },
      })),
      ...graph.edges.map((e, idx) => ({
        data: {
          id: `e_${idx}_${e.source}_${e.target}`,
          source: e.source,
          target: e.target,
          label: e.edge_type,
          edgeType: e.edge_type,
        },
      })),
    ];

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: "node",
          style: {
            shape: "round-rectangle",
            "background-color": bgNode,
            "border-width": 1,
            "border-color": borderNode,
            label: "data(label)",
            color: textNode,
            "font-family": "JetBrains Mono, Consolas, monospace",
            "font-size": 10,
            "text-valign": "center",
            "text-halign": "center",
            width: "label",
            height: 26,
            padding: "8px",
          },
        },
        {
          selector: 'node[nodeType = "function"], node[nodeType = "method"]',
          style: {
            "border-color": accent,
            "border-width": 1.5,
          },
        },
        {
          selector: 'node[nodeType = "external_call"]',
          style: {
            "border-style": "dashed",
            color: isDark ? "#8B949E" : "#57606A",
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.2,
            "line-color": edgeColor,
            "target-arrow-color": edgeColor,
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            label: "data(label)",
            "font-size": 9,
            color: isDark ? "#8B949E" : "#57606A",
            "text-background-color": isDark ? "#161B22" : "#FFFFFF",
            "text-background-opacity": 1,
            "text-background-padding": "2px",
          },
        },
        {
          selector: 'edge[edgeType = "calls"]',
          style: {
            "line-color": accent,
            "target-arrow-color": accent,
          },
        },
      ],
      layout: {
        name: "dagre",
        rankDir: "TB",
        nodeSep: 35,
        rankSep: 45,
        padding: 16,
      } as cytoscape.LayoutOptions,
    });

    cy.on("tap", "node", (evt) => {
      const ln = Number(evt.target.data("lineno") || 0);
      if (ln > 0) onNodeClickLine(ln);
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [graph, theme, onNodeClickLine]);

  if (!graph) {
    return (
      <div className="empty-state">
        Call Graph oluşturmak için üst araç çubuğundan <strong>Analiz Et</strong> butonuna basın.
      </div>
    );
  }

  if (!graph.valid) {
    return (
      <div className="error-banner mono">
        {graph.error || "Graph analizi başarısız."}
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
      <div
        className="panel-header"
        style={{ background: "var(--bg-root)", justifyContent: "space-between" }}
      >
        <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
          Düğüm: {graph.node_count} | Kenar: {graph.edge_count} (satıra gitmek için düğüme tıklayın)
        </span>
        <div className="toolbar-group">
          <button
            className="btn btn-icon"
            title="Yakınlaştır"
            onClick={() => {
              const cy = cyRef.current;
              if (cy) cy.zoom(cy.zoom() * 1.2);
            }}
          >
            <ZoomIn size={12} />
          </button>
          <button
            className="btn btn-icon"
            title="Uzaklaştır"
            onClick={() => {
              const cy = cyRef.current;
              if (cy) cy.zoom(cy.zoom() * 0.8);
            }}
          >
            <ZoomOut size={12} />
          </button>
          <button
            className="btn btn-icon"
            title="Sığdır"
            onClick={() => cyRef.current?.fit(undefined, 18)}
          >
            <Maximize2 size={12} />
          </button>
        </div>
      </div>
      <div
        ref={containerRef}
        style={{ flex: 1, minHeight: 200, width: "100%", background: "var(--bg-panel)" }}
      />
    </div>
  );
};
