import React, { useEffect, useRef } from "react";
import Editor, { type OnMount } from "@monaco-editor/react";
import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import { Code2, FlaskConical } from "lucide-react";

interface CodeEditorSplitProps {
  theme: "dark" | "light";
  sourceCode: string;
  testCode: string;
  activeLabel: string;
  coveredLines: number[];
  missedLines: number[];
  jumpToLine: number | null;
  onSourceChange: (value: string) => void;
  onTestChange: (value: string) => void;
}

export const CodeEditorSplit: React.FC<CodeEditorSplitProps> = ({
  theme,
  sourceCode,
  testCode,
  activeLabel,
  coveredLines,
  missedLines,
  jumpToLine,
  onSourceChange,
  onTestChange,
}) => {
  const sourceEditorRef = useRef<Parameters<OnMount>[0] | null>(null);
  const monacoRef = useRef<Parameters<OnMount>[1] | null>(null);
  const decorationsRef = useRef<string[]>([]);

  const handleSourceMount: OnMount = (editor, monaco) => {
    sourceEditorRef.current = editor;
    monacoRef.current = monaco;
  };

  useEffect(() => {
    const editor = sourceEditorRef.current;
    const monaco = monacoRef.current;
    if (!editor || !monaco) return;

    const newDecorations: Array<{
      range: InstanceType<typeof monaco.Range>;
      options: {
        isWholeLine: boolean;
        className: string;
        linesDecorationsClassName: string;
      };
    }> = [];

    for (const ln of coveredLines) {
      if (ln > 0) {
        newDecorations.push({
          range: new monaco.Range(ln, 1, ln, 1),
          options: {
            isWholeLine: true,
            className: "cov-line-covered",
            linesDecorationsClassName: "cov-gutter-covered",
          },
        });
      }
    }

    for (const ln of missedLines) {
      if (ln > 0) {
        newDecorations.push({
          range: new monaco.Range(ln, 1, ln, 1),
          options: {
            isWholeLine: true,
            className: "cov-line-missed",
            linesDecorationsClassName: "cov-gutter-missed",
          },
        });
      }
    }

    decorationsRef.current = editor.deltaDecorations(
      decorationsRef.current,
      newDecorations
    );
  }, [coveredLines, missedLines, sourceCode]);

  useEffect(() => {
    const editor = sourceEditorRef.current;
    if (!editor || !jumpToLine || jumpToLine <= 0) return;
    editor.revealLineInCenter(jumpToLine);
    editor.setPosition({ lineNumber: jumpToLine, column: 1 });
    editor.focus();
  }, [jumpToLine]);

  const monacoTheme = theme === "dark" ? "vs-dark" : "light";

  return (
    <PanelGroup direction="horizontal" style={{ height: "100%", width: "100%" }}>
      <Panel defaultSize={52} minSize={25}>
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <Code2 size={13} />
              Uygulama Kodu — <span className="mono">{activeLabel}</span>
            </span>
            <div className="toolbar-group mono" style={{ fontSize: 11 }}>
              {coveredLines.length > 0 && (
                <span className="tag tag-green">{coveredLines.length} kapsanan</span>
              )}
              {missedLines.length > 0 && (
                <span className="tag tag-red">{missedLines.length} kaçırılan</span>
              )}
            </div>
          </div>
          <div style={{ flex: 1, minHeight: 0 }}>
            <Editor
              height="100%"
              language="python"
              theme={monacoTheme}
              value={sourceCode}
              onMount={handleSourceMount}
              onChange={(val) => onSourceChange(val ?? "")}
              options={{
                fontFamily: "JetBrains Mono, Consolas, monospace",
                fontSize: 12.5,
                minimap: { enabled: false },
                scrollBeyondLastLine: false,
                lineNumbers: "on",
                glyphMargin: false,
                folding: true,
                automaticLayout: true,
                renderLineHighlight: "line",
                tabSize: 4,
              }}
            />
          </div>
        </div>
      </Panel>

      <PanelResizeHandle className="resize-handle-v" />

      <Panel defaultSize={48} minSize={25}>
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <FlaskConical size={13} />
              Test Kodu (pytest)
            </span>
            <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              test_target.py
            </span>
          </div>
          <div style={{ flex: 1, minHeight: 0 }}>
            <Editor
              height="100%"
              language="python"
              theme={monacoTheme}
              value={testCode}
              onChange={(val) => onTestChange(val ?? "")}
              options={{
                fontFamily: "JetBrains Mono, Consolas, monospace",
                fontSize: 12.5,
                minimap: { enabled: false },
                scrollBeyondLastLine: false,
                lineNumbers: "on",
                glyphMargin: false,
                folding: true,
                automaticLayout: true,
                renderLineHighlight: "line",
                tabSize: 4,
              }}
            />
          </div>
        </div>
      </Panel>
    </PanelGroup>
  );
};
