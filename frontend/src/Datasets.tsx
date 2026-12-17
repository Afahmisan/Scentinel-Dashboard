import { useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import type { DatasetRow } from "./types";
import { Empty, PageHeader, Panel, Pill } from "./ui";
import { Icon } from "./Icon";
import { SkeletonRows, SlowNote, useSlow } from "./loading";

function eligibility(r: DatasetRow): { text: string; tone: "ok" | "warn" | "bad" | "neut" | "cyan" } {
  if (r.status === "open") return { text: "recording", tone: "cyan" };
  if (r.excluded_reason) return { text: "excluded", tone: "bad" };
  if (r.samples === 0) return { text: "empty", tone: "neut" };
  if (r.sources.length === 1 && r.sources[0] === "synthetic") return { text: "pipeline testing only", tone: "warn" };
  if (r.sources.includes("physical")) return { text: "training eligible", tone: "ok" };
  return { text: "review source", tone: "warn" };
}

export function Datasets({ selected, onToggle, onNavigate }: {
  selected: number[];
  onToggle: (id: number) => void;
  onNavigate?: (v: "collection" | "training") => void;
}) {
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const [syntheticNote, setSyntheticNote] = useState<string | null>(null);
  const { data, error } = usePoll(() => api.datasets(), 3000);
  const slow = useSlow(2500);

  const downloadCsv = async (id: number) => {
    try { setDownloadError(null); await api.downloadDatasetCsv(id); }
    catch (e) { setDownloadError(e instanceof Error ? e.message : "download failed"); }
  };

  if (error) {
    return (
      <section className="page page--wide">
        <PageHeader title="Datasets" right={<Pill tone="bad">unavailable</Pill>} />
        <div className="empty">
          <b>Dataset library unavailable</b>
          {error}
        </div>
      </section>
    );
  }

  if (!data) {
    return (
      <section className="page page--wide" aria-busy="true">
        <div className="page-head">
          <div className="page-head-main">
            <h2>Datasets</h2>
            <p className="sub">Fetching recorded sessions, sample counts and source mix.</p>
          </div>
          <span className="sk-status" role="status"><span className="sk-pulse" aria-hidden="true" />Loading library</span>
        </div>
        <Panel><SkeletonRows n={5} cols={4} /></Panel>
        {slow && <SlowNote>Still loading. The library may be large or the backend busy.</SlowNote>}
      </section>
    );
  }

  const rows: DatasetRow[] = data.datasets;

  const toggle = (r: DatasetRow) => {
    onToggle(r.session_id);
    if (r.sources.length === 1 && r.sources[0] === "synthetic") {
      setSyntheticNote("Synthetic sessions train the pipeline only. They are marked as software validation and never reported as physical performance.");
    } else {
      setSyntheticNote(null);
    }
  };

  return (
    <section className="page page--wide">
      <PageHeader
        title="Datasets"
        right={
          <div className="inline">
            {selected.length > 0
              ? <Pill tone="purple">{selected.length} selected</Pill>
              : <span className="dim small">nothing selected</span>}
            {onNavigate && selected.length >= 2 && (
              <button onClick={() => onNavigate("training")}>Open SVM Training</button>
            )}
          </div>
        }
      />

      {downloadError && <p className="banner bad" role="alert">{downloadError}</p>}
      {syntheticNote && <p className="banner warn" role="note">{syntheticNote}</p>}

      <Panel title="Recorded sessions"
             right={<span className="dim small">{rows.length} session{rows.length === 1 ? "" : "s"}</span>}>
        {rows.length === 0 ? (
          <Empty title="No sessions recorded yet"
                 action={onNavigate && <button onClick={() => onNavigate("collection")}>Open Data Collection</button>}>
            A session appears here once a recording has been started and stopped.
          </Empty>
        ) : (
          <div className="dataset-list">
            {rows.map((r) => {
              const isSelected = selected.includes(r.session_id);
              const e = eligibility(r);
              return (
                <div className={`dataset-row${isSelected ? " selected" : ""}`} key={r.session_id}>
                  <input type="checkbox" checked={isSelected} disabled={r.status !== "closed"}
                         onChange={() => toggle(r)} aria-label={`select session ${r.session_id}`} />
                  <div>
                    <div className="ds-label">
                      {r.label} <span className="dim small">/ {r.phase}</span>
                    </div>
                    <div className="ds-meta">
                      #{r.session_id} / {r.samples} samples / {r.labelled} labelled / {r.hardware_profile}
                    </div>
                  </div>
                  <div>
                    <Pill tone={e.tone}>{e.text}</Pill>
                    {r.excluded_reason && <div className="ds-meta">{r.excluded_reason}</div>}
                  </div>
                  <div className="ds-actions">
                    <Pill tone={r.sources.includes("physical") ? "ok" : "cyan"}>
                      {r.sources.join(" + ") || "no samples"}
                    </Pill>
                    <button onClick={() => downloadCsv(r.session_id)} aria-label={`download session ${r.session_id} as CSV`}>
                      <Icon name="datasets" size={14} /> CSV
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Panel>
    </section>
  );
}

export function useDatasetSelection() {
  const [selected, setSelected] = useState<number[]>([]);
  const toggle = (id: number) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  return { selected, toggle, clear: () => setSelected([]) };
}
