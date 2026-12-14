import { useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import { useAuth } from "./auth";
import { ErrorNote, Info, PageHeader, Panel, Pill } from "./ui";
import { Icon } from "./Icon";
import { SkeletonRows, SlowNote, useSlow } from "./loading";

export function ProfilePanel() {
  const { data, error, reload } = usePoll(() => api.profileInspect(), 5000);
  const slow = useSlow(2500);
  const [message, setMessage] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const importFile = async (file: File) => {
    setBusy(true);
    try {
      setImportError(null); setMessage(null);
      const body = JSON.parse(await file.text());
      const r = await api.importProfile(body);
      setMessage(`Imported ${r.inspect.profile_id}`);
      await reload();
    } catch (e) {
      setImportError(e instanceof Error ? e.message : "import failed");
    } finally { setBusy(false); }
  };

  if (error) return <ErrorNote what="Profile" message={error} />;

  return (
    <Panel title="Hardware profile"
           right={data && <Pill tone={data.verified ? "ok" : "warn"}>{data.verified ? "verified" : "unverified"}</Pill>}>
      {!data ? (
        <div aria-busy="true">
          <SkeletonRows n={3} cols={2} />
          {slow && <SlowNote>Still loading the profile.</SlowNote>}
        </div>
      ) : (
        <>
          <div className="inline" style={{ gap: 14, flexWrap: "wrap", marginBottom: 12 }}>
            <span className="mono">{data.profile_id}</span>
            <span className="dim small">schema v{data.schema_version}</span>
            <span className="dim small">{data.cards.mapped_sensors} of {data.cards.registers} registers mapped</span>
          </div>

          <div className="row" style={{ marginTop: 0 }}>
            <button disabled={busy} onClick={async () => {
              try {
                setExportError(null);
                await api.downloadProfile();
              } catch (e) {
                setExportError(e instanceof Error ? e.message : "export failed");
              }
            }}>
              <Icon name="datasets" size={14} /> Export JSON
            </button>
            <label className="button">
              <Icon name="refresh" size={14} /> Import JSON
              <input type="file" accept="application/json" hidden
                     onChange={(e) => e.target.files?.[0] && importFile(e.target.files[0])} />
            </label>
          </div>

          {exportError && <p className="banner bad" role="alert">Export: {exportError}</p>}
          {importError && <p className="banner bad" role="alert">{importError}</p>}
          {message && <p className="banner ok">{message}</p>}

          <div className="grid-2" style={{ marginTop: 14 }}>
            <div>
              <h4>Evidence levels</h4>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Level</th><th>Blocks</th></tr></thead>
                  <tbody>
                    {Object.entries(data.sources).map(([src, blocks]) => (
                      <tr key={src}>
                        <td><span className={`src src-${src}`}>{src}</span></td>
                        <td className="small">{blocks.join(", ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div>
              <h4>Validation</h4>
              {data.warnings.length === 0 ? (
                <p className="dim small">No warnings.</p>
              ) : (
                <details className="inline-note" open>
                  <summary>{data.warnings.length} warning{data.warnings.length === 1 ? "" : "s"}</summary>
                  <ul className="warnings">
                    {data.warnings.map((w) => <li key={w}>{w}</li>)}
                  </ul>
                </details>
              )}
            </div>
          </div>

          <Info label="Why profile state matters">
            A profile can only be marked verified when every block is physically verified. JSON
            import cannot promote a block by itself, and activation refuses a model whose stored
            profile no longer matches this one.
          </Info>
        </>
      )}
    </Panel>
  );
}

export function Settings() {
  const cfg = usePoll(() => api.config(), 15000);
  const slow = useSlow(2500);
  const auth = useAuth();

  return (
    <section className="page page--focus">
      <PageHeader title="Settings" />

      <div className="grid-2">
        <Panel title="Account and session">
          {auth.configured ? (
            <>
              <dl className="kv">
                <dt>User</dt><dd>{auth.email ?? "-"}</dd>
                <dt>Auth mode</dt><dd><Pill tone="cyan">supabase jwt</Pill></dd>
              </dl>
              <div className="row">
                <button onClick={() => void auth.signOut()}>Sign out</button>
              </div>
            </>
          ) : (
            <>
              <p className="dim small" style={{ marginTop: 0 }}>
                Local development: the backend dev token is used, there is no Supabase session.
              </p>
              <Pill tone="warn">no authentication configured</Pill>
            </>
          )}
        </Panel>

        <Panel title="Runtime">
          {cfg.error && <ErrorNote what="Config" message={cfg.error} />}
          {!cfg.data ? (
            <div aria-busy="true">
              <SkeletonRows n={3} cols={2} />
              {slow && <SlowNote>Still loading runtime configuration.</SlowNote>}
            </div>
          ) : (
            <>
              <dl className="kv">
                <dt>Profile</dt><dd className="mono">{cfg.data.profile_id}</dd>
                <dt>Profile state</dt>
                <dd>{cfg.data.profile_verified ? <Pill tone="ok">verified</Pill> : <Pill tone="warn">unverified</Pill>}</dd>
                <dt>Features</dt><dd className="mono small">{cfg.data.features.join(", ")}</dd>
                <dt>DHT11</dt>
                <dd className="mono small">
                  {cfg.data.dht11?.enabled ? `GPIO ${cfg.data.dht11.gpio}` : "disabled"}
                </dd>
                <dt>Sampling pump</dt>
                <dd className="mono small">
                  {cfg.data.actuators?.pump?.enabled
                    ? `GPIO ${cfg.data.actuators.pump.gpio} (${(cfg.data.actuators.pump.active_level ?? "high").toUpperCase()}) · ${cfg.data.pump_control ?? "collection_session"}`
                    : "disabled"}
                </dd>
                <dt>Stale after</dt><dd className="mono">{cfg.data.stale_after_s} s</dd>
                <dt>Alarm actuation</dt>
                <dd>{cfg.data.actuation_enabled ? <Pill tone="bad">enabled</Pill> : <Pill tone="neut">disabled (virtual)</Pill>}</dd>
              </dl>
              <Info label="Ingest and actuation">
                Telemetry ingest is device-key only and does not use the browser session.
                Browser actions need a session. The sampling pump (GPIO 10) runs only during
                active collection recordings; fire-alarm actuation stays disabled everywhere.
              </Info>
            </>
          )}
        </Panel>
      </div>

      <ProfilePanel />
    </section>
  );
}
