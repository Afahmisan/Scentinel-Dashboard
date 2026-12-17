import type {
  ActuatorCommand, ChannelInspectorData, DatasetRow, LiveData, ModelRow, ProfileInspect,
  ResponseTestData, SessionRow,
} from "./types";

// Local dev: "/api/v1" goes through the Vite proxy (see vite.config.ts).
// LAN mode: VITE_API_BASE=http://<host-ip>:8010/api/v1 (see docs/LAN_SETUP.md).
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "/api/v1";
// The session token is injected by the auth provider; the module-level holder
// keeps `req` synchronous and avoids threading a token through every call.
// Local development without Supabase falls back to the backend's dev token.
let sessionToken: string | null = null;
export function setAuthToken(token: string | null) { sessionToken = token; }
export const authToken = () =>
  sessionToken || (import.meta.env.VITE_DEV_TOKEN as string | undefined) || "dev";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json",
               Authorization: `Bearer ${authToken()}`,
               ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (body?.detail) detail = JSON.stringify(body.detail);
    } catch { /* keep the status text */ }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

// Authenticated downloads: an anchor href cannot carry the bearer token, so the
// file is fetched through the same client path as every other API call.
function filename_from_disposition(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(header);
  return match ? decodeURIComponent(match[1]) : fallback;
}

function save_blob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // give the browser a tick to start the save before releasing the object URL
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function download(path: string, fallbackName: string): Promise<void> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { Authorization: `Bearer ${authToken()}` },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    if (res.status === 401) detail = "session expired or not authorised, sign in again";
    else {
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") detail = body.detail;
      } catch { /* keep the status text */ }
    }
    throw new Error(detail);
  }
  const blob = await res.blob();
  save_blob(blob, filename_from_disposition(res.headers.get("content-disposition"), fallbackName));
}

export const api = {
  health: () => req<{ status: string; auth_mode: string; stale_after_s: number }>("/health"),
  config: () => req<{
    profile_id: string; profile_verified: boolean; actuation_enabled: boolean;
    pump_control?: string;
    dht11?: { enabled: boolean; gpio: number | null; source: string };
    actuators?: {
      pump?: { enabled: boolean; gpio: number | null; active_level: string | null; purpose_verified: boolean; source: string };
      alarm?: { enabled: boolean; gpio: number | null; active_level: string | null; purpose_verified: boolean; source: string };
    };
    stale_after_s: number; features: string[];
    sockets?: Record<string, string>;
    sensor_map?: Record<string, { adc_address: number | null; adc_channel: number | null;
      socket?: string | null; reserved?: boolean; source: string }>;
  }>("/config"),
  devices: () => req<{ devices: { device_id: string; samples: number; last_source: string;
    last_seen: string; hardware_profile: string }[] }>("/devices"),

  channels: (id: string) => req<ChannelInspectorData>(`/devices/${id}/channels`),
  live: (id: string) => req<LiveData>(`/devices/${id}/live`),
  profileInspect: () => req<ProfileInspect>("/hardware/profile/inspect"),
  importProfile: (body: unknown) => req<{ accepted: boolean; inspect: ProfileInspect }>(
    "/hardware/profile/import", { method: "POST", body: JSON.stringify(body) }),
  downloadProfile: () => download("/hardware/profile/export", "hardware.profile.json"),

  startResponseTest: (device: string, sensor: string, duration_s: number, baseline_s: number) =>
    req<{ id: number }>(`/devices/${device}/response-tests`, {
      method: "POST",
      body: JSON.stringify({ sensor, baseline_ms: baseline_s * 1000, duration_ms: duration_s * 1000 }),
    }),
  responseTest: (id: number) => req<ResponseTestData>(`/response-tests/${id}`),
  downloadResponseCsv: (id: number) => download(`/response-tests/${id}/csv`,
                                                 `response_test_${id}.csv`),

  sessions: () => req<{ sessions: SessionRow[] }>("/collection/sessions"),
  startSession: (body: { device_id: string; label: string; phase: string; operator?: string; notes?: string }) =>
    req<{ id: number; pump_command?: ActuatorCommand }>("/collection/sessions", { method: "POST", body: JSON.stringify(body) }),
  stopSession: (id: number) => req<{ id: number; samples: number; pump_command?: ActuatorCommand }>(
    `/collection/sessions/${id}/stop`, { method: "POST" }),

  datasets: () => req<{ datasets: DatasetRow[] }>("/datasets"),
  downloadDatasetCsv: (id: number) => download(`/datasets/${id}/csv`,
                                               `dataset_session_${id}.csv`),

  models: () => req<{ models: ModelRow[] }>("/models"),
  train: (session_ids: number[], name: string, acknowledge_synthetic: boolean) =>
    req<{ model_id: number; metrics: ModelRow["metrics"] }>("/training/jobs", {
      method: "POST",
      body: JSON.stringify({ session_ids, name, acknowledge_synthetic }),
    }),
  ackAlarm: (id: string, note: string) => req<{ acknowledged: boolean; state: string }>(
    `/devices/${id}/alarm/ack`, { method: "POST", body: JSON.stringify({ note }) }),
  alarmPolicy: () => req<{
    version: number; name: string; class_map: Record<string, string>;
    defaults: Record<string, unknown>;
  }>("/alarm/policy"),
  alarmState: (id: string) => req<LiveData["alarm"]>(`/devices/${id}/alarm`),
  alarmEvents: (id: string) => req<{ events: { id: number; at: string; kind: string;
    from: string; to: string; label: string | null; policy_version: number;
    detail: { reason?: string; by?: string; note?: string } }[] }>(`/devices/${id}/alarm/events`),
  events: () => req<{ events: { id: number; device_id: string; at: string;
    kind: string; detail: unknown }[] }>("/events"),

  activate: (id: number) => req<{ id: number; active: boolean }>(`/models/${id}/activate`, { method: "POST" }),
  deactivate: (id: number) => req<{ id: number; active: boolean }>(`/models/${id}/deactivate`, { method: "POST" }),
};

export function wsUrl(): string {
  const explicit = import.meta.env.VITE_WS_URL as string | undefined;
  if (explicit) return explicit;
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  if (BASE.startsWith("http")) {
    return `${BASE.replace(/^http/, proto).replace(/\/api\/v1$/, "")}/api/v1/ws`;
  }
  return `${proto}://${window.location.host}/api/v1/ws`;
}
