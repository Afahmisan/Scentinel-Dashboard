import { beforeEach, describe, expect, it } from "vitest";
import { DEFAULT_GUARD, emptyTrack, isLocked, step, trackOf } from "./classify";
const DWELL = DEFAULT_GUARD.dwell_time_ticks;
const ON = { ood: false, active: true };
import { __resetStream, captureV0, GAP_S, ingest, radarVector, ringOf } from "./stream";

const CLASSES = ["netral", "dupa", "rokok", "tissue", "kardus"];

function frame(seq: number, mv: number[], opts: { boot?: string; status?: string; comparison?: unknown } = {}) {
  const st = opts.status ?? "ok";
  const keys = ["mq2_mv", "mq5_mv", "mq7_mv", "mq8_mv"];
  return {
    type: "telemetry", device_id: "dev",
    sample: {
      seq, boot_id: opts.boot ?? "b1", uptime_ms: seq * 1000,
      readings: Object.fromEntries(keys.map((k, i) => [k, mv[i]])),
      quality: Object.fromEntries(keys.map((k) => [k, { status: st }])),
    },
    pump: { reported_state: "on" },
    comparison: opts.comparison ?? null,
  } as Parameters<typeof ingest>[0];
}

beforeEach(() => { __resetStream(); window.localStorage.clear(); });

describe("ring buffer", () => {
  it("stores samples in order and never needs React state", () => {
    for (let i = 0; i < 5; i++) ingest(frame(i, [400 + i, 3000, 1400, 550]), 1_000_000 + i * 1000);
    const { v } = ringOf("dev").series(["mq2_mv"], 5);
    expect(v[0]).toEqual([400, 401, 402, 403, 404]);
  });

  it("inserts a null row on a gap longer than GAP_S, so the line breaks honestly", () => {
    ingest(frame(1, [400, 3000, 1400, 550]), 1_000_000);
    ingest(frame(2, [410, 3000, 1400, 550]), 1_000_000 + (GAP_S + 2) * 1000);
    const { v } = ringOf("dev").series(["mq2_mv"], 3);
    expect(v[0]).toEqual([400, null, 410]);
  });

  it("breaks the line on a reboot even without a time gap", () => {
    ingest(frame(1, [400, 3000, 1400, 550], { boot: "b1" }), 1_000_000);
    ingest(frame(1, [410, 3000, 1400, 550], { boot: "b2" }), 1_001_000);
    expect(ringOf("dev").series(["mq2_mv"], 3).v[0]).toEqual([400, null, 410]);
  });

  it("keeps warming_up readings off the chart", () => {
    ingest(frame(1, [400, 3000, 1400, 550], { status: "warming_up" }), 1_000_000);
    expect(ringOf("dev").series(["mq2_mv"], 1).v[0]).toEqual([null]);
    expect(ringOf("dev").flags("warm", 1)).toEqual([1]);
  });
});

describe("baseline V0", () => {
  it("averages the live window and refuses a half-empty one", () => {
    expect(captureV0("dev", 8)).toBeNull();
    for (let i = 0; i < 8; i++) ingest(frame(i, [400 + i, 3000, 1400, 550]), 1_000_000 + i * 1000);
    const v0 = captureV0("dev", 8)!;
    expect(v0.mv[0]).toBeCloseTo(403.5);
    expect(v0.mv.slice(1)).toEqual([3000, 1400, 550]);
  });
});

describe("radar vector", () => {
  it("is concentration-invariant once the response dwarfs sigma0", () => {
    const v0 = [400, 3000, 1400, 550];
    const a = radarVector([2400, 3500, 2400, 2550], v0)!;
    const b = radarVector([4400, 4000, 3400, 4550], v0)!;   // same shape, twice the response
    a.forEach((x, i) => expect(x).toBeCloseTo(b[i], 1));
  });

  it("stays near zero for clean air instead of amplifying noise", () => {
    const r = radarVector([402, 3003, 1401, 551], [400, 3000, 1400, 550])!;
    expect(Math.max(...r)).toBeLessThan(0.1);
  });
});

describe("verdict smoothing", () => {
  const p = (c: string) => Object.fromEntries(CLASSES.map((k) => [k, k === c ? 0.9 : 0.025]));

  it("holds a verdict only after dwell_time_ticks consistent frames", () => {
    let t = emptyTrack();
    for (let i = 1; i < DWELL; i++) { t = step(t, CLASSES, p("rokok"), ON); expect(t.held).toBeNull(); }
    t = step(t, CLASSES, p("rokok"), ON);
    expect(t.held).toBe("rokok");
    expect(isLocked(t)).toBe(true);
  });

  it("one flicker frame does not change the held verdict", () => {
    let t = emptyTrack();
    for (let i = 0; i < DWELL; i++) t = step(t, CLASSES, p("rokok"), ON);
    t = step(t, CLASSES, p("dupa"), ON);
    expect(t.held).toBe("rokok");
  });

  it("reports ambiguous when no class is confident", () => {
    const flat = { netral: 0.05, dupa: 0.42, rokok: 0.38, tissue: 0.1, kardus: 0.05 };
    expect(step(emptyTrack(), CLASSES, flat, ON).cand).toBe("__ambiguous");
  });

  it("OOD overrides any class", () => {
    expect(step(emptyTrack(), CLASSES, p("dupa"), { ood: true, active: true }).cand).toBe("__ood");
  });

  it("below the activity gate the read-out is clean air, not a class", () => {
    let t = emptyTrack();
    for (let i = 0; i < DWELL; i++) t = step(t, CLASSES, p("kardus"), { ood: false, active: false });
    expect(t.held).toBe("__clean");
    expect(t.ema).toBeNull();
  });

  it("is advanced by the stream once per frame from the XGBoost block", () => {
    const cmp = { status: "ready", window: 10, bundle: "x",
      models: { xgboost: { proba: p("tissue"), label: "tissue", ms: 1 } },
      ood: { distance: 1, threshold: 8, nearest: "tissue", is_ood: false },
      activity: { l2_mv: 2000, gate_mv: 350, active: true } };
    for (let i = 0; i < DWELL; i++) ingest(frame(i, [400, 3000, 1400, 550], { comparison: cmp }), 1_000_000 + i * 1000);
    expect(trackOf("dev")?.held).toBe("tissue");
  });
});
