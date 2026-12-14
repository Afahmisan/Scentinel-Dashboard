import { act, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ChannelInspector } from "./ChannelInspector";
import type { ChannelInspectorData } from "./types";

function fixture(overrides: Partial<ChannelInspectorData> = {}): ChannelInspectorData {
  const channels = [
    ["adc1", 0x48, "a0", 0, "mq2", "reference_derived", 6638, 1245, "ok"],
    ["adc1", 0x48, "a1", 1, "mq7", "proposed", 2267, 425, "ok"],
    ["adc1", 0x48, "a2", 2, "mq8", "reference_derived", 2912, 546, "ok"],
    ["adc1", 0x48, "a3", 3, "mq5", "reference_derived", 4597, 862, "ok"],
    ["adc2", 0x49, "a0", 0, null, "unconfigured", 0, null, "unverified"],
    ["adc2", 0x49, "a1", 1, null, "unconfigured", 0, null, "unverified"],
    ["adc2", 0x49, "a2", 2, null, "unconfigured", 42, null, "unverified"],
    ["adc2", 0x49, "a3", 3, null, "unconfigured", 0, null, "unverified"],
  ].map(([adc, address, channel, channel_index, sensor, sensor_source, raw, mv, status]) => ({
    adc: adc as string,
    address: address as number,
    address_hex: `0x${(address as number).toString(16).toUpperCase()}`,
    channel: channel as string,
    channel_index: channel_index as number,
    sensor: sensor as string | null,
    sensor_source: sensor_source as ChannelInspectorData["channels"][number]["sensor_source"],
    mapped: sensor !== null,
    raw: raw as number | null,
    mv: mv as number | null,
    status: status as ChannelInspectorData["channels"][number]["status"],
    age_ms: 0,
    sample_age_s: 0.1,
    stale: false,
  }));

  return {
    device_id: "scentinel-sim",
    profile_id: "enose-v1-ref",
    verified: false,
    adc: {
      model: "ads1115", gain: "twothirds", fsr_mv: 6144, data_rate_sps: 860,
      averaging: 4, vdd_mv: null, source: "reference_derived",
    },
    devices: [
      { name: "adc1", address: 72, source: "reference_derived" },
      { name: "adc2", address: 73, source: "reference_derived" },
    ],
    mapped_count: 4,
    register_count: 8,
    sample: { source: "synthetic", received_at: "2026-12-09T00:00:00Z", boot_id: "b1", seq: 3, stale: false },
    channels,
    ...overrides,
  };
}

describe("ChannelInspector", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders all eight registers across both ADC addresses", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(fixture()), { status: 200 })));
    render(<ChannelInspector deviceId="scentinel-sim" />);

    await waitFor(() => expect(screen.getByRole("heading", { name: "Diagnostics" })).toBeInTheDocument());
    expect(screen.getByText("4 mapped of 8")).toBeInTheDocument();
    expect(screen.getByTestId("channel-adc1-a0")).toBeInTheDocument();
    expect(screen.getByTestId("channel-adc2-a3")).toBeInTheDocument();
    // printed once per register row and once in the block header
    expect(screen.getAllByText("0x48").length).toBeGreaterThan(0);
    expect(screen.getAllByText("0x49").length).toBeGreaterThan(0);
  });

  it("labels the proposed mapping and the synthetic source", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(fixture()), { status: 200 })));
    render(<ChannelInspector deviceId="scentinel-sim" />);

    await waitFor(() => expect(screen.getByText("proposed")).toBeInTheDocument());
    expect(screen.getByRole("note")).toHaveTextContent(/Synthetic data/i);
    expect(screen.getByText(/input limit unknown/i)).toBeInTheDocument();
  });

  it("shows unmapped channels as unmapped, not as failures", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(fixture()), { status: 200 })));
    render(<ChannelInspector deviceId="scentinel-sim" />);

    await waitFor(() => expect(screen.getByTestId("channel-adc2-a0")).toBeInTheDocument());
    const row = screen.getByTestId("channel-adc2-a0");
    expect(row).toHaveClass("unmapped");
    expect(row.textContent).toContain("unmapped");
    expect(row.textContent).toContain("unverified");
  });

  it("shows a structured skeleton, then the slow notice, while the request is pending", () => {
    vi.useFakeTimers();
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<ChannelInspector deviceId="scentinel-sim" />);

    const page = document.querySelector(".page");
    expect(page?.getAttribute("aria-busy")).toBe("true");
    expect(screen.getByRole("status")).toHaveTextContent(/Loading channel map/i);
    expect(document.querySelectorAll(".sk-table").length).toBe(2);
    expect(document.querySelectorAll(".sk-table .sk-row").length).toBe(10);
    expect(screen.getByText(/Fetching ADC status/i)).toBeInTheDocument();
    expect(screen.queryByText(/Still loading/i)).toBeNull();

    act(() => { vi.advanceTimersByTime(2600); });
    expect(screen.getByText(/Still loading/i)).toBeInTheDocument();

    vi.useRealTimers();
  });

  it("surfaces a request failure instead of an empty table", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 404 })));
    render(<ChannelInspector deviceId="missing-device" />);

    await waitFor(() => expect(screen.getByText(/Channel inspector: HTTP 404/i)).toBeInTheDocument());
  });

  it("renders GPIO peripherals for DHT11 (GPIO 2) and pump relay (GPIO 10)", async () => {
    const data = fixture({
      dht11: {
        enabled: true, gpio: 2, source: "physically_verified",
        temperature_c: 27.5, humidity_rh: 62.0,
        temperature_status: "ok", humidity_status: "ok",
        age_ms: 400, stale: false,
      },
      actuators: {
        pump: {
          enabled: true, gpio: 10, driver: "Q3", active_level: "high",
          contacts: "J3 COM/NO", purpose: "pump", purpose_verified: true,
          source: "physically_verified", ready: true, reported_state: "off",
          last_command_id: null, reason: "ready",
        },
        alarm: {
          enabled: false, gpio: null, active_level: null,
          purpose: "buzzer", purpose_verified: false, source: "unconfigured",
        },
      },
    });
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(data), { status: 200 })));
    render(<ChannelInspector deviceId="scentinel-sim" />);

    await waitFor(() => expect(screen.getByTestId("peripheral-dht11")).toBeInTheDocument());
    expect(screen.getByTestId("peripheral-dht11").textContent).toContain("GPIO 2");
    expect(screen.getByTestId("peripheral-dht11").textContent).toContain("27.5 °C");
    expect(screen.getByTestId("peripheral-pump").textContent).toContain("GPIO 10 (HIGH)");
  });
});
