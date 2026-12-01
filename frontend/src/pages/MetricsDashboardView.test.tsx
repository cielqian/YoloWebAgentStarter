// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi, beforeAll } from "vitest";
beforeAll(() => {
  if (!window.matchMedia) {
    Object.defineProperty(window, 'matchMedia', {
      writable: true,
      value: (query: string) => ({ matches: false, media: query, onchange: null, addListener: () => undefined, removeListener: () => undefined, addEventListener: () => undefined, removeEventListener: () => undefined, dispatchEvent: () => false }),
    });
  }
  if (!window.getComputedStyle.toString().includes('not-implemented')) {
    const orig = window.getComputedStyle.bind(window);
    (window as unknown as { getComputedStyle: typeof window.getComputedStyle }).getComputedStyle = (elt: Element, pseudoElt?: string | null) => {
      if (pseudoElt) return orig(elt) as CSSStyleDeclaration;
      return orig(elt) as CSSStyleDeclaration;
    };
  }
  if (!window.ResizeObserver) {
    class ResizeObserverMock { observe() {} unobserve() {} disconnect() {} }
    (window as unknown as { ResizeObserver: object }).ResizeObserver = ResizeObserverMock;
  }
});

import { MetricsDashboardView } from "./MetricsDashboardView";

const row = {
  service_id: "asvc-1",
  service_name: "人员倒地检测",
  model_name: "",
  model_version: "",
  test_dataset_id: "tds-1",
  test_dataset_name: "test1",
  test_dataset_version: "v1",
  task_type: "detect",
  task_status: "completed",
  record_id: "arec-1",
  params: { confidence: 0.99, iou: 0.5 },
  map50: 1.0,
  map50_95: 0.62,
  precision: 0,
  recall: 0,
  f1: 0,
  accuracy: 0,
  mae: null,
  p95_latency_ms: 210.5,
  runs: 3,
  created_at: "2026-12-01T10:00:00Z",
};

const apiMocks = vi.hoisted(() => ({ getMetricsDashboard: vi.fn() }));
vi.mock("../api/client", () => ({ api: apiMocks, apiUrl: (path: string) => path }));

let container: HTMLElement | null = null;
let root: Root | null = null;

beforeEach(() => {
  vi.clearAllMocks();
  apiMocks.getMetricsDashboard.mockResolvedValue([row]);
});

afterEach(async () => {
  if (root) await act(async () => { root?.unmount(); });
  container?.remove();
  container = null;
  root = null;
});

function render(onOpenRecord: (recordId: string) => void = vi.fn()) {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => { root!.render(<MetricsDashboardView onOpenRecord={onOpenRecord} />); });
  return onOpenRecord;
}

describe("MetricsDashboardView 算法指标看板", () => {
  it("渲染各组合的最新指标行", async () => {
    render();
    await act(async () => {});
    expect(apiMocks.getMetricsDashboard).toHaveBeenCalledWith("", "");
    expect(document.body.textContent).toContain("人员倒地检测");
    expect(document.body.textContent).toContain("test1");
    expect(document.body.textContent).toContain("共 1 个组合");
    expect(document.body.textContent).toContain("测试 3 次");
  });

  it("详情回调携带记录 id", async () => {
    const onOpenRecord = render();
    await act(async () => {});
    const detail = Array.from(document.body.querySelectorAll("button")).find((item) => (item.textContent ?? "").includes("详情"));
    expect(detail).toBeTruthy();
    act(() => { detail!.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    expect(onOpenRecord).toHaveBeenCalledWith("arec-1");
  });
});
