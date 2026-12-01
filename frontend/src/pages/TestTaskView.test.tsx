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
      return orig(elt);
    };
  }
  if (!window.ResizeObserver) {
    class ResizeObserverMock { observe() {} unobserve() {} disconnect() {} }
    (window as unknown as { ResizeObserver: object }).ResizeObserver = ResizeObserverMock;
  }
});

import { TestTaskView } from "./TestTaskView";

const task = {
  id: "att-1",
  name: "T-2041 · 裂缝回归验证",
  service_id: "asvc-1",
  test_dataset_id: "tds-1",
  status: "running" as const,
  progress: 62.0,
  params: { confidence: 0.25, iou: 0.5, warmup_discard: 3 },
  snapshot: {},
  error_message: null,
  started_at: "2026-11-25T08:00:00Z",
  finished_at: null,
  created_at: "2026-11-25T08:00:00Z",
};

const record = {
  id: "arec-1",
  task_id: "att-1",
  service_id: "asvc-1",
  model_id: "mdl-1",
  model_name: "yolo11n-crack",
  model_version: "v3",
  test_dataset_id: "tds-1",
  test_dataset_name: "塔筒裂缝-测试集",
  test_dataset_version: "v1.2",
  params: { confidence: 0.25, iou: 0.5, warmup_discard: 3 },
  map50: 0.872,
  map50_95: 0.615,
  top1_accuracy: null,
  p95_latency_ms: 28.5,
  created_at: "2026-11-25T08:10:00Z",
};

const apiMocks = vi.hoisted(() => ({
  listTestTasks: vi.fn(),
  listTestRecords: vi.fn(),
  listAlgorithmServices: vi.fn(),
  listTestDatasets: vi.fn(),
  createTestTask: vi.fn(),
  cancelTestTask: vi.fn(),
  rerunTestTask: vi.fn(),
  getTestRecord: vi.fn(),
  getTestRecordImages: vi.fn(),
  getReviewImageDetail: vi.fn(),
  submitReviewMarks: vi.fn(),
  finishReview: vi.fn(),
  compareRecords: vi.fn(),
}));

vi.mock("../api/client", () => ({ api: apiMocks, apiUrl: (path: string) => path }));

let container: HTMLElement | null = null;
let root: Root | null = null;

beforeEach(() => {
  vi.clearAllMocks();
  apiMocks.listTestTasks.mockResolvedValue([task]);
  apiMocks.listTestRecords.mockResolvedValue([record]);
  apiMocks.listAlgorithmServices.mockResolvedValue([
    { id: "asvc-1", name: "crack-detect-v3", status: "running", port: 20011 },
  ]);
  apiMocks.listTestDatasets.mockResolvedValue([
    { id: "tds-1", name: "塔筒裂缝-测试集", image_count: 1280, marked_count: 1024 },
  ]);
  apiMocks.getTestRecord.mockResolvedValue({
    ...record,
    metrics_auto: {
      overall: { precision: 0.914, recall: 0.908, f1: 0.911, tp: 120, fp: 11, fn: 12, image_accuracy: 0.87 },
      map50: 0.872,
      map50_95: 0.615,
      per_class: [{ class: "裂缝", support: 148, map50: 0.872, map50_95: 0.61, precision: 0.921, recall: 0.905, f1: 0.913 }],
      error_samples: { missed: [{ image: "tower_0142.jpg", gt_class: "裂缝" }], false_positive: [], wrong_class: [], low_confidence: [] },
    },
    latency_stats: { mean: 18.2, p50: 17.8, p95: 28.5, max: 41.0, warmup_discarded: 3, samples: 1277 },
    error_message: null,
  });
  apiMocks.getTestRecordImages.mockResolvedValue({ items: [
    { id: "air-1", test_image_id: "timg-0001", status: "ok", http_status: 200, error: null, latency_ms: 18.1, predictions: [{ label: "裂缝", score: 0.92, bbox: [10, 10, 40, 40], polygon: null }], reviewed: false, review_marks: [] },
  ], total: 1, offset: 0 });
});

afterEach(async () => {
  if (root) await act(async () => { root?.unmount(); });
  container?.remove();
  container = null;
  root = null;
});

function render() {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => { root!.render(<TestTaskView />); });
}

const clickByText = (text: string, scope: ParentNode = document.body) => {
  const target = Array.from(scope.querySelectorAll("button")).find((item) => (item.textContent ?? "").replace(/\s+/g, "").includes(text.replace(/\s+/g, "")));
  if (!target) throw new Error(`button "${text}" not found`);
  act(() => { target.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
};

const clickExact = (text: string, scope: ParentNode = document.body) => {
  const target = Array.from(scope.querySelectorAll("button")).find((item) => (item.textContent ?? "").replace(/\s+/g, "") === text.replace(/\s+/g, ""));
  if (!target) throw new Error(`button "${text}" not found`);
  act(() => { target.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
};

const selectOption = async (selectIndex: number, optionText: string) => {
  const selectors = document.body.querySelectorAll(".ant-select");
  const selector = selectors[selectIndex] as HTMLElement | undefined;
  if (!selector) throw new Error(`select #${selectIndex} not found`);
  act(() => { selector.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })); });
  await act(async () => {});
  const option = Array.from(document.body.querySelectorAll(".ant-select-item-option")).find((item) => (item.textContent ?? "").includes(optionText));
  if (!option) throw new Error(`option "${optionText}" not found`);
  act(() => { option.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
  await act(async () => {});
};

describe("TestTaskView 测试任务", () => {
  it("渲染任务列表与进度", async () => {
    render();
    await act(async () => {});
    expect(apiMocks.listTestTasks).toHaveBeenCalled();
    expect(container!.textContent).toContain("裂缝回归验证");
    expect(container!.textContent).toContain("62%");
    expect(container!.textContent).toContain("conf 0.25 · IoU 0.5");
  });

  it("取消运行中的任务", async () => {
    apiMocks.cancelTestTask.mockResolvedValue({ ...task, status: "canceled" });
    render();
    await act(async () => {});
    clickByText("取消", container!);
    await act(async () => {});
    expect(apiMocks.cancelTestTask).toHaveBeenCalledWith("att-1");
  });

  it("记录 tab 展示指标并可打开详情", async () => {
    render();
    await act(async () => {});
    const recordTab = Array.from(container!.querySelectorAll('[role="tab"]')).find((item) => (item.textContent ?? "").includes("记录"));
    expect(recordTab).toBeTruthy();
    act(() => { recordTab!.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    expect(container!.textContent).toContain("yolo11n-crack");
    expect(container!.textContent).toContain("0.872");
    expect(container!.textContent).toContain("28.5 ms");
    clickByText("详情", container!);
    await act(async () => {});
    const text = document.body.textContent ?? "";
    expect(text).toContain("mAP50-95");
    expect(text).toContain("裂缝");
    expect(text).toContain("漏检 1");
    expect(text).toContain("tower_0142.jpg");
  });

  it("创建任务弹窗提交", async () => {
    apiMocks.createTestTask.mockResolvedValue(task);
    render();
    await act(async () => {});
    clickByText("创建测试任务", container!);
    await act(async () => {});
    const nameInput = document.body.querySelector("input[placeholder='例如:裂缝回归验证']") as HTMLInputElement | null;
    expect(nameInput).not.toBeNull();
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    await act(async () => {
      setter.call(nameInput!, "新回归");
      nameInput!.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await selectOption(0, "crack-detect-v3");
    await selectOption(1, "塔筒裂缝-测试集");
    clickByText("创建并运行", document.body);
    await act(async () => {});
    expect(apiMocks.createTestTask).toHaveBeenCalledWith(expect.objectContaining({ name: "新回归", confidence: 0.25, iou: 0.5, warmup_discard: 3 }));
  });

  it("详情抽屉:复核入口与口径切换", async () => {
    render();
    await act(async () => {});
    const recordTab = Array.from(container!.querySelectorAll('[role="tab"]')).find((item) => (item.textContent ?? "").includes("记录"));
    act(() => { recordTab!.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    clickByText("详情", container!);
    await act(async () => {});
    const text = document.body.textContent ?? "";
    expect(text).toContain("完成复核");
    expect(text).toContain("自动口径");
    expect(text).toContain("复核口径(未复核)");

    apiMocks.getReviewImageDetail.mockResolvedValue({
      id: "air-1", test_image_id: "timg-0001", image_url: "/api/algorithm-test/images/timg-0001/file",
      width: 100, height: 100, status: "ok", latency_ms: 18.1,
      predictions: [{ label: "裂缝", score: 0.92, bbox: [10, 10, 40, 40], polygon: null }],
      reviewed: false, review_marks: [],
      ground_truth: [{ index: 0, label: "裂缝", color: "#22c55e", type: "bbox", bbox: [10, 10, 40, 40], polygon: null, difficult: false }],
    });
    clickExact("复核", document.body);
    await act(async () => {});
    expect(apiMocks.getReviewImageDetail).toHaveBeenCalledWith("arec-1", "air-1");
    const reviewText = document.body.textContent ?? "";
    expect(reviewText).toContain("结果复核");
    expect(reviewText).toContain("确认TP");
    expect(reviewText).toContain("确认漏检");
  });

  it("勾选两条记录对比", async () => {
    apiMocks.listTestRecords.mockResolvedValue([record, { ...record, id: "arec-2", model_version: "v4" }]);
    apiMocks.compareRecords.mockResolvedValue({
      record_a: { id: "arec-1", model_name: "yolo11n-crack", model_version: "v3", test_dataset_name: "塔筒裂缝-测试集", map50: 0.8, map50_95: 0.6, precision: 0.9, recall: 0.9, f1: 0.9, top1_accuracy: null, p95_latency_ms: 28 },
      record_b: { id: "arec-2", model_name: "yolo11n-crack", model_version: "v4", test_dataset_name: "塔筒裂缝-测试集", map50: 0.85, map50_95: 0.63, precision: 0.92, recall: 0.91, f1: 0.915, top1_accuracy: null, p95_latency_ms: 25 },
      deltas: { map50: 0.05, map50_95: 0.03, precision: 0.02, recall: 0.01, f1: 0.015, p95_latency_ms: -3 },
      error_diff: { regressed: ["tower_0142.jpg"], fixed: ["tower_0087.jpg"], persistent: ["tower_0219.jpg"] },
      metrics_source: "auto",
    });
    render();
    await act(async () => {});
    const recordTab = Array.from(container!.querySelectorAll('[role="tab"]')).find((item) => (item.textContent ?? "").includes("记录"));
    act(() => { recordTab!.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    const clickRowCheckbox = (row: number) => {
      // 只取数据行的复选框(scroll.y 启用后表体首行是列宽测量行,也带一个 checkbox)
      const inputs = Array.from(container!.querySelectorAll("input[type='checkbox']")) as HTMLInputElement[];
      const rowInputs = inputs.filter((input) => input.closest("tr")?.classList.contains("ant-table-row"));
      act(() => { rowInputs[row].click(); });
    };
    clickRowCheckbox(0);
    await act(async () => {});
    clickRowCheckbox(1);
    await act(async () => {});
    clickByText("对比选中 (2/2)", container!);
    await act(async () => {});
    expect(apiMocks.compareRecords).toHaveBeenCalledWith("arec-1", "arec-2");
    const text = document.body.textContent ?? "";
    expect(text).toContain("回归对比");
    expect(text).toContain("新增错误(回归) 1");
    expect(text).toContain("已修复 1");
    expect(text).toContain("仍然错误 1");
  });
});
