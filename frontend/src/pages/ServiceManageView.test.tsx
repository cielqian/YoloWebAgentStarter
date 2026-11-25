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

import { ServiceManageView } from "./ServiceManageView";

const service = {
  id: "asvc-1",
  name: "crack-detect-v3",
  model_id: "mdl1",
  node_id: "node-1",
  host: "10.20.1.15",
  port: 20011,
  status: "running" as const,
  request_config: { method: "POST" as const, url_template: "http://{{host}}:20011/picAnalyse", headers: {}, body_template: null },
  parse_config: { root_path: "$.detections[*]", label_path: "label", score_path: "score", bbox_path: "bbox", bbox_format: "xyxy" as const },
  deploy_config: { base_image: "pytorch:2.3.1", container_name: "c1", container_port: 8000, host_port: 20011, start_cmd: "uvicorn app:app", health_timeout_s: 120, restart_policy: "no" as const, gpu_device: null, response_mode: "sync" as const, task_type_map: {} },
  last_health_at: null,
  last_health_error: null,
  created_at: "2026-11-25T08:00:00Z",
  updated_at: "2026-11-25T08:00:00Z",
};

const apiMocks = vi.hoisted(() => ({
  listAlgorithmServices: vi.fn(),
  listModels: vi.fn(),
  listDeployNodes: vi.fn(),
  precheckAlgorithmService: vi.fn(),
  createAlgorithmService: vi.fn(),
  stopAlgorithmService: vi.fn(),
  startAlgorithmService: vi.fn(),
  deleteAlgorithmService: vi.fn(),
  algorithmServiceLogs: vi.fn(),
  validateAlgorithmService: vi.fn(),
  listTestDatasets: vi.fn(),
  listTestImagesPage: vi.fn(),
}));

vi.mock("../api/client", () => ({ api: apiMocks }));

let container: HTMLElement | null = null;
let root: Root | null = null;

beforeEach(() => {
  vi.clearAllMocks();
  apiMocks.listAlgorithmServices.mockResolvedValue([service]);
  apiMocks.listModels.mockResolvedValue({ items: [{ id: "mdl1", name: "yolo11n-crack", version: "v3", format: "onnx" }], total: 1 });
  apiMocks.listDeployNodes.mockResolvedValue([
    { id: "node-1", name: "node-01", url: "http://10.20.1.15:8010", status: "online", services_supported: true },
    { id: "node-2", name: "node-02", url: "http://10.20.1.16:8010", status: "offline", services_supported: false },
  ]);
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
  act(() => { root!.render(<ServiceManageView />); });
}

const clickByText = (text: string) => {
  const target = Array.from(document.querySelectorAll("button")).find((item) => (item.textContent ?? "").replace(/\s+/g, "").includes(text.replace(/\s+/g, "")));
  if (!target) throw new Error(`button "${text}" not found`);
  act(() => { target.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
};

describe("ServiceManageView 算法服务管理", () => {
  it("渲染服务列表与接口地址", async () => {
    render();
    await act(async () => {});
    expect(apiMocks.listAlgorithmServices).toHaveBeenCalled();
    expect(container!.textContent).toContain("crack-detect-v3");
    expect(container!.textContent).toContain("http://10.20.1.15:20011");
    expect(container!.textContent).toContain("运行中");
    expect(container!.textContent).toContain("1 个节点可用");
  });

  it("离线节点提示告警", async () => {
    render();
    await act(async () => {});
    expect(container!.textContent).toContain("有 1 个节点离线");
  });

  it("停止服务调用 stop 接口", async () => {
    apiMocks.stopAlgorithmService.mockResolvedValue({ ...service, status: "stopped" });
    render();
    await act(async () => {});
    clickByText("停止");
    await act(async () => {});
    expect(apiMocks.stopAlgorithmService).toHaveBeenCalledWith("asvc-1");
  });

  it("新增向导:打开后展示两步与占位符说明", async () => {
    render();
    await act(async () => {});
    clickByText("新增服务");
    await act(async () => {});
    const text = document.body.textContent ?? "";
    expect(text).toContain("调用与解析");
    expect(text).toContain("节点配置");
    expect(text).toContain("{{image_url}}");
    expect(text).toContain("返回结果解析");
  });

  it("打开日志抽屉", async () => {
    apiMocks.algorithmServiceLogs.mockResolvedValue({ service_id: "asvc-1", logs: "line1\nline2" });
    render();
    await act(async () => {});
    clickByText("日志");
    await act(async () => {});
    expect(apiMocks.algorithmServiceLogs).toHaveBeenCalledWith("asvc-1");
    expect(document.body.textContent).toContain("line2");
  });
});
