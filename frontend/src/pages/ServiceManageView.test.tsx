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
  algo_name: "blade_crack",
  model_id: null,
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
  listDeployNodeImages: vi.fn(),
  precheckAlgorithmService: vi.fn(),
  createAlgorithmService: vi.fn(),
  stopAlgorithmService: vi.fn(),
  startAlgorithmService: vi.fn(),
  redeployAlgorithmService: vi.fn(),
  deleteAlgorithmService: vi.fn(),
  updateAlgorithmService: vi.fn(),
  algorithmServiceLogs: vi.fn(),
  algorithmServiceDeployLogs: vi.fn(),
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

/** 点击 antd Tabs 页签(页签头不是 button,是 .ant-tabs-tab)。 */
const clickTab = (text: string) => {
  const target = Array.from(document.body.querySelectorAll(".ant-tabs-tab")).find((item) => (item.textContent ?? "").includes(text));
  if (!target) throw new Error(`tab "${text}" not found`);
  act(() => { target.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
};

/** React 受控 input 的原生赋值(绕过只读 value setter)。 */
const setInputValue = (placeholder: string, value: string) => {
  const input = Array.from(document.body.querySelectorAll("input")).find((item) => item.placeholder === placeholder) as HTMLInputElement | undefined;
  if (!input) throw new Error(`input "${placeholder}" not found`);
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
  setter.call(input, value);
  act(() => { input.dispatchEvent(new Event("input", { bubbles: true })); });
};

/** 打开第 index 个下拉(模型/节点/…),点选含指定文本的选项(antd v6:mousedown 落在内部 input 触发 toggle,选项类仍是 -item-option)。 */
const pickSelectOption = (selectIndex: number, optionText: string) => {
  const root = document.body.querySelectorAll(".ant-select")[selectIndex] as HTMLElement;
  if (!root) throw new Error(`select #${selectIndex} not found`);
  const target = (root.querySelector("input") ?? root) as HTMLElement;
  act(() => { target.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })); });
  const options = Array.from(document.body.querySelectorAll(".ant-select-item-option")).filter((item) => (item.textContent ?? "").includes(optionText));
  if (!options.length) throw new Error(`option "${optionText}" not found`);
  act(() => { (options[options.length - 1] as HTMLElement).dispatchEvent(new MouseEvent("click", { bubbles: true })); });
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

  it("服务列表查询:关键字与状态筛选", async () => {
    apiMocks.listAlgorithmServices.mockResolvedValue([
      service,
      { ...service, id: "asvc-2", name: "xdwcr-安防", algo_name: "xdwcr", status: "stopped" },
      { ...service, id: "asvc-3", name: "light-识别", algo_name: "light", status: "failed" },
    ]);
    render();
    await act(async () => {});
    let text = container!.textContent ?? "";
    expect(text).toContain("共 3/3 个服务");

    // 关键字按名称/算法名模糊匹配(输入即筛选)
    const search = document.body.querySelector<HTMLInputElement>("input[placeholder='搜索服务名 / 算法名 / 接口地址']");
    expect(search).toBeTruthy();
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    setter.call(search!, "xdwcr");
    act(() => { search!.dispatchEvent(new Event("input", { bubbles: true })); });
    await act(async () => {});
    text = container!.textContent ?? "";
    expect(text).toContain("xdwcr-安防");
    expect(text).not.toContain("crack-detect-v3");
    expect(text).toContain("共 1/3 个服务");

    // 清空关键字后按状态筛选:运行中只剩 crack 服务
    setter.call(search!, "");
    act(() => { search!.dispatchEvent(new Event("input", { bubbles: true })); });
    await act(async () => {});
    expect(container!.textContent).toContain("共 3/3 个服务");
    const running = Array.from(container!.querySelectorAll(".ant-segmented-item")).find((item) => (item.textContent ?? "").includes("运行中")) as HTMLElement | undefined;
    expect(running).toBeTruthy();
    act(() => { running!.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    text = container!.textContent ?? "";
    expect(text).toContain("crack-detect-v3");
    expect(text).not.toContain("xdwcr-安防");
    expect(text).toContain("共 1/3 个服务");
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

  it("重新部署:气泡确认后调用 redeploy 接口", async () => {
    apiMocks.redeployAlgorithmService.mockResolvedValue({ ...service, status: "creating" });
    render();
    await act(async () => {});
    clickByText("重新部署"); // 打开 Popconfirm
    await act(async () => {});
    const okButton = Array.from(document.body.querySelectorAll(".ant-popover button"))
      .find((item) => (item.textContent ?? "").includes("重新部署")) as HTMLButtonElement | undefined;
    expect(okButton).toBeTruthy();
    act(() => { (okButton as HTMLElement).dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    expect(apiMocks.redeployAlgorithmService).toHaveBeenCalledWith("asvc-1");
  });

  it("新增向导:第一步节点与容器,第二步调用与解析(占位符与对象树)", async () => {
    render();
    await act(async () => {});
    clickByText("新增服务");
    await act(async () => {});
    const step1 = document.body.textContent ?? "";
    expect(step1).toContain("节点与容器配置");
    expect(step1).toContain("调用与解析");
    expect(step1).toContain("算法服务名");
    expect(step1).toContain("基础运行镜像");
    // 进入第二步:占位符 + 对象树
    clickByText("下一步:调用与解析");
    await act(async () => {});
    const step2 = document.body.textContent ?? "";
    expect(step2).toContain("{{image_url}}");
    expect(step2).toContain("{{port}}");
    expect(step2).toContain("解析对象树");
    expect(step2).toContain("响应模式");
    expect(step2).toContain("同步(响应体即结果)");
    // 点「解析对象树」后出现树并可点选
    clickByText("解析对象树");
    await act(async () => {});
    const tree = document.body.textContent ?? "";
    expect(tree).toContain("detections");
    expect(tree).toContain("label");
    // 点击 label 叶子 → 出现填充操作(定位 strong 文本为 label 的元素,点击其可点击行)
    const strongNode = Array.from(document.body.querySelectorAll("strong")).find((item) => item.textContent?.trim() === "label");
    expect(strongNode).toBeTruthy();
    const clickRow = (strongNode as HTMLElement).closest("div");
    expect(clickRow).toBeTruthy();
    act(() => { (clickRow as HTMLElement).dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    expect(document.body.textContent).toContain("设为类别");
  });

  /** 走完第一步必填项(名称/算法服务名/节点/镜像),进入第二步。 */
  const fillStep1AndAdvance = async () => {
    apiMocks.listDeployNodeImages.mockResolvedValue({ images: [{ name: "pytorch:2.3.1", id: "img1", size: "2.3GB" }] });
    render();
    await act(async () => {});
    clickByText("新增服务");
    await act(async () => {});
    setInputValue("例如:crack-detect-v3", "svc-e2e");
    setInputValue("例如:blade_crack", "blade_crack");
    pickSelectOption(0, "node-01");
    await act(async () => {});
    await act(async () => {});
    pickSelectOption(1, "pytorch:2.3.1");
    clickByText("下一步:调用与解析");
    await act(async () => {});
  };

  it("新增向导:开始部署实时预检,通过后提交创建", async () => {
    apiMocks.precheckAlgorithmService.mockResolvedValue({ ok: true, issues: [], port: 20011 });
    apiMocks.createAlgorithmService.mockResolvedValue(service);
    await fillStep1AndAdvance();
    clickByText("开始部署");
    await act(async () => {});
    expect(apiMocks.precheckAlgorithmService).toHaveBeenCalledWith({ algo_name: "blade_crack", node_id: "node-1", base_image: "pytorch:2.3.1", port: null });
    expect(apiMocks.createAlgorithmService).toHaveBeenCalled();
    const payload = apiMocks.createAlgorithmService.mock.calls[0][0];
    expect(payload.name).toBe("svc-e2e");
    expect(payload.parse_config.type_class_map).toEqual({});
  });

  it("新增向导:预检失败时开始部署给出原因且不提交", async () => {
    apiMocks.precheckAlgorithmService.mockResolvedValue({ ok: false, issues: [{ code: "port_error", message: "端口被占用" }] });
    await fillStep1AndAdvance();
    clickByText("开始部署");
    await act(async () => {});
    expect(apiMocks.createAlgorithmService).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain("预检未通过:端口被占用");
  });

  it("复制:以现有服务预填向导,按新建提交(名称加后缀,不改原服务)", async () => {
    apiMocks.listDeployNodeImages.mockResolvedValue({ images: [] });
    apiMocks.precheckAlgorithmService.mockResolvedValue({ ok: true, issues: [], port: 20011 });
    apiMocks.createAlgorithmService.mockResolvedValue({ ...service, id: "asvc-2" });
    render();
    await act(async () => {});
    clickByText("复制");
    await act(async () => {});
    expect(document.body.textContent).toContain("复制新建算法服务");
    clickByText("下一步:调用与解析");
    await act(async () => {});
    clickByText("开始部署");
    await act(async () => {});
    expect(apiMocks.updateAlgorithmService).not.toHaveBeenCalled();
    expect(apiMocks.createAlgorithmService).toHaveBeenCalled();
    const payload = apiMocks.createAlgorithmService.mock.calls[0][0];
    expect(payload.name).toBe("crack-detect-v3-副本");
    expect(payload.algo_name).toBe("blade_crack");
    // 新建走新容器:容器名留空由后端生成;其余配置沿用源服务
    expect(payload.deploy_config.container_name).toBe("");
    expect(payload.deploy_config.start_cmd).toBe("uvicorn app:app");
    expect(payload.parse_config.root_path).toBe("$.detections[*]");
  });

  it("新增向导:算法服务名缺失时开始部署弹回第一步且不调预检", async () => {
    apiMocks.listDeployNodeImages.mockResolvedValue({ images: [{ name: "pytorch:2.3.1", id: "img1", size: "2.3GB" }] });
    render();
    await act(async () => {});
    clickByText("新增服务");
    await act(async () => {});
    setInputValue("例如:crack-detect-v3", "svc-e2e");
    // 不填算法服务名
    pickSelectOption(0, "node-01");
    await act(async () => {});
    await act(async () => {});
    pickSelectOption(1, "pytorch:2.3.1");
    clickByText("下一步:调用与解析");
    await act(async () => {});
    clickByText("开始部署");
    await act(async () => {});
    expect(apiMocks.precheckAlgorithmService).not.toHaveBeenCalled();
    expect(apiMocks.createAlgorithmService).not.toHaveBeenCalled();
    // 弹回第一步
    expect(document.body.textContent).toContain("基础运行镜像");
    expect(document.body.textContent).toContain("请输入算法服务名");
  });

  it("日志按钮打开详情抽屉的容器日志页签", async () => {
    apiMocks.algorithmServiceLogs.mockResolvedValue({ service_id: "asvc-1", logs: "line1\nline2" });
    render();
    await act(async () => {});
    clickByText("日志");
    await act(async () => {});
    expect(apiMocks.algorithmServiceLogs).toHaveBeenCalledWith("asvc-1");
    expect(document.body.textContent).toContain("服务详情 · crack-detect-v3");
    expect(document.body.textContent).toContain("line2");
  });

  it("详情抽屉:配置页签展示部署参数,切到部署日志页签拉取平台侧日志", async () => {
    apiMocks.algorithmServiceDeployLogs.mockResolvedValue({ service_id: "asvc-1", logs: "[11-25 08:00:00] 部署完成" });
    render();
    await act(async () => {});
    clickByText("详情");
    await act(async () => {});
    expect(document.body.textContent).toContain("服务详情 · crack-detect-v3");
    expect(document.body.textContent).toContain("pytorch:2.3.1");
    expect(document.body.textContent).toContain("同步");
    expect(apiMocks.algorithmServiceDeployLogs).not.toHaveBeenCalled();
    clickTab("部署日志");
    await act(async () => {});
    expect(apiMocks.algorithmServiceDeployLogs).toHaveBeenCalledWith("asvc-1");
    expect(document.body.textContent).toContain("部署完成");
  });

  it("编辑:回填现有配置,保存调用更新接口", async () => {
    apiMocks.listDeployNodeImages.mockResolvedValue({ images: [{ name: "pytorch:2.3.1", id: "img1", size: "2.3GB" }] });
    apiMocks.precheckAlgorithmService.mockResolvedValue({ ok: true, issues: [], port: 20011 });
    apiMocks.updateAlgorithmService.mockResolvedValue(service);
    render();
    await act(async () => {});
    clickByText("编辑");
    await act(async () => {});
    expect(apiMocks.listDeployNodeImages).toHaveBeenCalledWith("node-1");
    const nameInput = Array.from(document.body.querySelectorAll("input")).find((item) => item.value === "crack-detect-v3");
    expect(nameInput).toBeTruthy();
    clickByText("下一步:调用与解析");
    await act(async () => {});
    clickByText("保存");
    await act(async () => {});
    expect(apiMocks.updateAlgorithmService).toHaveBeenCalledWith("asvc-1", expect.objectContaining({
      name: "crack-detect-v3",
      algo_name: "blade_crack",
      node_id: "node-1",
    }));
    const payload = apiMocks.updateAlgorithmService.mock.calls[0][1];
    expect(payload.deploy_config.container_name).toBe("c1");
    expect(payload.deploy_config.base_image).toBe("pytorch:2.3.1");
    expect(payload.parse_config.root_path).toBe("$.detections[*]");
  });
});
