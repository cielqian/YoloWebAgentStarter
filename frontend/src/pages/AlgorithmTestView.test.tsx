// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi, beforeAll } from "vitest";
// antd 组件在 jsdom 里需要的浏览器 API mock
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

import { AlgorithmTestView } from "./AlgorithmTestView";

vi.mock("../components/confirm", () => ({ confirmDialog: vi.fn().mockResolvedValue(true) }));

const dataset = {
  id: "tds-1",
  name: "塔筒裂缝-测试集",
  task_type: "detect" as const,
  source: "local" as const,
  version: "v1.2",
  purpose_tag: "regression" as const,
  status: "ready" as const,
  ftp_dir: null,
  notes: null,
  image_count: 3,
  class_count: 2,
  marked_count: 1,
  marked_percent: 33.3,
  created_at: "2026-11-24T08:00:00Z",
  updated_at: "2026-11-24T08:00:00Z",
};

const apiMocks = vi.hoisted(() => ({
  listTestDatasets: vi.fn(),
  listAlgorithmServices: vi.fn(),
  listModels: vi.fn(),
  listDeployNodes: vi.fn(),
  listTestTasks: vi.fn(),
  listTestRecords: vi.fn(),
  getMetricsDashboard: vi.fn(),
  listSourceDatasets: vi.fn(),
  listSourceTags: vi.fn(),
  listSourceImages: vi.fn(),
  syncTestImagesFromSource: vi.fn(),
  createTestDataset: vi.fn(),
  createTestDatasetFromFtp: vi.fn(),
  cancelTestDatasetImport: vi.fn(),
  listFtp: vi.fn(),
  deleteTestDataset: vi.fn(),
  listTestClasses: vi.fn(),
  listTestImagesPage: vi.fn(),
  testImageNeighbors: vi.fn(),
  getTestAnnotations: vi.fn(),
  replaceTestAnnotations: vi.fn(),
  uploadTestImages: vi.fn(),
  deleteTestImage: vi.fn(),
  createTestClass: vi.fn(),
  patchTestClass: vi.fn(),
  importTestClasses: vi.fn(),
  deleteTestClass: vi.fn(),
  testImageUrl: vi.fn().mockReturnValue("/api/algorithm-test/images/timg-1/file"),
  testImageThumbnailUrl: vi.fn().mockReturnValue("/api/algorithm-test/images/timg-1/thumbnail"),
}));

vi.mock("../api/client", () => ({ api: apiMocks }));

// AnnotationView 内部的侧栏分页 hook 走 api.listTestImagesPage,已在上面 mock。

let container: HTMLElement | null = null;
let root: Root | null = null;

beforeEach(() => {
  vi.clearAllMocks();
  apiMocks.listTestDatasets.mockResolvedValue([dataset]);
  // 算法服务 / 测试任务分区(常驻切换器可直达)
  apiMocks.listAlgorithmServices.mockResolvedValue([]);
  apiMocks.listModels.mockResolvedValue({ items: [], total: 0 });
  apiMocks.listDeployNodes.mockResolvedValue([]);
  apiMocks.listTestTasks.mockResolvedValue([]);
  apiMocks.listTestRecords.mockResolvedValue([]);
  apiMocks.getMetricsDashboard.mockResolvedValue([]);
  apiMocks.listSourceDatasets.mockResolvedValue([
    { id: "src-1", name: "升压站素材池", description: null, image_count: 3, tag_count: 1, material_types: null, created_at: "", updated_at: "" },
  ]);
  apiMocks.listSourceTags.mockResolvedValue([
    { id: "stag-1", name: "光线", color: "#3157d5", image_count: 2, values: ["强", "弱"], source_dataset_id: "src-1", created_at: "", updated_at: "" },
  ]);
  apiMocks.listSourceImages.mockResolvedValue({ total: 3, offset: 0, limit: 1, items: [] });
  apiMocks.syncTestImagesFromSource.mockResolvedValue({ imported: 3, duplicates: 1, skipped: 0 });
  apiMocks.listFtp.mockResolvedValue({ path: "/", entries: [
    { name: "2024Q3", path: "/2024Q3", is_dir: true, size: null, modified: null },
    { name: "data.zip", path: "/data.zip", is_dir: false, size: 2048, modified: null },
    { name: "note.txt", path: "/note.txt", is_dir: false, size: 10, modified: null },
  ] });
  apiMocks.testImageNeighbors.mockResolvedValue({ previous: null, next: null, index: 0, total: 1 });
  apiMocks.listTestClasses.mockResolvedValue([
    { id: "tcls-1", test_dataset_id: "tds-1", class_index: 0, name: "裂缝", color: "#22c55e", created_at: "", updated_at: "" },
    { id: "tcls-2", test_dataset_id: "tds-1", class_index: 1, name: "锈蚀", color: "#f97316", created_at: "", updated_at: "" },
  ]);
  apiMocks.listTestImagesPage.mockResolvedValue({ total: 1, offset: 0, items: [
    { id: "timg-1", test_dataset_id: "tds-1", file_name: "IMG_0428.jpg", width: 800, height: 600, status: "unmarked", point_id: null, ftp_path: null, created_at: "2026-11-24T08:00:00Z" },
  ] });
  apiMocks.getTestAnnotations.mockResolvedValue([]);
  apiMocks.testImageNeighbors.mockResolvedValue({ previous: null, next: null, index: 0, total: 1 });
});

afterEach(async () => {
  if (root) await act(async () => { root?.unmount(); });
  container?.remove();
  container = null;
  root = null;
});

function render(props: { onDirtyChange?: (dirty: boolean) => void } = {}) {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => { root!.render(<AlgorithmTestView {...props} />); });
}

const clickByText = (elements: NodeListOf<HTMLElement> | HTMLElement[], text: string) => {
  const candidates = Array.from(elements instanceof NodeList ? (elements as NodeListOf<HTMLElement>) : elements);
  const target = candidates.find((item) => item.textContent?.replace(/\s+/g, "") === text.replace(/\s+/g, ""))
    ?? candidates.find((item) => (item.textContent ?? "").replace(/\s+/g, "").includes(text.replace(/\s+/g, "")));
  if (!target) throw new Error(`button "${text}" not found; have: ${candidates.map((item) => item.textContent?.trim()).join(" | ")}`);
  act(() => { target.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
};

describe("AlgorithmTestView 测试数据集管理", () => {
  it("分区切换器常驻:算法服务/测试任务下可一键返回其它分区", async () => {
    render();
    await act(async () => {});
    expect(document.body.textContent).toContain("算法测试 · 测试数据集");

    const switchTo = async (label: string) => {
      const item = Array.from(document.body.querySelectorAll(".ant-segmented-item")).find((node) => (node.textContent ?? "").includes(label)) as HTMLElement;
      if (!item) throw new Error(`segmented "${label}" not found`);
      act(() => { ((item.querySelector("input") ?? item) as HTMLElement).dispatchEvent(new MouseEvent("click", { bubbles: true })); });
      await act(async () => {});
    };

    await switchTo("算法服务");
    expect(document.body.textContent).toContain("算法测试 · 算法服务");
    // 切换器仍可见(父级导航常驻)
    expect(document.body.querySelector(".ant-segmented")).toBeTruthy();
    // 一键返回测试数据集
    await switchTo("测试数据集");
    expect(document.body.textContent).toContain("算法测试 · 测试数据集");
    expect(document.body.textContent).toContain("新建数据集");
    await switchTo("测试任务");
    expect(document.body.textContent).toContain("算法测试 · 测试任务");
    expect(document.body.textContent).toContain("创建测试任务");
  });

  it("渲染数据集列表与统计信息", async () => {
    render();
    await act(async () => {});
    expect(apiMocks.listTestDatasets).toHaveBeenCalled();
    expect(container!.textContent).toContain("算法测试 · 测试数据集");
    expect(container!.textContent).toContain("塔筒裂缝-测试集");
    expect(container!.textContent).toContain("回归基线");
    expect(container!.textContent).toContain("共 1 个测试数据集");
  });

  it("新建数据集提交表单调用 createTestDataset", async () => {
    apiMocks.createTestDataset.mockResolvedValue({ ...dataset, id: "tds-2", name: "新测试集", image_count: 0, class_count: 0, marked_count: 0, marked_percent: 0 });
    render();
    await act(async () => {});
    clickByText(container!.querySelectorAll("button"), "新建数据集");
    await act(async () => {});
    // antd Modal 挂在 body 的 portal 里,不在测试容器内
    const nameInput = document.body.querySelector("input[placeholder='例如：塔筒裂缝-测试集']") as HTMLInputElement | null;
    expect(nameInput).not.toBeNull();
    await act(async () => {
      // React 受控输入需要走原生 value setter,否则表单状态不更新
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
      setter.call(nameInput!, "新测试集");
      nameInput!.dispatchEvent(new Event("input", { bubbles: true }));
    });
    clickByText(document.body.querySelectorAll("button"), "创 建");
    await act(async () => {});
    expect(apiMocks.createTestDataset).toHaveBeenCalledWith(expect.objectContaining({ name: "新测试集", task_type: "detect", purpose_tag: "regression" }));
  });

  it("进入在线标注:加载类别与图片,保存调用 replaceTestAnnotations 并上报 dirty", async () => {
    apiMocks.replaceTestAnnotations.mockResolvedValue([]);
    const onDirtyChange = vi.fn();
    render({ onDirtyChange });
    await act(async () => {});
    clickByText(container!.querySelectorAll("button"), "在线标注");
    await act(async () => {});
    expect(apiMocks.listTestClasses).toHaveBeenCalledWith("tds-1");
    expect(apiMocks.listTestImagesPage).toHaveBeenCalledWith("tds-1", 0, 1, { status: "unmarked" });
    expect(apiMocks.getTestAnnotations).toHaveBeenCalledWith("tds-1", "timg-1");
    expect(container!.textContent).toContain("预期结果标记");
    expect(container!.textContent).toContain("IMG_0428.jpg");
    expect(container!.textContent).toContain("未标记");
    // dirty 状态上报给 App 级导航守卫
    expect(onDirtyChange).toHaveBeenCalledWith(false);
    clickByText(container!.querySelectorAll("button"), "保存标注");
    await act(async () => {});
    expect(apiMocks.replaceTestAnnotations).toHaveBeenCalledWith("tds-1", "timg-1", expect.any(Array));
  });

  it("在线标注:编辑类别改名保存调用 patchTestClass 并更新侧栏", async () => {
    apiMocks.patchTestClass.mockResolvedValue({ id: "tcls-1", test_dataset_id: "tds-1", class_index: 0, name: "表面裂缝", color: "#22c55e", created_at: "", updated_at: "" });
    render();
    await act(async () => {});
    clickByText(container!.querySelectorAll("button"), "在线标注");
    await act(async () => {});
    // 类别行的铅笔按钮打开编辑弹窗(挂 body portal)
    const editButton = container!.querySelector('[aria-label="编辑类别 裂缝"]') as HTMLButtonElement | null;
    expect(editButton).not.toBeNull();
    act(() => { editButton!.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    const nameInput = Array.from(document.body.querySelectorAll(".ant-modal input")).find((item) => (item as HTMLInputElement).value === "裂缝") as HTMLInputElement | null;
    expect(nameInput).not.toBeNull();
    await act(async () => {
      // React 受控输入需要走原生 value setter,否则表单状态不更新
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
      setter.call(nameInput!, "表面裂缝");
      nameInput!.dispatchEvent(new Event("input", { bubbles: true }));
    });
    clickByText(document.body.querySelectorAll("button"), "保存");
    await act(async () => {});
    expect(apiMocks.patchTestClass).toHaveBeenCalledWith("tds-1", "tcls-1", { name: "表面裂缝", color: "#22c55e" });
    expect(container!.textContent).toContain("表面裂缝");
  });

  it("没有未标记图片时回退到第一张", async () => {    apiMocks.listTestImagesPage.mockImplementation(async (_id: string, _offset: number, _limit: number, filters: { status?: string } | undefined = {}) =>
      filters?.status === "unmarked" ? { total: 0, offset: 0, items: [] } : { total: 1, offset: 0, items: [
        { id: "timg-9", test_dataset_id: "tds-1", file_name: "IMG_0430.jpg", width: 800, height: 600, status: "marked", point_id: null, ftp_path: null, created_at: "2026-11-24T08:00:00Z" },
      ] });
    render();
    await act(async () => {});
    clickByText(container!.querySelectorAll("button"), "在线标注");
    await act(async () => {});
    expect(apiMocks.getTestAnnotations).toHaveBeenCalledWith("tds-1", "timg-9");
    expect(container!.textContent).toContain("IMG_0430.jpg");
  });

  it("标注页点「返回测试数据集」回到列表(旧闭包不再把视图切回标注)", async () => {
    render();
    await act(async () => {});
    clickByText(container!.querySelectorAll("button"), "在线标注");
    await act(async () => {});
    expect(container!.textContent).toContain("预期结果标记");
    clickByText(container!.querySelectorAll("button"), "返回测试数据集");
    await act(async () => {});
    await act(async () => {});
    expect(container!.textContent).toContain("测试数据集");
    expect(container!.textContent).toContain("共 1 个测试数据集");
    expect(container!.textContent).not.toContain("预期结果标记");
  });

  it("FTP 同步:浏览目录选 zip 提交调用 createTestDatasetFromFtp", async () => {
    apiMocks.createTestDatasetFromFtp.mockResolvedValue({ ...dataset, id: "tds-3", source: "ftp", import_state: "importing" });
    render();
    await act(async () => {});
    clickByText(container!.querySelectorAll("button"), "FTP 同步");
    await act(async () => {});
    expect(apiMocks.listFtp).toHaveBeenCalledWith("/");
    // 弹窗在 body portal:填名称、点选 zip
    const nameInput = document.body.querySelector("input[placeholder='例如：机舱锈蚀-分类测试集']") as HTMLInputElement | null;
    expect(nameInput).not.toBeNull();
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    await act(async () => {
      setter.call(nameInput!, "锈蚀FTP集");
      nameInput!.dispatchEvent(new Event("input", { bubbles: true }));
    });
    clickByText(document.body.querySelectorAll("button"), "data.zip");
    await act(async () => {});
    clickByText(document.body.querySelectorAll("button"), "开始同步");
    await act(async () => {});
    expect(apiMocks.createTestDatasetFromFtp).toHaveBeenCalledWith(expect.objectContaining({ name: "锈蚀FTP集", task_type: "detect", path: "/data.zip", source: "zip" }));
  });

  it("导入中的数据集显示进度并可停止", async () => {
    apiMocks.listTestDatasets.mockResolvedValue([{ ...dataset, import_state: "importing", import_progress: 62.5 }]);
    apiMocks.cancelTestDatasetImport.mockResolvedValue({ ...dataset, import_state: "stopped" });
    render();
    await act(async () => {});
    expect(container!.textContent).toContain("63%");
    // 停止导入在操作列,带二次确认
    clickByText(container!.querySelectorAll("button"), "停止导入");
    await act(async () => {});
    const confirmButton = Array.from(document.body.querySelectorAll(".ant-popover button, .ant-popconfirm button")).find((item) => (item.textContent ?? "").includes("停止导入"));
    expect(confirmButton).toBeTruthy();
    act(() => { confirmButton!.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    expect(apiMocks.cancelTestDatasetImport).toHaveBeenCalledWith("tds-1");
  });

  it("从数据源同步:选择数据源与标签筛选后提交同步", async () => {
    render();
    await act(async () => {});
    clickByText(container!.querySelectorAll("button"), "上传图片");
    await act(async () => {});
    expect(document.body.textContent).toContain("上传测试图片");
    // 切到数据源同步模式
    const sourceTab = Array.from(document.body.querySelectorAll(".ant-segmented-item")).find((node) => (node.textContent ?? "").includes("从数据源同步")) as HTMLElement;
    expect(sourceTab).toBeTruthy();
    act(() => { ((sourceTab.querySelector("input") ?? sourceTab) as HTMLElement).dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    await act(async () => {});
    expect(apiMocks.listSourceDatasets).toHaveBeenCalled();
    expect(document.body.textContent).toContain("升压站素材池");
    // 数量预览:标签接口与图片计数接口被调用
    expect(apiMocks.listSourceTags).toHaveBeenCalledWith("src-1");
    expect(apiMocks.listSourceImages).toHaveBeenCalledWith("src-1", expect.objectContaining({ limit: 1, tagMatch: "all" }));
    expect(document.body.textContent).toContain("将同步 3 张图片");
    // 标签筛选:点选标签(处理器在 chip 内层 button 上;取值默认全部 → tag_values 不带值,tag_ids 带上)
    const lightChip = Array.from(document.body.querySelectorAll(".source-tag-chip")).find((node) => (node.textContent ?? "").includes("光线")) as HTMLElement;
    act(() => { ((lightChip.querySelector("button") ?? lightChip) as HTMLElement).dispatchEvent(new MouseEvent("click", { bubbles: true })); });
    await act(async () => {});
    await act(async () => {});
    expect(apiMocks.listSourceImages).toHaveBeenLastCalledWith("src-1", expect.objectContaining({ tagIds: ["stag-1"], tagMatch: "all" }));
    // 提交同步
    clickByText(document.body.querySelectorAll("button"), "同步 3 张");
    await act(async () => {});
    await act(async () => {});
    expect(apiMocks.syncTestImagesFromSource).toHaveBeenCalledWith("tds-1", expect.objectContaining({ source_dataset_id: "src-1", tag_ids: ["stag-1"], tag_match: "all" }));
    // 完成提示 + 数据集列表刷新
    expect(document.body.textContent).toContain("已从数据源同步 3 张图片");
    expect(apiMocks.listTestDatasets).toHaveBeenCalled();
  });
});
