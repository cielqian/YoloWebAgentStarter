import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Button as AntdButton,
  Flex,
  Form,
  Input as AntdInput,
  Modal,
  Popconfirm,
  Progress,
  Radio,
  Segmented,
  Select as AntdSelect,
  Space,
  Table,
  Tag as AntdTag,
  Tooltip,
  Typography,
  Upload,
  type TableProps,
} from "antd";
import { InboxOutlined, MoreOutlined } from "@ant-design/icons";
import { api, type UploadProgress } from "../api/client";
import { AnnotationView } from "../App";
import { ServiceManageView } from "./ServiceManageView";
import { TestTaskView } from "./TestTaskView";
import { MetricsDashboardView } from "./MetricsDashboardView";
import type { AnnotationDraft } from "../annotation/AnnotationCanvas";
import { confirmDialog } from "../components/confirm";
import { Toast } from "../components/Toast";
import { UploadProgressToast } from "../components/UploadProgressToast";
import type {
  Annotation,
  ClassLabel,
  FtpEntry,
  ImageItem,
  SourceDataset,
  SourceTag,
  TestAnnotation,
  TestClassLabel,
  TestDataset,
  TestImage,
  TestImageNeighbors,
  TestPurposeTag,
  TestTaskType,
} from "../types";
import { TEST_PURPOSE_LABELS } from "../types";

/** 预期标注复用 AnnotationView:把测试侧数据适配成它的入参形状。 */
function testImageToImageItem(image: TestImage): ImageItem {
  return {
    id: image.id,
    dataset_id: image.test_dataset_id,
    file_name: image.file_name,
    width: image.width,
    height: image.height,
    split: "test",
    status: image.status === "marked" ? "annotated" : "unannotated",
    file_url: api.testImageUrl(image.id),
    created_at: image.created_at,
    updated_at: image.created_at,
  };
}

function testClassToClassLabel(item: TestClassLabel): ClassLabel {
  return { ...item, dataset_id: item.test_dataset_id, sam3_prompt: null };
}

function testAnnotationToAnnotation(item: TestAnnotation): Annotation {
  return { ...item, dataset_id: item.test_dataset_id, keypoints: null, source: "manual" } as Annotation;
}

// 测试数据集任务类型只保留升压站巡检与安防两类场景;
// 旧数据集若是 segment/obb 仍可打开标注与查看(taskLabel 回退原文),只是不再新建
const TASK_TYPE_OPTIONS: Array<{ value: TestTaskType; label: string }> = [
  { value: "detect", label: "目标检测(安防)" },
  { value: "classify", label: "图像分类(整图判别)" },
  { value: "status", label: "状态识别(巡检点位)" },
  { value: "reading", label: "读数识别(巡检点位)" },
];

const PURPOSE_OPTIONS: Array<{ value: TestPurposeTag; label: string }> = [
  { value: "regression", label: "回归基线" },
  { value: "augment", label: "扩充集" },
  { value: "hard", label: "难例集" },
  { value: "acceptance", label: "验收集" },
];

function taskLabel(taskType: TestTaskType): string {
  return TASK_TYPE_OPTIONS.find((item) => item.value === taskType)?.label ?? taskType;
}

/** 列表页 / 预期标注页 两种内部形态。 */
type PageMode = { kind: "list" } | { kind: "annotation"; dataset: TestDataset; image: ImageItem };

/** 各分区的标题与说明(页头对所有分区常驻,分区切换即返回上级导航)。 */
const SECTION_META: Record<"datasets" | "services" | "tasks" | "dashboard", { title: string; subtitle: string }> = {
  datasets: {
    title: "算法测试 · 测试数据集",
    subtitle: "管理独立的测试数据集并标记预期结果,任务执行时按 FTP 相对路径分发给算法服务。",
  },
  services: {
    title: "算法测试 · 算法服务",
    subtitle: "把算法部署为远程 Agent 节点上的容器化 HTTP 服务,配置调用协议后供测试任务调用。",
  },
  tasks: {
    title: "算法测试 · 测试任务",
    subtitle: "选择运行中的算法服务与测试数据集创建任务;同一服务串行执行,延迟指标独占。",
  },
  dashboard: {
    title: "算法测试 · 算法指标看板",
    subtitle: "所有算法服务在各测试数据集上的当前指标(每组取最近一次测试),支持按名称与任务类型查询。",
  },
};

/**
 * 算法测试模块(P1):测试数据集管理 + 预期结果标注。
 * 与训练数据集完全独立;后续阶段在此模块内追加 算法服务管理 / 测试任务 / 记录。
 */
export function AlgorithmTestView({ onDirtyChange }: { onDirtyChange?: (dirty: boolean) => void }) {
  const [section, setSection] = useState<"datasets" | "services" | "tasks" | "dashboard">("datasets");
  const [datasets, setDatasets] = useState<TestDataset[]>([]);
  const [mode, setMode] = useState<PageMode>({ kind: "list" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [createOpen, setCreateOpen] = useState(false);
  const [createForm] = Form.useForm();
  // 基础信息维护(与算法训练数据集一致):名称 / 版本 / 用途标签 / FTP 分发目录 / 备注
  const [editTarget, setEditTarget] = useState<TestDataset>();
  const [editForm] = Form.useForm();
  const [editBusy, setEditBusy] = useState(false);
  const [editError, setEditError] = useState("");
  const [ftpOpen, setFtpOpen] = useState(false);
  const [uploadTarget, setUploadTarget] = useState<TestDataset>();
  const [uploadProgress, setUploadProgress] = useState<{ progress: UploadProgress } | null>(null);
  // 标注态数据
  const [classes, setClasses] = useState<ClassLabel[]>([]);
  const [annotations, setAnnotations] = useState<Annotation[]>([]);
  const [activeClassId, setActiveClassId] = useState("");
  const [imageListVersion, setImageListVersion] = useState(0);
  const [neighbors, setNeighbors] = useState<TestImageNeighbors>();
  const [annotationDirty, setAnnotationDirty] = useState(false);
  const annotationDirtyRef = useRef(false);
  useEffect(() => { annotationDirtyRef.current = annotationDirty; onDirtyChange?.(annotationDirty); }, [annotationDirty, onDirtyChange]);

  const run = useCallback(async (action: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try { await action(); } catch (reason) { setError(reason instanceof Error ? reason.message : "操作失败，请稍后重试。"); } finally { setBusy(false); }
  }, []);

  const refreshDatasets = useCallback(async () => {
    const items = await api.listTestDatasets();
    setDatasets(items);
    // 函数式更新:标注态只同步 dataset 元数据(计数等);绝不能依赖闭包里的 mode,
    // 否则 backToList 先 setMode(list) 后会被这里的旧闭包切回标注页(返回失效)
    setMode((current) =>
      current.kind === "annotation"
        ? { ...current, dataset: items.find((item) => item.id === current.dataset.id) ?? current.dataset }
        : current,
    );
  }, []);

  useEffect(() => {
    void run(async () => { await refreshDatasets(); });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 有测试数据集在 FTP 建集时轮询列表;完成/失败时提示结果。
  const importStatesRef = useRef<Record<string, string | null | undefined>>({});
  useEffect(() => {
    const states: Record<string, string | null | undefined> = {};
    for (const dataset of datasets) states[dataset.id] = dataset.import_state ?? null;
    const previous = importStatesRef.current;
    for (const dataset of datasets) {
      const before = previous[dataset.id];
      const now = states[dataset.id];
      if (before === "importing" && now === "completed") {
        setNotice(`「${dataset.name}」FTP 建集完成：${dataset.image_count} 张图片。`);
      } else if (before === "importing" && now === "failed") {
        setError(`「${dataset.name}」FTP 建集失败：${dataset.import_message ?? "未知错误"}`);
      }
    }
    importStatesRef.current = states;
  }, [datasets]);

  const hasImportingDataset = mode.kind === "list" && datasets.some((dataset) => dataset.import_state === "importing");
  useEffect(() => {
    if (!hasImportingDataset) return;
    const timer = window.setInterval(() => {
      api.listTestDatasets().then(setDatasets).catch(() => undefined);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [hasImportingDataset]);

  // 标注态:当前图片变化时刷新邻居。
  useEffect(() => {
    if (mode.kind !== "annotation") return;
    api.testImageNeighbors(mode.dataset.id, mode.image.id).then(setNeighbors).catch(() => setNeighbors(undefined));
  }, [mode, imageListVersion]);

  /** 打开一张测试图片进入预期标注。 */
  const showImage = async (dataset: TestDataset, image: TestImage) => {
    setMode({ kind: "annotation", dataset, image: testImageToImageItem(image) });
    setAnnotations((await api.getTestAnnotations(dataset.id, image.id)).map(testAnnotationToAnnotation));
  };

  const openImage = async (image: ImageItem, options?: { ignoreDirty?: boolean }) => {
    if (mode.kind !== "annotation") return;
    if (!options?.ignoreDirty && annotationDirtyRef.current) {
      const confirmed = await confirmDialog({ title: "当前图片的标注尚未保存", description: "切换图片会丢弃未保存的修改。", confirmLabel: "丢弃并切换", danger: true });
      if (!confirmed) return;
    }
    setAnnotationDirty(false);
    // 入参可能来自侧栏/邻居(原始 TestImage,status 为 marked/unmarked),也可能来自 AnnotationView 内部
    // (映射过的 ImageItem,status 为 annotated/unannotated),双域都归一到 marked。
    const marked = image.status === "annotated" || image.status === "marked";
    await showImage(mode.dataset, { ...image, test_dataset_id: mode.dataset.id, status: marked ? "marked" : "unmarked", point_id: null, ftp_path: null } as unknown as TestImage);
  };

  const saveAnnotations = async (drafts: AnnotationDraft[]) => {
    if (mode.kind !== "annotation") return false;
    let ok = false;
    await run(async () => {
      const saved = await api.replaceTestAnnotations(mode.dataset.id, mode.image.id, drafts.map(({ id: _id, ...item }) => item));
      setAnnotations(saved.map(testAnnotationToAnnotation));
      setAnnotationDirty(false);
      setImageListVersion((value) => value + 1);
      setNotice("预期标注已保存");
      ok = true;
    });
    return ok;
  };

  const continueAnnotation = async (dataset: TestDataset) => {
    await run(async () => {
      const nextClasses = (await api.listTestClasses(dataset.id)).map(testClassToClassLabel);
      setClasses(nextClasses);
      setActiveClassId(nextClasses[0]?.id ?? "");
      // 优先打开第一张未标记的图片;全部标记过则打开第一张。
      const unmarked = await api.listTestImagesPage(dataset.id, 0, 1, { status: "unmarked" });
      const first = unmarked.items[0] ? unmarked : await api.listTestImagesPage(dataset.id, 0, 1);
      const image = first.items[0];
      if (!image) {
        setNotice("该测试数据集还没有图片，请先上传。");
        return;
      }
      await showImage(dataset, image);
    });
  };

  const backToList = async () => {
    if (annotationDirtyRef.current) {
      const confirmed = await confirmDialog({ title: "当前图片的标注尚未保存", description: "返回列表会丢弃未保存的修改。", confirmLabel: "丢弃并返回", danger: true });
      if (!confirmed) return;
    }
    setAnnotationDirty(false);
    setMode({ kind: "list" });
    await refreshDatasets();
  };

  const deleteDataset = async (dataset: TestDataset) => {
    await run(async () => {
      await api.deleteTestDataset(dataset.id);
      setDatasets((items) => items.filter((item) => item.id !== dataset.id));
      setNotice(`测试数据集「${dataset.name}」已删除`);
    });
  };

  const submitCreate = async () => {
    const values = await createForm.validateFields();
    await run(async () => {
      const created = await api.createTestDataset(values);
      setCreateOpen(false);
      createForm.resetFields();
      setDatasets((items) => [created, ...items]);
      setNotice(`测试数据集「${created.name}」已创建，可上传图片并标记预期结果`);
    });
  };

  const openEdit = (dataset: TestDataset) => {
    // 本模块 Form 未接 ConfigProvider.form,setFieldsValue 只对已挂载字段生效,因此必须先开弹窗
    setEditTarget(dataset);
    setEditError("");
    editForm.setFieldsValue({
      name: dataset.name,
      version: dataset.version,
      purpose_tag: dataset.purpose_tag,
      ftp_dir: dataset.ftp_dir,
      notes: dataset.notes,
    });
  };

  const submitEdit = async () => {
    if (!editTarget) return;
    const values = await editForm.validateFields();
    setEditBusy(true);
    setEditError("");
    try {
      const updated = await api.patchTestDataset(editTarget.id, {
        name: values.name.trim(),
        version: values.version.trim(),
        purpose_tag: values.purpose_tag ?? null,
        ftp_dir: values.ftp_dir?.trim() || null,
        notes: values.notes?.trim() || null,
      });
      setDatasets((items) => items.map((item) => (item.id === updated.id ? updated : item)));
      setMode((current) => (current.kind === "annotation" && current.dataset.id === updated.id ? { ...current, dataset: updated } : current));
      setEditTarget(undefined);
      setNotice(`测试数据集「${updated.name}」基础信息已更新`);
    } catch (reason) {
      setEditError(reason instanceof Error ? reason.message : "保存失败");
    } finally {
      setEditBusy(false);
    }
  };

  const stopImport = async (dataset: TestDataset) => {
    await run(async () => {
      await api.cancelTestDatasetImport(dataset.id);
      await refreshDatasets();
      setNotice(`「${dataset.name}」已停止导入。`);
    });
  };

  const uploadFiles = async (dataset: TestDataset, files: File[]) => {
    if (!files.length) return;
    await run(async () => {
      setUploadProgress({ progress: { loaded: 0, total: files.length, percent: 0 } as unknown as UploadProgress });
      const result = await api.uploadTestImages(dataset.id, files, (progress) => setUploadProgress({ progress }));
      setUploadTarget(undefined);
      setUploadProgress(null);
      await refreshDatasets();
      setNotice(
        result.duplicates.length
          ? `已上传 ${result.imported} 张图片，${result.duplicates.length} 张重复被跳过`
          : `已上传 ${result.imported} 张图片`,
      );
    });
    setUploadProgress(null);
  };

  /** 从数据源同步完成:收起弹窗、刷新列表并给出结果提示(与上传同一套收尾)。 */
  const syncFromSource = async (dataset: TestDataset, result: { imported: number; duplicates: number; skipped: number }) => {
    await run(async () => {
      setUploadTarget(undefined);
      await refreshDatasets();
      const parts = [`已从数据源同步 ${result.imported} 张图片到「${dataset.name}」`];
      if (result.duplicates) parts.push(`${result.duplicates} 张重复被跳过`);
      if (result.skipped) parts.push(`${result.skipped} 张读取失败被跳过`);
      setNotice(`${parts.join("，")}。同步后即可进入「在线标注」标记预期结果。`);
    });
  };

  const createTestClass = async (name: string, color: string): Promise<ClassLabel | undefined> => {
    if (mode.kind !== "annotation") return undefined;
    try {
      const created = testClassToClassLabel(await api.createTestClass(mode.dataset.id, name, color));
      setClasses((items) => [...items, created].sort((left, right) => left.class_index - right.class_index));
      setActiveClassId(created.id);
      setNotice(`已新增测试类别「${created.name}」`);
      return created;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "新增类别失败");
      return undefined;
    }
  };

  /** 修改测试类别(名称/颜色);历史预期标注按 class_id 关联,改名后自动跟随。 */
  const updateTestClass = async (classId: string, payload: { name?: string; color?: string }): Promise<ClassLabel | undefined> => {
    if (mode.kind !== "annotation") return undefined;
    try {
      const updated = testClassToClassLabel(await api.patchTestClass(mode.dataset.id, classId, payload));
      setClasses((items) => items.map((item) => (item.id === updated.id ? updated : item)));
      setNotice(`测试类别「${updated.name}」已更新`);
      return updated;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "更新类别失败");
      return undefined;
    }
  };

  const importTestClasses = async (templateIds: string[]): Promise<ClassLabel[] | undefined> => {    if (mode.kind !== "annotation") return undefined;
    try {
      const result = await api.importTestClasses(mode.dataset.id, templateIds);
      const next = (await api.listTestClasses(mode.dataset.id)).map(testClassToClassLabel);
      setClasses(next);
      if (!activeClassId && next[0]) setActiveClassId(next[0].id);
      setNotice(result.skipped_names.length ? `已导入 ${result.imported.length} 个类别，同名跳过：${result.skipped_names.join("、")}` : `已导入 ${result.imported.length} 个类别`);
      return next;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "导入类别失败");
      return undefined;
    }
  };

  const deleteTestClassById = async (classId: string): Promise<boolean | undefined> => {
    if (mode.kind !== "annotation") return undefined;
    try {
      await api.deleteTestClass(mode.dataset.id, classId);
      const next = (await api.listTestClasses(mode.dataset.id)).map(testClassToClassLabel);
      setClasses(next);
      if (activeClassId === classId) setActiveClassId(next[0]?.id ?? "");
      setNotice("测试类别已删除");
      return true;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "删除类别失败");
      return undefined;
    }
  };

  const deleteTestImages = async (imageIds: string[]): Promise<boolean> => {
    if (mode.kind !== "annotation") return false;
    try {
      setBusy(true);
      for (const id of imageIds) await api.deleteTestImage(mode.dataset.id, id);
      setNotice(`已删除 ${imageIds.length} 张图片`);
      if (imageIds.includes(mode.image.id)) {
        setAnnotationDirty(false);
        const next = neighbors?.next ?? neighbors?.previous;
        if (next) await showImage(mode.dataset, next);
        else setMode({ kind: "list" });
      } else if (neighbors?.next && imageIds.includes(neighbors.next.id)) {
        setNeighbors(undefined);
      }
      setImageListVersion((value) => value + 1);
      await refreshDatasets();
      return true;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "删除图片失败");
      return false;
    } finally {
      setBusy(false);
    }
  };

  if (mode.kind === "annotation") {
    return (
      <>
        <Toast kind="error" message={error} onClose={() => setError("")} />
        <Toast kind="success" message={notice} onClose={() => setNotice("")} />
        <AnnotationView
          mode="test"
          dataset={mode.dataset}
          image={mode.image}
          imageListVersion={imageListVersion}
          onImageSelect={(image) => void openImage(image)}
          classes={classes}
          annotations={annotations}
          activeClassId={activeClassId}
          onClassChange={setActiveClassId}
          onBack={() => void backToList()}
          onPrevious={() => { if (neighbors?.previous) void openImage(neighbors.previous as unknown as ImageItem); }}
          onNext={async (drafts) => {
            const target = neighbors?.next;
            if (!target) return;
            if (annotationDirtyRef.current && drafts) {
              if (!(await saveAnnotations(drafts))) return;
            }
            void openImage(target as unknown as ImageItem, { ignoreDirty: true });
          }}
          hasPrevious={Boolean(neighbors?.previous)}
          hasNext={Boolean(neighbors?.next)}
          onDirtyChange={setAnnotationDirty}
          onDeleteImages={deleteTestImages}
          onSave={saveAnnotations}
          onCreateClass={createTestClass}
          onImportClasses={importTestClasses}
          onUpdateClass={updateTestClass}
          onDeleteClass={deleteTestClassById}
          busy={busy}
        />
      </>
    );
  }

  const columns: TableProps<TestDataset>["columns"] = [
    { title: "#", key: "index", width: 48, render: (_value, _item, index) => index + 1 },
    {
      title: "数据集名称",
      key: "name",
      render: (_, item) => (
        <div>
          <Typography.Text strong>{item.name}</Typography.Text>
          <div>
            <AntdTag>{item.version}</AntdTag>
            {item.purpose_tag && <AntdTag color="blue">{TEST_PURPOSE_LABELS[item.purpose_tag]}</AntdTag>}
          </div>
        </div>
      ),
    },
    { title: "任务类型", key: "task_type", width: 110, render: (_, item) => taskLabel(item.task_type) },
    { title: "来源", key: "source", width: 90, render: (_, item) => (item.source === "ftp" ? "FTP 同步" : "本地上传") },
    { title: "图片数", key: "image_count", width: 90, render: (_, item) => item.image_count },
    {
      title: "标注进度",
      key: "progress",
      width: 180,
      render: (_, item) => (
        <Progress percent={item.marked_percent} size="small" status={item.marked_percent >= 100 ? "success" : "active"} format={() => `${item.marked_count}/${item.image_count}`} />
      ),
    },
    {
      title: "状态",
      key: "status",
      width: 110,
      render: (_, item) =>
        item.import_state === "importing" ? (
          <div style={{ width: 150 }}>
            <Progress percent={Math.round(item.import_progress)} size="small" status="active" />
          </div>
        ) : item.import_state === "failed" ? (
          <Tooltip title={item.import_message ?? "未知错误"}><AntdTag color="red">导入失败</AntdTag></Tooltip>
        ) : item.import_state === "stopped" ? (
          <AntdTag>已停止</AntdTag>
        ) : item.status === "locked" ? (
          <AntdTag color="orange">任务锁定</AntdTag>
        ) : item.marked_percent >= 100 ? (
          <AntdTag color="green">已就绪</AntdTag>
        ) : (
          <AntdTag color="gold">标注中</AntdTag>
        ),
    },
    {
      title: "操作",
      key: "actions",
      width: 280,
      render: (_, item) =>
        item.import_state === "importing" ? (
          <Popconfirm title="停止从 FTP 导入？" description="已下载部分会保留,可稍后重新发起同步。" okText="停止导入" okButtonProps={{ danger: true }} cancelText="取消" onConfirm={() => void stopImport(item)}>
            <AntdButton type="link" size="small" danger disabled={busy}>停止导入</AntdButton>
          </Popconfirm>
        ) : (
          <Space size={4}>
            <AntdButton type="link" size="small" disabled={busy} onClick={() => openEdit(item)}>编辑</AntdButton>
            <AntdButton type="link" size="small" disabled={busy || !item.image_count} onClick={() => void continueAnnotation(item)}>在线标注</AntdButton>
            <AntdButton type="link" size="small" disabled={busy} onClick={() => setUploadTarget(item)}>上传图片</AntdButton>
            <Popconfirm title={`删除测试数据集「${item.name}」？`} description="图片与预期标注会永久删除，不可恢复。" okText="删除" okButtonProps={{ danger: true }} cancelText="取消" onConfirm={() => void deleteDataset(item)}>
              <AntdButton type="link" size="small" danger disabled={busy}>删除</AntdButton>
            </Popconfirm>
          </Space>
        ),
    },
  ];

  return (
    <main className="panel workspace-panel view-fill" style={{ padding: 20 }}>
      <Toast kind="error" message={error} onClose={() => setError("")} />
      <Toast kind="success" message={notice} onClose={() => setNotice("")} />
      {uploadProgress && <UploadProgressToast label="上传测试图片" progress={uploadProgress.progress} />}
      {/* 模块级导航常驻:任意分区下都可一键切回其它分区(antd 页头布局) */}
      <header style={{ marginBottom: 16, flex: "0 0 auto" }}>
        <Segmented
          value={section}
          onChange={(value) => setSection(value as "datasets" | "services" | "tasks" | "dashboard")}
          options={[
            { value: "datasets", label: "测试数据集" },
            { value: "services", label: "算法服务" },
            { value: "tasks", label: "测试任务" },
            { value: "dashboard", label: "算法指标看板" },
          ]}
          style={{ marginBottom: 8 }}
        />
        <Typography.Title level={4} style={{ margin: 0 }}>{SECTION_META[section].title}</Typography.Title>
        <Typography.Text type="secondary">{SECTION_META[section].subtitle}</Typography.Text>
      </header>
      {section === "services" ? (
        <ServiceManageView />
      ) : section === "tasks" ? (
        <TestTaskView />
      ) : section === "dashboard" ? (
        <MetricsDashboardView />
      ) : (
      <>

      <div style={{ marginBottom: 16, display: "flex", justifyContent: "space-between", gap: 12 }}>
        <Space>
          <Typography.Text type="secondary">共 {datasets.length} 个测试数据集</Typography.Text>
        </Space>
        <Space>
          <AntdButton disabled={busy} onClick={() => setFtpOpen(true)}>FTP 同步</AntdButton>
          <AntdButton type="primary" disabled={busy} onClick={() => setCreateOpen(true)}>新建数据集</AntdButton>
        </Space>
      </div>
      <Table<TestDataset>
        rowKey="id"
        className="fill-table"
        columns={columns}
        dataSource={datasets}
        loading={busy && !datasets.length}
        pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }}
        scroll={{ y: 1 }}
        locale={{ emptyText: "还没有测试数据集，点击右上角「新建数据集」开始" }}
      />

      <Modal
        title="新建测试数据集"
        open={createOpen}
        onCancel={() => setCreateOpen(false)}
        onOk={() => void submitCreate()}
        okText="创建"
        cancelText="取消"
        okButtonProps={{ disabled: busy }}
        destroyOnHidden
      >
        <Form form={createForm} layout="vertical" initialValues={{ task_type: "detect", purpose_tag: "regression" }}>
          <Form.Item name="name" label="数据集名称" rules={[{ required: true, message: "请输入名称" }]}>
            <AntdInput placeholder="例如：塔筒裂缝-测试集" autoFocus />
          </Form.Item>
          <Form.Item name="task_type" label="任务类型（决定标注工具与校验规则）" rules={[{ required: true }]}>
            <Radio.Group options={TASK_TYPE_OPTIONS} optionType="button" />
          </Form.Item>
          <Form.Item name="purpose_tag" label="用途标签">
            <AntdSelect options={PURPOSE_OPTIONS} allowClear placeholder="可选：回归基线 / 扩充集 / 难例集 / 验收集" />
          </Form.Item>
          <Form.Item name="ftp_dir" label="FTP 分发目录" extra="测试任务执行时图片会上传到该目录，{{image_url}} 占位符替换为 FTP 相对路径。留空使用默认值。">
            <AntdInput placeholder="/ywa-test/（默认按数据集 ID 自动分配）" />
          </Form.Item>
          <Form.Item name="notes" label="备注">
            <AntdInput.TextArea rows={2} placeholder="可选" />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={`基础信息维护 · ${editTarget?.name ?? ""}`}
        open={Boolean(editTarget)}
        onCancel={() => setEditTarget(undefined)}
        okText="保存"
        cancelText="取消"
        okButtonProps={{ disabled: editBusy }}
        confirmLoading={editBusy}
        onOk={() => void submitEdit()}
        destroyOnHidden
      >
        {editError && <Alert type="error" title={editError} style={{ marginBottom: 12 }} />}
        <Form form={editForm} layout="vertical" style={{ marginTop: 12 }}>
          <Form.Item name="name" label="数据集名称" rules={[{ required: true, whitespace: true, message: "请输入数据集名称" }, { max: 255, message: "名称过长" }]}>
            <AntdInput placeholder="例如：塔筒裂缝-测试集" autoFocus />
          </Form.Item>
          <Form.Item name="version" label="版本" rules={[{ required: true, whitespace: true, message: "请输入版本号" }, { max: 64, message: "版本号过长" }]}>
            <AntdInput placeholder="例如：v1" />
          </Form.Item>
          <Form.Item name="purpose_tag" label="用途标签">
            <AntdSelect options={PURPOSE_OPTIONS} allowClear placeholder="可选：回归基线 / 扩充集 / 难例集 / 验收集" />
          </Form.Item>
          <Form.Item name="ftp_dir" label="FTP 分发目录" extra="任务执行时图片上传到该目录，{{image_url}} 占位符替换为 FTP 相对路径。">
            <AntdInput placeholder="/ywa-test/（留空使用默认值）" />
          </Form.Item>
          <Form.Item name="notes" label="备注">
            <AntdInput.TextArea rows={2} placeholder="可选" />
          </Form.Item>
        </Form>
      </Modal>

      <UploadImagesModal
        dataset={uploadTarget}
        busy={busy}
        onClose={() => setUploadTarget(undefined)}
        onSubmit={(files) => uploadTarget && void uploadFiles(uploadTarget, files)}
        onSynced={(result) => uploadTarget && void syncFromSource(uploadTarget, result)}
      />

      <FtpImportModal
        open={ftpOpen}
        busy={busy}
        onClose={() => setFtpOpen(false)}
        onSubmit={async (payload) => {
          await run(async () => {
            const created = await api.createTestDatasetFromFtp(payload);
            setFtpOpen(false);
            setDatasets((items) => [created, ...items]);
            setNotice(`已开始从 FTP ${payload.source === "dir" ? "目录" : "压缩包"}建集「${created.name}」，进度见列表。`);
          });
        }}
      />
      </>
      )}
    </main>
  );
}

/** 从 FTP 目录/压缩包建测试数据集:表单 + 简易 FTP 浏览(zip 选中或目录进入)。 */
function FtpImportModal({ open, busy, onClose, onSubmit }: { open: boolean; busy: boolean; onClose: () => void; onSubmit: (payload: { name: string; task_type: TestTaskType; purpose_tag?: TestPurposeTag | null; notes?: string | null; path: string; source: "zip" | "dir" }) => Promise<void> }) {
  const [form] = Form.useForm();
  const [ftpPath, setFtpPath] = useState("/");
  const [entries, setEntries] = useState<FtpEntry[]>([]);
  const [ftpLoading, setFtpLoading] = useState(false);
  const [ftpError, setFtpError] = useState("");
  const [selected, setSelected] = useState<{ path: string; source: "zip" | "dir" }>();

  const browse = useCallback((path: string) => {
    setFtpLoading(true);
    setFtpError("");
    api.listFtp(path).then((result) => {
      setFtpPath(result.path);
      setEntries(result.entries);
    }).catch((reason: unknown) => {
      setFtpError(reason instanceof Error ? reason.message : "FTP 目录读取失败");
    }).finally(() => setFtpLoading(false));
  }, []);

  useEffect(() => {
    if (open && !entries.length) browse("/");
    if (!open) { setSelected(undefined); setFtpError(""); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  const parentOf = (path: string) => {
    const trimmed = path.replace(/\/+$/, "");
    const index = trimmed.lastIndexOf("/");
    return index <= 0 ? "/" : trimmed.slice(0, index);
  };

  const submit = async () => {
    if (!selected) return;
    const values = await form.validateFields();
    await onSubmit({
      name: values.name,
      task_type: values.task_type,
      purpose_tag: values.purpose_tag ?? null,
      notes: values.notes ?? null,
      path: selected.path,
      source: selected.source,
    });
    form.resetFields();
    setSelected(undefined);
  };

  return (
    <Modal
      title="从 FTP 数据源同步建集"
      open={open}
      onCancel={onClose}
      onOk={() => void submit()}
      okText="开始同步"
      okButtonProps={{ disabled: busy || ftpLoading || !selected }}
      cancelText="取消"
      width={680}
      destroyOnHidden
    >
      <Alert type="info" showIcon style={{ marginBottom: 12 }} title="复用已配置的 FTP 数据源。支持 YOLO 目录（images/ + labels/，labels 会作为预期标注导入）与 zip 压缩包。" />
      <Form form={form} layout="vertical" initialValues={{ task_type: "detect", purpose_tag: "regression" }}>
        <Flex gap={12} vertical={false}>
          <Form.Item name="name" label="数据集名称" style={{ flex: 1 }} rules={[{ required: true, message: "请输入名称" }]}>
            <AntdInput placeholder="例如：机舱锈蚀-分类测试集" />
          </Form.Item>
          <Form.Item name="task_type" label="任务类型" rules={[{ required: true }]}>
            <AntdSelect options={TASK_TYPE_OPTIONS} style={{ width: 130 }} />
          </Form.Item>
          <Form.Item name="purpose_tag" label="用途标签" initialValue="regression">
            <AntdSelect options={PURPOSE_OPTIONS} allowClear style={{ width: 130 }} />
          </Form.Item>
        </Flex>
      </Form>
      <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: 8 }}>
        <Space style={{ marginBottom: 8 }}>
          <AntdButton size="small" disabled={ftpLoading || ftpPath === "/"} onClick={() => browse(parentOf(ftpPath))}>↑ 上级</AntdButton>
          <AntdInput size="small" style={{ width: 380 }} value={ftpPath} readOnly />
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>{ftpLoading ? "读取中…" : `${entries.length} 项`}</Typography.Text>
        </Space>
        {ftpError && <Typography.Text type="danger" style={{ fontSize: 12 }}>{ftpError}</Typography.Text>}
        <div style={{ maxHeight: 240, overflowY: "auto" }}>
          {entries.map((entry) => (
            <AntdButton
              key={entry.path}
              type="text"
              block
              style={{ justifyContent: "flex-start", textAlign: "left" }}
              className={selected?.path === entry.path ? "ftp-entry-selected" : undefined}
              onClick={() => {
                if (entry.is_dir) {
                  setSelected(undefined);
                  browse(entry.path);
                } else if (entry.name.toLowerCase().endsWith(".zip")) {
                  setSelected({ path: entry.path, source: "zip" });
                }
              }}
            >
              {entry.is_dir ? "📁" : entry.name.toLowerCase().endsWith(".zip") ? "🗜" : "📄"} {entry.name}
              {selected?.path === entry.path && <AntdTag color="blue" style={{ marginInlineStart: 8 }}>已选中</AntdTag>}
            </AntdButton>
          ))}
        </div>
        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
          {selected
            ? `已选择：${selected.path}${selected.source === "zip" ? "（压缩包）" : ""}`
            : "点击目录进入，点击 zip 文件选中；也可以直接选中当前目录"}
        </Typography.Text>
        <div style={{ marginTop: 4 }}>
          <AntdButton size="small" type={selected?.path === ftpPath ? "primary" : "default"} disabled={ftpLoading} onClick={() => setSelected({ path: ftpPath, source: "dir" })}>选用当前目录</AntdButton>
        </div>
      </div>
    </Modal>
  );
}

function UploadImagesModal({ dataset, busy, onClose, onSubmit, onSynced }: {
  dataset: TestDataset | undefined;
  busy: boolean;
  onClose: () => void;
  onSubmit: (files: File[]) => void;
  onSynced: (result: { imported: number; duplicates: number; skipped: number }) => void;
}) {
  const [fileList, setFileList] = useState<Array<{ originFileObj?: File }>>([]);
  const [mode, setMode] = useState<"local" | "source">("local");
  // 从数据源同步(与开发数据集同一套交互):数据源 → 标签筛选 → 数量预览 → 同步
  const [sourceDatasets, setSourceDatasets] = useState<SourceDataset[]>([]);
  const [sourceId, setSourceId] = useState("");
  const [sourceTags, setSourceTags] = useState<SourceTag[]>([]);
  const [sourceTagIds, setSourceTagIds] = useState<string[]>([]);
  const [sourceTagValues, setSourceTagValues] = useState<Record<string, string>>({});
  const [sourceTagMatch, setSourceTagMatch] = useState<"all" | "any">("all");
  const [sourceTotal, setSourceTotal] = useState<number>();
  const [sourceLoading, setSourceLoading] = useState(false);

  useEffect(() => {
    if (!dataset) {
      setFileList([]);
      setMode("local");
      setSourceDatasets([]);
      setSourceId("");
      setSourceTags([]);
      setSourceTagIds([]);
      setSourceTagValues({});
      setSourceTagMatch("all");
      setSourceTotal(undefined);
    }
  }, [dataset]);

  // 打开数据源模式时拉取数据源列表(sourceLoading 不进依赖:进去会让清理取消在途请求)
  useEffect(() => {
    if (mode !== "source" || sourceDatasets.length) return;
    let cancelled = false;
    setSourceLoading(true);
    api.listSourceDatasets()
      .then((items) => { if (!cancelled) { setSourceDatasets(items); setSourceId(items[0]?.id ?? ""); } })
      .catch(() => { if (!cancelled) setSourceDatasets([]); })
      .finally(() => { if (!cancelled) setSourceLoading(false); });
    return () => { cancelled = true; };
  }, [mode, sourceDatasets.length]);

  // 选中数据源后拉取标签
  useEffect(() => {
    if (mode !== "source" || !sourceId) return;
    let cancelled = false;
    setSourceLoading(true);
    api.listSourceTags(sourceId)
      .then((tags) => { if (!cancelled) { setSourceTags(tags); setSourceTagIds([]); setSourceTagValues({}); } })
      .catch(() => { if (!cancelled) setSourceTags([]); })
      .finally(() => { if (!cancelled) setSourceLoading(false); });
    return () => { cancelled = true; };
  }, [mode, sourceId]);

  // 标签筛选变化后统计匹配数量
  useEffect(() => {
    if (mode !== "source" || !sourceId) return;
    let cancelled = false;
    setSourceLoading(true);
    api.listSourceImages(sourceId, { tagIds: sourceTagIds.length ? sourceTagIds : undefined, tagValues: sourceTagValues, tagMatch: sourceTagMatch, limit: 1 })
      .then((page) => { if (!cancelled) setSourceTotal(page.total); })
      .catch(() => { if (!cancelled) setSourceTotal(undefined); })
      .finally(() => { if (!cancelled) setSourceLoading(false); });
    return () => { cancelled = true; };
  }, [mode, sourceId, sourceTagIds, sourceTagValues, sourceTagMatch]);

  const startSourceSync = async () => {
    if (!dataset || !sourceId) return;
    const result = await api.syncTestImagesFromSource(dataset.id, {
      source_dataset_id: sourceId,
      tag_ids: sourceTagIds.length ? sourceTagIds : undefined,
      tag_match: sourceTagMatch,
      tag_values: Object.keys(sourceTagValues).length ? sourceTagValues : undefined,
    });
    onSynced(result);
  };

  if (!dataset) return null;
  return (
    <Modal
      title={`上传测试图片 · ${dataset.name}`}
      open
      onCancel={onClose}
      onOk={() => (mode === "source" ? void startSourceSync() : onSubmit(fileList.map((item) => item.originFileObj).filter((file): file is File => Boolean(file))))}
      okText={mode === "source" ? `同步 ${sourceTotal ?? ""} 张` : `上传 ${fileList.length || ""} 张`}
      okButtonProps={{ disabled: busy || (mode === "source" ? !sourceId || !sourceTotal : !fileList.length) }}
      cancelText="取消"
      destroyOnHidden
    >
      <Segmented
        block
        value={mode}
        onChange={(value) => setMode(value as "local" | "source")}
        options={[{ value: "local", label: "本地上传" }, { value: "source", label: "从数据源同步" }]}
        style={{ marginBottom: 12 }}
      />
      {mode === "local" ? (
        <>
          <Alert
            type="info"
            showIcon
            style={{ marginBottom: 12 }}
            title="同名内容（MD5）会自动去重。上传后即可进入「在线标注」标记预期结果。"
          />
          <Upload.Dragger
            multiple
            listType="picture"
            beforeUpload={() => false}
            fileList={fileList as never}
            onChange={({ fileList: next }) => setFileList(next)}
            accept="image/*"
          >
            <p className="ant-upload-drag-icon"><InboxOutlined /></p>
            <p className="ant-upload-text">拖拽图片到此处，或点击选择</p>
            <p className="ant-upload-hint">支持 JPG / PNG / BMP / WEBP</p>
          </Upload.Dragger>
        </>
      ) : (
        <>
          <AntdSelect
            value={sourceId || undefined}
            disabled={!sourceDatasets.length}
            onChange={setSourceId}
            style={{ width: "100%", marginBottom: 12 }}
            showSearch
            optionFilterProp="label"
            placeholder={sourceDatasets.length ? "选择数据源" : "暂无数据源，可先在「数据源」页创建并导入图片"}
            options={sourceDatasets.map((item) => ({ value: item.id, label: `${item.name}（${item.image_count} 张）` }))}
          />
          {!sourceDatasets.length && <Typography.Text type="secondary">{sourceLoading ? "正在加载数据源…" : "还没有数据源，可先在「数据源」页创建并导入图片。"}</Typography.Text>}
          {sourceDatasets.length > 0 && <>
            {sourceTags.length > 0 && <div className="source-tag-bar upload-tag-bar" role="group" aria-label="按标签筛选">
              <button className={`source-tag-chip${sourceTagIds.length ? "" : " active"}`} onClick={() => { setSourceTagIds([]); setSourceTagValues({}); }}>全部</button>
              {sourceTags.map((tag) => {
                const active = sourceTagIds.includes(tag.id);
                return (
                  <span key={tag.id} className={`source-tag-chip${active ? " active" : ""}`} style={{ borderColor: tag.color }}>
                    <button onClick={() => {
                      setSourceTagIds(active ? sourceTagIds.filter((id) => id !== tag.id) : [...sourceTagIds, tag.id]);
                      if (active) setSourceTagValues((prev) => { const next = { ...prev }; delete next[tag.id]; return next; });
                    }}>{tag.name} · {tag.image_count}</button>
                    {active && tag.values && tag.values.length > 0 && (
                      <select
                        aria-label={`按${tag.name}取值筛选`}
                        value={sourceTagValues[tag.id] ?? ""}
                        onChange={(event) => setSourceTagValues((prev) => {
                          const next = { ...prev };
                          if (event.target.value) next[tag.id] = event.target.value;
                          else delete next[tag.id];
                          return next;
                        })}
                      >
                        <option value="">全部取值</option>
                        {tag.values.map((value) => <option key={value} value={value}>{value}</option>)}
                      </select>
                    )}
                  </span>
                );
              })}
              {sourceTagIds.length > 1 && (
                <span className="tag-match-switch" role="group" aria-label="标签匹配逻辑">
                  <button className={sourceTagMatch === "all" ? "active" : ""} title="需同时包含所有所选标签" onClick={() => setSourceTagMatch("all")}>并</button>
                  <button className={sourceTagMatch === "any" ? "active" : ""} title="包含任一所选标签即可" onClick={() => setSourceTagMatch("any")}>或</button>
                </span>
              )}
            </div>}
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              {sourceLoading
                ? "正在统计匹配图片…"
                : sourceTotal !== undefined
                  ? `将同步 ${sourceTotal} 张图片${sourceTagIds.length ? (sourceTagMatch === "any" ? "（含任一所选标签）" : "（含所选全部标签）") : "（数据源全部图片）"}，文件复制进测试数据集，MD5 自动去重。`
                  : ""}
            </Typography.Text>
          </>}
        </>
      )}
      <Typography.Text type="secondary" style={{ fontSize: 12, display: "block", marginTop: 12 }}>
        <MoreOutlined /> 任务类型：{taskLabel(dataset.task_type)}
      </Typography.Text>
    </Modal>
  );
}
