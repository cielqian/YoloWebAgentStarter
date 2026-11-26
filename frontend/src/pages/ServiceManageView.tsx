import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  AutoComplete,
  Button as AntdButton,
  Descriptions,
  Drawer,
  Flex,
  Form,
  Input as AntdInput,
  InputNumber,
  Modal,
  Popconfirm,
  Segmented,
  Select as AntdSelect,
  Space,
  Spin,
  Steps,
  Table,
  Tabs,
  Tag as AntdTag,
  Typography,
  Upload,
  type TableProps,
} from "antd";
import { ReloadOutlined, UploadOutlined } from "@ant-design/icons";
import { api } from "../api/client";
import { Toast } from "../components/Toast";
import type { AlgorithmService, DeployNode, ModelVersion, ServicePrecheckResult, ServiceValidateResult, TestDataset, TestImage } from "../types";

const PLACEHOLDER_HELP: Array<[string, string]> = [
  ["{{host}}", "所选 Agent 节点 IP"],
  ["{{image_url}}", "当前测试图片的 FTP 相对路径"],
  ["{{object_id}}", "测试图片的巡视点位 ID(可空)"],
  ["{{type}}", "任务类型映射(Step2 配置)"],
  ["{{request_id}}", "每次调用自动生成的 UUID"],
  ["{{port}}", "分配的宿主端口"],
  ["{{callback_host}}", "平台回调地址 IP(附录N requestHostIp)"],
  ["{{callback_port}}", "平台回调端口(附录N requestHostPort)"],
  ["{{image_normal_url}}", "判别基准图 URL(附录N imageNormalUrlPath,可空)"],
];

/** 接口地址模板默认值;节点 IP 或宿主端口未知时保留占位符,由后端调用时解析。 */
const URL_TEMPLATE_DEFAULT = "http://{{host}}:{{port}}/picAnalyse";

/** 部署必填项:本地上传模式下 model_id 未挂载,统一从 store 取值并校验。 */
const REQUIRED_KEYS: Array<[keyof WizardValues & string, string]> = [
  ["model_id", "模型"],
  ["node_id", "节点"],
  ["base_image", "基础镜像"],
];

const STATUS_TAGS: Record<string, { color: string; label: string }> = {
  creating: { color: "processing", label: "创建中" },
  starting: { color: "processing", label: "启动中" },
  running: { color: "green", label: "运行中" },
  stopped: { color: "default", label: "已停止" },
  failed: { color: "red", label: "失败" },
  deleting: { color: "warning", label: "删除中" },
};

interface WizardValues {
  name: string;
  model_id: string;
  url_template: string;
  body_template: string;
  root_path: string;
  label_path: string;
  score_path: string;
  bbox_path: string;
  bbox_format: "xyxy" | "xywh_topleft" | "xywh_center";
  node_id: string;
  base_image: string;
  host_port: number | null;
  container_port: number | null;
  start_cmd: string;
  model_target_dir: string;
  health_timeout_s: number;
  restart_policy: "no" | "on-failure" | "always" | "unless-stopped";
  gpu_device: string;
  response_mode: "sync" | "callback";
  callback_timeout_s: number;
  type_class_map: string;
  env_template: string;
}

/** 算法服务管理:列表 + 两步新增向导(调用与解析 → 节点配置)+ 日志与试跑校验。 */
export function ServiceManageView() {
  const [services, setServices] = useState<AlgorithmService[]>([]);
  const [models, setModels] = useState<ModelVersion[]>([]);
  const [nodes, setNodes] = useState<DeployNode[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [wizardOpen, setWizardOpen] = useState(false);
  const [editing, setEditing] = useState<AlgorithmService | null>(null);
  const [updateOpen, setUpdateOpen] = useState(false);
  const [updateResult, setUpdateResult] = useState<{ status: string; message: string; algorithm_path: string } | null>(null);
  // 详情抽屉:配置 / 部署日志(平台侧组包上传启动异常) / 容器日志(agent 侧 stdout)三个页签
  const [detailTarget, setDetailTarget] = useState<AlgorithmService | null>(null);
  const [detailTab, setDetailTab] = useState("config");
  const [deployLogText, setDeployLogText] = useState("");
  const [containerLogText, setContainerLogText] = useState("");
  const [detailLoading, setDetailLoading] = useState(false);
  const [validateTarget, setValidateTarget] = useState<AlgorithmService>();
  const [testDatasets, setTestDatasets] = useState<TestDataset[]>([]);

  const run = useCallback(async (action: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try { await action(); } catch (reason) { setError(reason instanceof Error ? reason.message : "操作失败，请稍后重试。"); } finally { setBusy(false); }
  }, []);

  const refresh = useCallback(async () => {
    await run(async () => {
      const [serviceItems, modelPage] = await Promise.all([api.listAlgorithmServices(), api.listModels()]);
      setServices(serviceItems);
      setModels(modelPage.items.filter((item) => item.format === "onnx" || item.format === "om"));
    });
  }, [run]);

  const refreshNodes = useCallback(async () => {
    await run(async () => setNodes(await api.listDeployNodes()));
  }, [run]);

  useEffect(() => { void refresh(); void refreshNodes(); }, [refresh, refreshNodes]);
  // creating/starting 状态轮询
  const hasPending = services.some((item) => item.status === "creating" || item.status === "starting");
  useEffect(() => {
    if (!hasPending) return;
    const timer = window.setInterval(() => {
      api.listAlgorithmServices().then(setServices).catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [hasPending]);

  /** 读取详情抽屉当前页签的日志;部署日志在平台库,容器日志来自 agent。 */
  const fetchDetailLogs = async (service: AlgorithmService, tab: string) => {
    setDetailLoading(true);
    try {
      if (tab === "deploy") {
        const result = await api.algorithmServiceDeployLogs(service.id);
        setDeployLogText(result.logs || "(暂无部署日志)");
      } else if (tab === "container") {
        const result = await api.algorithmServiceLogs(service.id);
        setContainerLogText(result.logs || "(空)");
      }
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "日志读取失败";
      if (tab === "deploy") setDeployLogText(`读取部署日志失败:${message}`);
      else setContainerLogText(`读取容器日志失败:${message}`);
    } finally {
      setDetailLoading(false);
    }
  };

  const openDetail = (service: AlgorithmService, tab: string) => {
    setDetailTarget(service);
    setDetailTab(tab);
    void fetchDetailLogs(service, tab);
  };

  const toggleService = async (service: AlgorithmService) => {
    await run(async () => {
      if (service.status === "running") await api.stopAlgorithmService(service.id);
      else await api.startAlgorithmService(service.id);
      await refresh();
      setNotice(service.status === "running" ? `「${service.name}」已停止` : `「${service.name}」启动指令已下发`);
    });
  };

  const removeService = async (service: AlgorithmService) => {
    await run(async () => {
      await api.deleteAlgorithmService(service.id);
      await refresh();
      setNotice(`「${service.name}」已删除`);
    });
  };

  const openValidate = async (service: AlgorithmService) => {
    setValidateTarget(service);
    const items = await api.listTestDatasets().catch(() => []);
    setTestDatasets(items);
  };

  const columns: TableProps<AlgorithmService>["columns"] = [
    {
      title: "服务名称",
      key: "name",
      render: (_, item) => (
        <div>
          <Typography.Text strong>{item.name}</Typography.Text>
          <div>
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              {models.find((model) => model.id === item.model_id)?.name ?? item.model_id}
            </Typography.Text>
          </div>
        </div>
      ),
    },
    { title: "Agent 节点", key: "node", width: 130, render: (_, item) => nodes.find((node) => node.id === item.node_id)?.name ?? item.node_id },
    {
      title: "接口地址",
      key: "endpoint",
      width: 240,
      render: (_, item) => (
        <Typography.Text copyable style={{ fontSize: 12 }}>
          {item.host ? `http://${item.host}:${item.port}` : item.request_config?.url_template}
        </Typography.Text>
      ),
    },
    {
      title: "状态",
      key: "status",
      width: 110,
      render: (_, item) => {
        const tag = STATUS_TAGS[item.status] ?? { color: "default", label: item.status };
        return (
          <Space size={4}>
            <AntdTag color={tag.color}>{tag.label}</AntdTag>
            {item.status === "failed" && (
              <AntdButton type="link" size="small" danger style={{ padding: 0, height: "auto", fontSize: 11 }} onClick={() => openDetail(item, "deploy")}>
                查看原因
              </AntdButton>
            )}
          </Space>
        );
      },
    },
    {
      title: "操作",
      key: "actions",
      width: 300,
      render: (_, item) => (
        <Space size={4}>
          <AntdButton type="link" size="small" onClick={() => openDetail(item, "config")}>详情</AntdButton>
          <AntdButton type="link" size="small" disabled={busy || item.status === "creating" || item.status === "starting" || item.status === "deleting"} onClick={() => { setEditing(item); setWizardOpen(true); void refreshNodes(); }}>编辑</AntdButton>
          <AntdButton type="link" size="small" disabled={busy || (item.status !== "running" && item.status !== "stopped" && item.status !== "failed")} onClick={() => void toggleService(item)}>
            {item.status === "running" ? "停止" : "启动"}
          </AntdButton>
          <AntdButton type="link" size="small" disabled={busy || item.status !== "running"} onClick={() => void openValidate(item)}>试跑校验</AntdButton>
          <AntdButton type="link" size="small" disabled={busy} onClick={() => openDetail(item, "container")}>日志</AntdButton>
          <Popconfirm title={`删除服务「${item.name}」？`} description="容器与部署目录会被清理,历史测试记录不受影响。" okText="删除" okButtonProps={{ danger: true }} cancelText="取消" onConfirm={() => void removeService(item)}>
            <AntdButton type="link" size="small" danger disabled={busy}>删除</AntdButton>
          </Popconfirm>
        </Space>
      ),
    },
  ];

  return (
    <main className="panel workspace-panel" style={{ padding: 20 }}>
      <Toast kind="error" message={error} onClose={() => setError("")} />
      <Toast kind="success" message={notice} onClose={() => setNotice("")} />
      <header style={{ marginBottom: 16 }}>
        <Typography.Title level={4} style={{ margin: 0 }}>算法测试 · 算法服务</Typography.Title>
        <Typography.Text type="secondary">把模型部署为远程 Agent 节点上的容器化 HTTP 服务,配置调用协议后供测试任务调用。</Typography.Text>
      </header>
      <div style={{ marginBottom: 16, display: "flex", justifyContent: "space-between" }}>
        <Space>
          <Typography.Text type="secondary">共 {services.length} 个服务 · {nodes.filter((node) => node.status === "online" && node.services_supported).length} 个节点可用</Typography.Text>
          <AntdButton size="small" icon={<ReloadOutlined />} disabled={busy} onClick={() => void refreshNodes()}>刷新节点</AntdButton>
          <AntdButton size="small" disabled={busy} onClick={() => { setUpdateOpen(true); setUpdateResult(null); }}>算法更新(附录N)</AntdButton>
        </Space>
        <AntdButton type="primary" disabled={busy} onClick={() => { setWizardOpen(true); void refreshNodes(); }}>新增服务</AntdButton>
      </div>
      {nodes.some((node) => node.status === "offline") && (
        <Alert type="warning" showIcon style={{ marginBottom: 12 }} title={`有 ${nodes.filter((node) => node.status === "offline").length} 个节点离线或版本过旧(需 compute-agent v0.5.0+,支持 /services)。`} />
      )}
      <Table<AlgorithmService>
        rowKey="id"
        columns={columns}
        dataSource={services}
        loading={busy && !services.length}
        pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }}
        locale={{ emptyText: "还没有算法服务,点击「新增服务」从模型部署" }}
      />

      <CreateServiceWizard
        open={wizardOpen}
        editing={editing}
        models={models}
        nodes={nodes}
        busy={busy}
        onClose={() => { setWizardOpen(false); setEditing(null); }}
        onCreated={async () => { setWizardOpen(false); setEditing(null); await refresh(); setNotice("服务创建成功,部署在后台执行,状态见列表。"); }}
        onSaved={async () => { setWizardOpen(false); setEditing(null); await refresh(); setNotice("服务已保存;若容器参数变化,重新部署在后台执行。"); }}
        onNotify={setNotice}
        onError={setError}
      />

      <AlgorithmUpdateModal
        open={updateOpen}
        models={models}
        busy={busy}
        onClose={() => setUpdateOpen(false)}
        onResult={setUpdateResult}
        onError={setError}
        result={updateResult}
      />

      <Drawer
        title={`服务详情 · ${detailTarget?.name ?? ""}`}
        open={Boolean(detailTarget)}
        onClose={() => setDetailTarget(null)}
        width={760}
      >
        {detailTarget && (
          <Tabs
            activeKey={detailTab}
            onChange={(key) => { setDetailTab(key); if (key !== "config") void fetchDetailLogs(detailTarget, key); }}
            items={[
              { key: "config", label: "配置", children: <ServiceConfigPanel service={detailTarget} models={models} nodes={nodes} /> },
              {
                key: "deploy",
                label: "部署日志",
                children: (
                  <div>
                    <Space style={{ marginBottom: 8 }}>
                      <AntdButton size="small" icon={<ReloadOutlined />} loading={detailLoading} onClick={() => void fetchDetailLogs(detailTarget, "deploy")}>刷新</AntdButton>
                      <Typography.Text type="secondary" style={{ fontSize: 12 }}>平台侧部署管线:组包/上传/启动/异常;容器拉取镜像与运行报错看「容器日志」</Typography.Text>
                    </Space>
                    <pre style={{ fontSize: 12, whiteSpace: "pre-wrap", maxHeight: "60vh", overflow: "auto", background: "#fafafa", padding: 12, borderRadius: 6 }}>{deployLogText || "(暂无部署日志)"}</pre>
                  </div>
                ),
              },
              {
                key: "container",
                label: "容器日志",
                children: (
                  <div>
                    <Space style={{ marginBottom: 8 }}>
                      <AntdButton size="small" icon={<ReloadOutlined />} loading={detailLoading} onClick={() => void fetchDetailLogs(detailTarget, "container")}>刷新</AntdButton>
                      <Typography.Text type="secondary" style={{ fontSize: 12 }}>容器内服务进程 stdout/stderr(镜像拉取、启动命令报错也在这里)</Typography.Text>
                    </Space>
                    <pre style={{ fontSize: 12, whiteSpace: "pre-wrap", maxHeight: "60vh", overflow: "auto", background: "#fafafa", padding: 12, borderRadius: 6 }}>{containerLogText || "(空)"}</pre>
                  </div>
                ),
              },
            ]}
          />
        )}
      </Drawer>

      {validateTarget && (
        <ValidateModal
          service={validateTarget}
          testDatasets={testDatasets}
          onClose={() => setValidateTarget(undefined)}
        />
      )}
    </main>
  );
}

/** 服务详情「配置」页签:部署配置 + 调用与解析的只读展示。 */
function ServiceConfigPanel({ service, models, nodes }: { service: AlgorithmService; models: ModelVersion[]; nodes: DeployNode[] }) {
  const dc = service.deploy_config || {};
  const rc = service.request_config || {};
  const pc = service.parse_config || {};
  const tag = STATUS_TAGS[service.status] ?? { color: "default", label: service.status };
  const envEntries = Object.entries(dc.env || {});
  const typeClassMapEntries = Object.entries(pc.type_class_map || {});
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <Descriptions
        size="small"
        bordered
        column={2}
        labelStyle={{ width: 110 }}
        items={[
          { key: "status", label: "状态", children: <AntdTag color={tag.color}>{tag.label}</AntdTag> },
          { key: "model", label: "模型", children: models.find((model) => model.id === service.model_id)?.name ?? service.model_id },
          { key: "node", label: "Agent 节点", children: nodes.find((node) => node.id === service.node_id)?.name ?? service.node_id },
          { key: "endpoint", label: "接口地址", children: service.host ? `http://${service.host}:${service.port}` : (rc.url_template ?? "-") },
          { key: "base_image", label: "基础镜像", children: dc.base_image || "-" },
          { key: "container_name", label: "容器名", children: dc.container_name || "-" },
          { key: "ports", label: "端口(宿主:容器)", children: `${service.port ?? "-"} : ${dc.container_port ?? "-"}` },
          { key: "start_cmd", label: "启动命令", children: dc.start_cmd || "(镜像默认 ENTRYPOINT)" },
          { key: "model_dir", label: "模型目录", children: dc.model_target_dir || "models/<tag>(工程默认)" },
          { key: "restart", label: "重启策略", children: dc.restart_policy || "no" },
          { key: "gpu", label: "GPU 设备", children: dc.gpu_device || "不限制" },
          { key: "health", label: "健康超时", children: `${dc.health_timeout_s ?? 120}s` },
          { key: "mode", label: "响应模式", children: dc.response_mode === "callback" ? "异步回调(附录N)" : "同步" },
          { key: "created", label: "创建时间", children: service.created_at ? new Date(service.created_at).toLocaleString() : "-" },
          { key: "health_at", label: "最近健康检查", children: service.last_health_at ? new Date(service.last_health_at).toLocaleString() : "尚未探测" },
          { key: "health_error", label: "最近错误", span: 2, children: service.last_health_error ? <Typography.Text type="danger">{service.last_health_error}</Typography.Text> : "-" },
        ]}
      />
      <Descriptions
        size="small"
        bordered
        column={1}
        labelStyle={{ width: 110 }}
        title="调用与解析"
        items={[
          { key: "url", label: "接口地址模板", children: <Typography.Text copyable>{rc.url_template ?? "-"}</Typography.Text> },
          { key: "body", label: "请求体模板", children: rc.body_template ? <pre style={{ margin: 0, fontSize: 12, whiteSpace: "pre-wrap" }}>{JSON.stringify(rc.body_template, null, 2)}</pre> : "(空)" },
          { key: "root", label: "解析列表根", children: pc.root_path || "-" },
          { key: "paths", label: "字段路径", children: `类别 ${pc.label_path ?? "label"} · 分数 ${pc.score_path ?? "score"} · 框 ${pc.bbox_path ?? "bbox"}(${pc.bbox_format ?? "xyxy"})` },
          { key: "map", label: "类别映射", children: typeClassMapEntries.length ? typeClassMapEntries.map(([key, value]) => `${key}=${value}`).join("  ") : "无(同步模式用 label_path)" },
          { key: "env", label: "环境变量", children: envEntries.length ? envEntries.map(([key, value]) => `${key}=${value}`).join("\n") : "无" },
        ]}
      />
    </div>
  );
}

function CreateServiceWizard({ open, editing, models, nodes, busy, onClose, onCreated, onSaved, onNotify, onError }: {
  open: boolean;
  editing: AlgorithmService | null;
  models: ModelVersion[];
  nodes: DeployNode[];
  busy: boolean;
  onClose: () => void;
  onCreated: () => Promise<void>;
  onSaved: () => Promise<void>;
  onNotify: (message: string) => void;
  onError: (message: string) => void;
}) {
  const [step, setStep] = useState(0); // 0 = 节点与容器配置, 1 = 调用与解析
  const [form] = Form.useForm<WizardValues>();
  const [precheck, setPrecheck] = useState<ServicePrecheckResult | null>(null);
  const [precheckBusy, setPrecheckBusy] = useState(false);
  const [sampleResponse, setSampleResponse] = useState('{"detections": [{"label": "crack", "score": 0.92, "bbox": [96, 110, 220, 150]}]}');
  const [parsedPreview, setParsedPreview] = useState<string>("");
  const [nodeImages, setNodeImages] = useState<Array<{ name: string; id: string; size: string }>>([]);
  const [imagesLoading, setImagesLoading] = useState(false);
  const [treeData, setTreeData] = useState<unknown>(null);
  const [pickedPath, setPickedPath] = useState("");
  const [modelSource, setModelSource] = useState<"platform" | "upload">("platform");
  const [uploading, setUploading] = useState(false);
  const [uploadedModel, setUploadedModel] = useState<{ id: string; name: string; version: string; format: string } | null>(null);
  // 上次自动生成的接口地址默认值;用于判断用户是否自定义过 url_template
  const lastUrlDefault = useRef(URL_TEMPLATE_DEFAULT);

  useEffect(() => {
    if (!open) {
      setStep(0);
      setPrecheck(null);
      setParsedPreview("");
      setTreeData(null);
      setPickedPath("");
      setModelSource("platform");
      setUploadedModel(null);
      lastUrlDefault.current = URL_TEMPLATE_DEFAULT;
      form.resetFields();
      return;
    }
    // 编辑模式:用服务现有配置回填表单(编辑只能换平台已有模型,不提供本地上传)
    if (editing) {
      const rc = editing.request_config || ({} as AlgorithmService["request_config"]);
      const pc = editing.parse_config || ({} as AlgorithmService["parse_config"]);
      const dc = editing.deploy_config || ({} as AlgorithmService["deploy_config"]);
      form.setFieldsValue({
        name: editing.name,
        model_id: editing.model_id,
        node_id: editing.node_id,
        base_image: dc.base_image ?? "",
        host_port: editing.port ?? dc.host_port ?? null,
        container_port: dc.container_port ?? 20012,
        start_cmd: dc.start_cmd ?? "",
        model_target_dir: dc.model_target_dir ?? "",
        health_timeout_s: dc.health_timeout_s ?? 120,
        restart_policy: dc.restart_policy ?? "no",
        gpu_device: dc.gpu_device ?? "",
        response_mode: dc.response_mode ?? "sync",
        callback_timeout_s: dc.callback_timeout_s ?? 120,
        url_template: rc.url_template || URL_TEMPLATE_DEFAULT,
        body_template: rc.body_template ? JSON.stringify(rc.body_template, null, 2) : "",
        root_path: pc.root_path || "$.detections[*]",
        label_path: pc.label_path || "label",
        score_path: pc.score_path || "score",
        bbox_path: pc.bbox_path || "bbox",
        bbox_format: pc.bbox_format || "xyxy",
        type_class_map: Object.entries(pc.type_class_map ?? {}).map(([key, value]) => `${key}=${value}`).join("\n"),
        env_template: Object.entries(dc.env ?? {}).map(([key, value]) => `${key}=${value}`).join("\n"),
      });
      setModelSource("platform");
      lastUrlDefault.current = String(rc.url_template || URL_TEMPLATE_DEFAULT);
      if (editing.node_id) {
        setNodeImages([]);
        setImagesLoading(true);
        api.listDeployNodeImages(editing.node_id)
          .then((result) => setNodeImages(result.images || []))
          .catch(() => setNodeImages([]))
          .finally(() => setImagesLoading(false));
      }
    }
  }, [open, editing, form]);

  const runPrecheck = async () => {
    setPrecheckBusy(true);
    try {
      await form.validateFields(["model_id", "node_id", "base_image"]);
      // 本地上传模式下 model_id 的 Form.Item 未挂载,validateFields 不校验也不回带,必须从 store 取
      const store = form.getFieldsValue(true) as Partial<WizardValues>;
      const missing = REQUIRED_KEYS.filter(([key]) => !String(store[key] ?? "").trim());
      if (missing.length) {
        onError(`请先完成必填项:${missing.map(([, label]) => label).join("、")}`);
        return;
      }
      const result = await api.precheckAlgorithmService({
        model_id: String(store.model_id),
        node_id: String(store.node_id),
        base_image: String(store.base_image),
        port: store.host_port ?? null,
      });
      setPrecheck(result);
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : (reason as { message?: string })?.message || "预检失败");
    } finally {
      setPrecheckBusy(false);
    }
  };

  /** 用样例 JSON 本地模拟解析预览(不上传,格式对齐后端 parse_detections)。 */
  const previewParsing = () => {
    try {
      const sample = JSON.parse(sampleResponse);
      const values = form.getFieldsValue();
      const rows = resolvePath(sample, values.root_path || "$");
      const detections = rows.map((row: unknown) => {
        if (typeof row !== "object" || row === null) return null;
        const record = row as Record<string, unknown>;
        return {
          label: String(resolvePath(record, values.label_path || "label")[0] ?? ""),
          score: resolvePath(record, values.score_path || "score")[0],
          bbox: resolvePath(record, values.bbox_path || "bbox")[0],
        };
      }).filter(Boolean);
      setParsedPreview(JSON.stringify(detections, null, 2));
      onNotify(`解析预览:提取到 ${detections.length} 个目标`);
    } catch {
      onError("样例 JSON 或路径不合法,请检查。");
    }
  };

  /** 对象树点选 → 自动生成 JSONPath 填入解析字段。 */
  const applyPick = (target: "root" | "label" | "score" | "bbox") => {
    if (!pickedPath) return;
    if (target === "root") {
      // 指向数组元素或数组本身 → 列表根 = 父数组加 [*]
      let root = pickedPath.replace(/\[\d+\]$/, "[*]");
      if (!/\[\*\]$/.test(root)) root = `${root}[*]`;
      form.setFieldValue("root_path", root);
      setTreeData(treeData); // 保持树
      onNotify(`列表根已设为 ${root}`);
      return;
    }
    // 叶子相对路径:去掉 root 前缀后的属性链
    const strip = (path: string) => path.replace(/^\$?\.?/, "").replace(/\[\d+\]/g, "").replace(/\[\*\]/g, "");
    const rootChain = strip(String(form.getFieldValue("root_path") || "")).split(".").filter(Boolean);
    let chain = strip(pickedPath).split(".").filter(Boolean);
    // 去掉与列表根相同的前缀(root 行内不再有 detections 这一层)
    let index = 0;
    while (index < rootChain.length && index < chain.length && rootChain[index] === chain[index]) index += 1;
    if (index === 0 && rootChain.length > 0 && chain.length > rootChain.length) {
      // root 可能是 [*] 索引形式无法前缀匹配:回退用完整相对链的最后 rootDepth+1 段
      chain = chain.slice(Math.max(0, chain.length - rootChain.length - 1));
    } else {
      chain = chain.slice(index);
    }
    const relative = chain.join(".");
    form.setFieldValue(`${target}_path`, relative || pickedPath);
    onNotify(`${target === "label" ? "类别" : target === "score" ? "分数" : "框"}路径已设为 ${relative || pickedPath}`);
  };

  const submit = async () => {
    // validateFields 只返回挂载字段(本地上传模式的 model_id 不在其中),以 store 全量值打底
    const values = { ...form.getFieldsValue(true), ...(await form.validateFields()) } as WizardValues;
    let bodyTemplate: Record<string, unknown> | null = null;
    if (values.body_template?.trim()) {
      try {
        bodyTemplate = JSON.parse(values.body_template);
      } catch {
        onError("请求体模板不是合法 JSON。");
        return;
      }
    }
    // 环境变量:KEY=VALUE 逐行解析;{{container_port}} 引用容器端口
    const env: Record<string, string> = {};
    for (const line of (values.env_template || "").split("\n")) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const separator = trimmed.indexOf("=");
      if (separator <= 0) {
        onError(`环境变量格式不合法(需要 KEY=VALUE):${trimmed}`);
        return;
      }
      const key = trimmed.slice(0, separator).trim();
      const value = trimmed.slice(separator + 1)
        .replace(/\{\{container_port\}\}/g, String(values.container_port ?? values.host_port ?? 20012))
        .trim();
      env[key] = value;
    }
    // 附录N 回调模式:type=类别名 逐行解析;比对前把服务报文 type 翻译成测试数据集的类别名
    const typeClassMap: Record<string, string> = {};
    for (const line of (values.type_class_map || "").split("\n")) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const separator = trimmed.indexOf("=");
      if (separator <= 0) {
        onError(`类别映射格式不合法(需要 type=类别名):${trimmed}`);
        return;
      }
      const key = trimmed.slice(0, separator).trim();
      typeClassMap[key] = trimmed.slice(separator + 1).trim();
    }
    try {
      const deployConfig = {
        base_image: String(values.base_image ?? "").trim(),
        // 编辑时沿用原容器名(节点/镜像变化也不改名),新建由后端生成
        container_name: editing?.deploy_config?.container_name ?? "",
        container_port: values.container_port ?? null,
        host_port: values.host_port ?? null,
        start_cmd: (values.start_cmd || "").trim(),
        model_target_dir: (values.model_target_dir || "").trim(),
        health_timeout_s: values.health_timeout_s ?? 120,
        restart_policy: values.restart_policy ?? "no",
        gpu_device: values.gpu_device?.trim() || null,
        response_mode: values.response_mode ?? "sync",
        callback_timeout_s: values.callback_timeout_s ?? 120,
        // 向导不编辑该映射,编辑时沿用原值
        task_type_map: editing?.deploy_config?.task_type_map ?? {},
        env,
      };
      if (editing) {
        await api.updateAlgorithmService(editing.id, {
          name: values.name,
          model_id: values.model_id,
          node_id: values.node_id,
          request_config: { method: "POST", url_template: values.url_template, headers: { "Content-Type": "application/json" }, body_template: bodyTemplate },
          parse_config: {
            root_path: values.root_path || "$.detections[*]",
            label_path: values.label_path || "label",
            score_path: values.score_path || "score",
            bbox_path: values.bbox_path || "bbox",
            bbox_format: values.bbox_format ?? "xyxy",
            type_class_map: typeClassMap,
          },
          deploy_config: deployConfig,
        });
        await onSaved();
        return;
      }
      await api.createAlgorithmService({
        name: values.name,
        model_id: values.model_id,
        node_id: values.node_id,
        request_config: { method: "POST", url_template: values.url_template, headers: { "Content-Type": "application/json" }, body_template: bodyTemplate },
        parse_config: {
          root_path: values.root_path || "$.detections[*]",
          label_path: values.label_path || "label",
          score_path: values.score_path || "score",
          bbox_path: values.bbox_path || "bbox",
          bbox_format: values.bbox_format ?? "xyxy",
          type_class_map: typeClassMap,
        },
        deploy_config: deployConfig,
      });
      await onCreated();
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : editing ? "保存失败" : "创建失败");
    }
  };

  const onlineNodes = nodes.filter((node) => node.status === "online" && node.services_supported);
  const selectedNode = onlineNodes.find((node) => node.id === form.getFieldValue("node_id"));

  /** 接口地址默认值:代入上一步的部署节点 IP 与宿主端口(显式填写或预检分配);端口未知时退回占位符。 */
  const defaultUrlTemplate = () => {
    let host = "";
    try {
      host = selectedNode ? new URL(selectedNode.url).hostname : "";
    } catch {
      host = "";
    }
    const port = form.getFieldValue("host_port") ?? precheck?.port ?? null;
    return host && port ? `http://${host}:${port}/picAnalyse` : URL_TEMPLATE_DEFAULT;
  };

  /** 进入调用与解析步骤:默认地址跟随上一步的节点/端口刷新,但用户已自定义的不覆盖。 */
  const goToParseStep = () => {
    const next = defaultUrlTemplate();
    const current = String(form.getFieldValue("url_template") || "");
    if (!current || current === lastUrlDefault.current) form.setFieldValue("url_template", next);
    lastUrlDefault.current = next;
    setStep(1);
  };

  /** 开始部署:实时重跑预检(节点可达/端口/镜像白名单),通过才提交;不再依赖第一步是否手动预检过。 */
  const precheckThenSubmit = async () => {
    setPrecheckBusy(true);
    try {
      try {
        await form.validateFields(["model_id", "node_id", "base_image"]);
      } catch {
        setStep(0); // 已挂载的必填项缺失:回第一步,antd 在对应字段上标红
        return;
      }
      // 本地上传模式下 model_id 的 Form.Item 未挂载,validateFields 不校验也不回带,必须从 store 取
      const store = form.getFieldsValue(true) as Partial<WizardValues>;
      const missing = REQUIRED_KEYS.filter(([key]) => !String(store[key] ?? "").trim());
      if (missing.length) {
        setStep(0);
        onError(`请先完成必填项:${missing.map(([, label]) => label).join("、")}`);
        return;
      }
      const result = await api.precheckAlgorithmService({
        model_id: String(store.model_id),
        node_id: String(store.node_id),
        base_image: String(store.base_image),
        port: store.host_port ?? null,
      });
      setPrecheck(result);
      if (!result.ok) {
        onError(`预检未通过:${result.issues.map((issue) => issue.message).join(";")}`);
        return;
      }
      await submit();
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : (reason as { message?: string })?.message || "预检失败");
    } finally {
      setPrecheckBusy(false);
    }
  };

  return (
    <Modal
      title={editing ? "编辑算法服务" : "新增算法服务"}
      open={open}
      onCancel={onClose}
      width={800}
      footer={null}
      destroyOnHidden
    >
      <Steps
        size="small"
        current={step}
        items={[{ title: "节点与容器配置" }, { title: "调用与解析" }]}
        style={{ marginBottom: 20 }}
      />
      <Form
        form={form}
        layout="vertical"
        onValuesChange={(changed) => {
          if (changed.node_id) {
            setNodeImages([]);
            setImagesLoading(true);
            api.listDeployNodeImages(String(changed.node_id))
              .then((result) => setNodeImages(result.images || []))
              .catch(() => setNodeImages([]))
              .finally(() => setImagesLoading(false));
          }
        }}
        initialValues={{
          url_template: URL_TEMPLATE_DEFAULT,
          root_path: "$.detections[*]",
          label_path: "label",
          score_path: "score",
          bbox_path: "bbox",
          bbox_format: "xyxy",
          health_timeout_s: 120,
          restart_policy: "no",
          container_port: 20012,
          response_mode: "sync",
          callback_timeout_s: 120,
          model_target_dir: "",
          env_template: "SERVER_PORT={{container_port}}\nTZ=Asia/Shanghai\nPYTHONUNBUFFERED=1",
        }}>
        {/* 两步都保持挂载、仅切换显示:antd v6 的 validateFields/getFieldsValue 只覆盖
            挂载字段,卸载另一步会让 submit 拿不到 name/model_id 等第一步的值 */}
        <div style={{ display: step === 0 ? undefined : "none" }}>
          <>
            <Form.Item name="name" label="服务名称" rules={[{ required: true, message: "请输入名称" }]}>
              <AntdInput placeholder="例如:crack-detect-v3" autoFocus />
            </Form.Item>
            {!editing && (
              <Form.Item label="模型文件来源">
                <Segmented
                  value={modelSource}
                  onChange={(value) => setModelSource(value as "platform" | "upload")}
                  options={[
                    { value: "platform", label: "平台选择" },
                    { value: "upload", label: "本地上传" },
                  ]}
                />
              </Form.Item>
            )}
            {modelSource === "platform" ? (
            <Form.Item name="model_id" label="算法模型(仅 ONNX / OM 可部署)" rules={[{ required: true, message: "请选择模型" }]}>
              <AntdSelect
                placeholder={models.length ? "选择模型" : "没有可部署的模型(PT 请先导出 ONNX)"}
                disabled={!models.length}
                options={models.map((model) => ({ value: model.id, label: `${model.name} · ${model.version} · ${model.format.toUpperCase()}` }))}
              />
            </Form.Item>
            ) : (
              <ModelUploadPanel
                uploading={uploading}
                uploadedModel={uploadedModel}
                onUpload={async (file, name, version, taskType) => {
                  setUploading(true);
                  try {
                    const created = await api.uploadModelForService(file, name, version, taskType);
                    setUploadedModel(created);
                    form.setFieldValue("model_id", created.id);
                    onNotify(`模型「${created.name} ${created.version}」已上传注册(${created.format.toUpperCase()}),已选为本服务的模型。`);
                    return created;
                  } catch (reason) {
                    onError(reason instanceof Error ? reason.message : "模型上传失败");
                    return null;
                  } finally {
                    setUploading(false);
                  }
                }}
              />
            )}
            <Form.Item name="node_id" label="服务器节点(Agent)" rules={[{ required: true, message: "请选择节点" }]}>
              <AntdSelect
                placeholder={onlineNodes.length ? "选择节点" : "没有可用节点(需在线且 agent ≥ v0.5.1)"}
                disabled={!onlineNodes.length}
                options={onlineNodes.map((node) => ({ value: node.id, label: `${node.name} · ${node.url}` }))}
              />
            </Form.Item>
            <Flex gap={8}>
              <Form.Item
                name="base_image"
                label="基础运行镜像(下拉为本节点已安装的镜像,可手动输入)"
                style={{ flex: 1 }}
                rules={[{ required: true, message: "请选择或输入镜像" }]}
              >
                <AutoComplete
                  placeholder={imagesLoading ? "正在获取节点镜像…" : nodeImages.length ? "选择已安装的镜像" : "节点无已列出镜像,手动输入"}
                  options={nodeImages.map((image) => ({ value: image.name, label: `${image.name}(${image.size})` }))}
                  filterOption={(input, option) => String(option?.value ?? "").toLowerCase().includes(input.toLowerCase())}
                  getPopupContainer={(trigger) => trigger.parentNode as HTMLElement}
                />
              </Form.Item>
              <Form.Item name="gpu_device" label="GPU 设备(可空)" style={{ width: 160 }}>
                <AntdInput placeholder="0 / 0,1 / all" />
              </Form.Item>
            </Flex>
            <Typography.Text type="secondary" style={{ fontSize: 12, display: "block", marginBottom: 8 }}>
              {selectedNode ? `节点 ${selectedNode.name}${nodeImages.length ? ` · 共 ${nodeImages.length} 个本地镜像(离线环境不会自动拉取)` : " · 未获取到镜像列表,可手动输入"}` : "选择节点后自动加载该节点已安装的镜像。"}
            </Typography.Text>
            <Flex gap={8}>
              <Form.Item name="host_port" label="宿主端口(留空自动分配)" style={{ width: 200 }}>
                <InputNumber min={1} max={65535} style={{ width: "100%" }} placeholder="自动" />
              </Form.Item>
              <Form.Item name="container_port" label="容器端口" style={{ width: 160 }}>
                <InputNumber min={1} max={65535} style={{ width: "100%" }} />
              </Form.Item>
              <Form.Item name="health_timeout_s" label="健康超时(秒)" style={{ width: 140 }}>
                <InputNumber min={1} max={3600} style={{ width: "100%" }} />
              </Form.Item>
              <Form.Item name="restart_policy" label="重启策略" style={{ width: 160 }}>
                <AntdSelect options={[
                  { value: "no", label: "no" },
                  { value: "on-failure", label: "on-failure" },
                  { value: "always", label: "always" },
                ]} />
              </Form.Item>
            </Flex>
            <Form.Item
              name="start_cmd"
              label="启动命令(可空)"
              tooltip="留空 = 使用镜像自带 ENTRYPOINT(如 goldwind runtime 镜像);填写则以 sh -c 执行,如 arm 版镜像需显式 bash /entrypoint/entrypoint.sh"
            >
              <AntdInput placeholder="留空用镜像 ENTRYPOINT;或如 bash /entrypoint/entrypoint.sh" />
            </Form.Item>
            <Form.Item
              name="model_target_dir"
              label="模型在容器内的目录(可空)"
              tooltip="相对 /workspace(common_service_onnx)的目录;留空 = 工程默认规则 models/<自动tag>,om/onnx 文件会被放到该目录并命名 model.om/model.onnx"
            >
              <AntdInput placeholder="留空 = 默认 models/<tag>;可填如 models/crack_v3" />
            </Form.Item>
            <Form.Item name="env_template" label="环境变量(每行 KEY=VALUE,如 SERVER_PORT/TZ/FTP_*)">
              <AntdInput.TextArea rows={4} placeholder={"SERVER_PORT={{container_port}}\nTZ=Asia/Shanghai\nFTP_HOST=10.x.x.x"} />
            </Form.Item>
            {precheck && (
              <Alert
                type={precheck.ok ? "success" : "error"}
                showIcon
                style={{ marginBottom: 12 }}
                title={precheck.ok ? `预检通过${precheck.port ? `,将使用端口 ${precheck.port}` : ""}` : "预检未通过"}
                description={precheck.issues.length ? (
                  <ul style={{ margin: 0, paddingLeft: 16 }}>{precheck.issues.map((issue) => <li key={issue.code}>{issue.message}</li>)}</ul>
                ) : undefined}
              />
            )}
            <Space style={{ marginTop: 4 }}>
              <AntdButton loading={precheckBusy} onClick={() => void runPrecheck()}>启动预检</AntdButton>
              <AntdButton type="primary" onClick={() => goToParseStep()}>下一步:调用与解析</AntdButton>
            </Space>
          </>
        </div>
        <div style={{ display: step === 1 ? undefined : "none" }}>
          <>
            <Alert type="info" showIcon style={{ marginBottom: 12 }} title={<>占位符:{PLACEHOLDER_HELP.map(([token, desc]) => <AntdTag key={token} style={{ marginInlineEnd: 4 }}>{token} {desc}</AntdTag>)}</>} />
            <Form.Item
              name="url_template"
              label="接口地址模板"
              rules={[{ required: true, message: "请输入 URL 模板" }]}
              extra="默认已代入上一步的节点 IP 与宿主端口;也可改回占位符 {{host}}(节点 IP)/{{port}}(宿主端口),调用时由系统解析"
            >
              <AntdInput placeholder="http://{{host}}:{{port}}/picAnalyse" />
            </Form.Item>
            <Form.Item name="body_template" label="请求体模板(JSON,占位符逐张替换;未匹配字段会被跳过)">
              <AntdInput.TextArea rows={6} placeholder={'{\n  "requestId": "{{request_id}}",\n  "requestHostIp": "{{callback_host}}",\n  "requestHostPort": "{{callback_port}}",\n  "objectList": [{ "objectId": "{{object_id}}", "imageUrlList": ["{{image_url}}"] }]\n}'} />
            </Form.Item>
            <Flex gap={8} align="end">
              <Form.Item
                name="response_mode"
                label="响应模式"
                style={{ width: 260 }}
                tooltip="同步 = 响应体即检测结果;异步 = 国网规约(附录N):picAnalyse 仅应答,结果由服务回调平台 picAnalyseRetNotify"
              >
                <AntdSelect options={[
                  { value: "sync", label: "同步(响应体即结果)" },
                  { value: "callback", label: "异步(国网规约)" },
                ]} />
              </Form.Item>
              <Form.Item noStyle shouldUpdate={(prev, next) => prev.response_mode !== next.response_mode}>
                {({ getFieldValue }) => getFieldValue("response_mode") === "callback" ? (
                  <Form.Item name="callback_timeout_s" label="回调等待超时(秒)" style={{ width: 180 }}>
                    <InputNumber min={1} max={3600} style={{ width: "100%" }} />
                  </Form.Item>
                ) : null}
              </Form.Item>
            </Flex>
            {/* 附录N 回调的 type 常为编码,比对前映射成测试数据集的类别名;同步模式类别直接取 label_path,无需映射 */}
            <Form.Item noStyle shouldUpdate={(prev, next) => prev.response_mode !== next.response_mode}>
              {({ getFieldValue }) => getFieldValue("response_mode") === "callback" ? (
                <Form.Item
                  name="type_class_map"
                  label="类别映射(每行 type=类别名)"
                  tooltip="附录N 结果的 type 字段常为编码(如 2001),测试比对前按此映射转为测试数据集的类别名;未映射的 type 用原文参与比对。"
                  extra="类别权威来源是测试数据集的标注,这里只负责把服务报文里的 type 翻译成与标注一致的类别名。"
                >
                  <AntdInput.TextArea rows={3} placeholder={"2001=裂缝\n2002=锈蚀"} />
                </Form.Item>
              ) : null}
            </Form.Item>
            <Form.Item label="服务返回样例(粘贴后点「解析对象树」,再点击树上的属性自动生成 JSONPath)">
              <AntdInput.TextArea rows={4} value={sampleResponse} onChange={(event) => setSampleResponse(event.target.value)} />
            </Form.Item>
            <Space style={{ marginBottom: 8 }}>
              <AntdButton onClick={() => {
                try {
                  setTreeData(JSON.parse(sampleResponse));
                  setPickedPath("");
                } catch {
                  onError("样例 JSON 不合法,请检查。");
                }
              }}>解析对象树</AntdButton>
              <AntdButton onClick={previewParsing}>解析预览</AntdButton>
            </Space>
            {treeData !== null && (
              <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: 8, marginBottom: 12, maxHeight: 220, overflow: "auto" }}>
                <JsonTreeView data={treeData} selectedPath={pickedPath} onSelect={setPickedPath} />
              </div>
            )}
            {pickedPath && (
              <Space wrap style={{ marginBottom: 12 }}>
                <AntdTag color="blue">{pickedPath}</AntdTag>
                <AntdButton size="small" onClick={() => applyPick("root")}>设为列表根</AntdButton>
                <AntdButton size="small" onClick={() => applyPick("label")}>设为类别</AntdButton>
                <AntdButton size="small" onClick={() => applyPick("score")}>设为分数</AntdButton>
                <AntdButton size="small" onClick={() => applyPick("bbox")}>设为框</AntdButton>
              </Space>
            )}
            <Typography.Text type="secondary" style={{ display: "block", marginBottom: 8 }}>返回结果解析(JSONPath 绑定,可由对象树点选生成)</Typography.Text>
            <Flex gap={8}>
              <Form.Item name="root_path" style={{ flex: 1 }}><AntdInput addonBefore="列表根" /></Form.Item>
              <Form.Item name="label_path" style={{ width: 150 }}><AntdInput addonBefore="类别" /></Form.Item>
              <Form.Item name="score_path" style={{ width: 150 }}><AntdInput addonBefore="分数" /></Form.Item>
            </Flex>
            <Flex gap={8}>
              <Form.Item name="bbox_path" style={{ flex: 1 }}><AntdInput addonBefore="框" /></Form.Item>
              <Form.Item name="bbox_format" style={{ width: 200 }}>
                <AntdSelect options={[
                  { value: "xyxy", label: "xyxy(左上+右下)" },
                  { value: "xywh_topleft", label: "xywh(左上+宽高)" },
                  { value: "xywh_center", label: "xywh(中心+宽高)" },
                ]} />
              </Form.Item>
            </Flex>
            {parsedPreview && <pre style={{ background: "#f6f8fa", padding: 8, borderRadius: 6, fontSize: 12, maxHeight: 140, overflow: "auto" }}>{parsedPreview}</pre>}
            <Space style={{ marginTop: 12 }}>
              <AntdButton onClick={() => setStep(0)}>上一步</AntdButton>
              <AntdButton type="primary" loading={precheckBusy} disabled={busy} onClick={() => void precheckThenSubmit()}>{editing ? "保存" : "开始部署"}</AntdButton>
            </Space>
          </>
        </div>
      </Form>
    </Modal>
  );
}

/** JSON 对象树:递归渲染样例响应,点击任意属性生成并选中其 JSONPath。 */
function JsonTreeView({ data, selectedPath, onSelect, depth = 0 }: { data: unknown; selectedPath: string; onSelect: (path: string) => void; depth?: number }) {
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());

  const toggle = (path: string) => {
    setCollapsed((current) => {
      const next = new Set(current);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  };

  const renderValue = (key: string, value: unknown, path: string, level: number) => {
    const isObject = value !== null && typeof value === "object";
    const summary = isObject
      ? Array.isArray(value) ? `Array(${value.length})` : `Object(${Object.keys(value as Record<string, unknown>).length})`
      : JSON.stringify(value);
    const isSelected = selectedPath === path;
    return (
      <div key={key} style={{ paddingLeft: level * 14 }}>
        <div
          style={{
            display: "flex", alignItems: "center", gap: 6, padding: "1px 4px", borderRadius: 4, cursor: "pointer",
            background: isSelected ? "#e6f4ff" : undefined,
            fontWeight: isSelected ? 600 : undefined,
          }}
          onClick={() => onSelect(path)}
        >
          {isObject && (
            <span
              onClick={(event) => { event.stopPropagation(); toggle(path); }}
              style={{ cursor: "pointer", userSelect: "none", width: 14, color: "#2563eb" }}
              aria-label={collapsed.has(path) ? "展开" : "折叠"}
            >
              {collapsed.has(path) ? "▸" : "▾"}
            </span>
          )}
          {!isObject && <span style={{ width: 14 }} />}
          <Typography.Text style={{ fontSize: 12 }} strong>{key}</Typography.Text>
          <Typography.Text type="secondary" style={{ fontSize: 12 }} ellipsis>{summary}</Typography.Text>
        </div>
        {isObject && !collapsed.has(path) && level < 6 && (
          <div>
            {Array.isArray(value)
              ? value.map((item, index) => renderValue(`[${index}]`, item, `${path}[${index}]`, level + 1))
              : Object.entries(value as Record<string, unknown>).map(([childKey, child]) => renderValue(childKey, child, path === "$" ? `$.${childKey}` : `${path}.${childKey}`, level + 1))}
          </div>
        )}
      </div>
    );
  };

  return <div>{renderValue("$", data, "$", 0)}</div>;
}

/** 与后端 jsonpath_query 对齐的本地路径解析($.a.b / [n] / [*] 子集)。 */
function resolvePath(data: unknown, path: string): unknown[] {
  const cleaned = path.trim().replace(/^\$/, "");
  if (!cleaned) return [data];
  const tokens = cleaned.match(/(\.?[A-Za-z_][\w-]*|\[\d+\]|\[\*\])/g) ?? [];
  let current: unknown[] = [data];
  for (const token of tokens) {
    if (token.startsWith("[")) {
      if (token === "[*]") {
        current = current.flatMap((item) => (Array.isArray(item) ? item : []));
      } else {
        const index = Number(token.slice(1, -1));
        current = current.filter(Array.isArray).map((item) => item[index]).filter((item) => item !== undefined);
      }
    } else {
      const key = token.replace(/^\./, "");
      current = current.flatMap((item) => (item && typeof item === "object" && key in (item as Record<string, unknown>) ? [(item as Record<string, unknown>)[key]] : []));
    }
  }
  return current;
}

function ValidateModal({ service, testDatasets, onClose }: { service: AlgorithmService; testDatasets: TestDataset[]; onClose: () => void }) {
  const [datasetId, setDatasetId] = useState<string>();
  const [images, setImages] = useState<TestImage[]>([]);
  const [imageId, setImageId] = useState<string>();
  const [result, setResult] = useState<ServiceValidateResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!datasetId) return;
    api.listTestImagesPage(datasetId, 0, 50).then((page) => {
      setImages(page.items);
      setImageId(page.items[0]?.id);
    }).catch(() => setImages([]));
  }, [datasetId]);

  const runValidate = async () => {
    if (!datasetId || !imageId) return;
    setBusy(true);
    setError("");
    try {
      setResult(await api.validateAlgorithmService(service.id, { test_dataset_id: datasetId, image_id: imageId }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "试跑失败");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      title={`试跑校验 · ${service.name}`}
      open
      onCancel={onClose}
      footer={<AntdButton type="primary" loading={busy} disabled={!datasetId || !imageId} onClick={() => void runValidate()}>执行试跑</AntdButton>}
      width={720}
      destroyOnHidden
    >
      <Alert type="info" showIcon style={{ marginBottom: 12 }} title="选一张测试集图片走完整链路:上传 FTP → 渲染请求 → 真实调用 → 解析 → 与预期标注比对。" />
      <Flex gap={12} style={{ marginBottom: 12 }}>
        <AntdSelect
          style={{ flex: 1 }}
          placeholder="选择测试数据集"
          value={datasetId}
          onChange={(value) => { setDatasetId(value); setResult(null); }}
          options={testDatasets.map((item) => ({ value: item.id, label: `${item.name}(${item.image_count} 张)` }))}
        />
        <AntdSelect
          style={{ flex: 1 }}
          placeholder="选择图片"
          value={imageId}
          onChange={setImageId}
          disabled={!images.length}
          options={images.map((item) => ({ value: item.id, label: item.file_name }))}
        />
      </Flex>
      {error && <Alert type="error" showIcon title={error} style={{ marginBottom: 12 }} />}
      {result && (
        <div>
          <Space wrap style={{ marginBottom: 8 }}>
            <AntdTag color="green">命中 {result.matched}</AntdTag>
            <AntdTag color="orange">漏检 {result.missed}</AntdTag>
            <AntdTag color="red">误检 {result.false_alarms}</AntdTag>
            <AntdTag color="blue">单图准确率 {(result.image_accuracy * 100).toFixed(1)}%</AntdTag>
            <AntdTag>HTTP {result.http_status} · {result.latency_ms} ms</AntdTag>
            {result.skipped_placeholders.length > 0 && <AntdTag color="gold">跳过字段: {result.skipped_placeholders.join(", ")}</AntdTag>}
          </Space>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>解析出的预测:</Typography.Text>
          <pre style={{ background: "#f6f8fa", padding: 8, borderRadius: 6, fontSize: 12, maxHeight: 180, overflow: "auto" }}>
            {JSON.stringify(result.detections, null, 2)}
          </pre>
        </div>
      )}
      {busy && <Spin />}
    </Modal>
  );
}

/** 附录N 算法更新(3.3/3.4):组包上 FTP → algorithmUpdate → 等结果回调。 */
function AlgorithmUpdateModal({ open, models, busy, onClose, onResult, onError, result }: {
  open: boolean;
  models: ModelVersion[];
  busy: boolean;
  onClose: () => void;
  onResult: (result: { status: string; message: string; algorithm_path: string }) => void;
  onError: (message: string) => void;
  result: { status: string; message: string; algorithm_path: string } | null;
}) {
  const [form] = Form.useForm();
  const [pushing, setPushing] = useState(false);

  const submit = async () => {
    const values = await form.validateFields();
    setPushing(true);
    try {
      const outcome = await api.pushAlgorithmUpdate({
        model_id: values.model_id,
        target_url: values.target_url.trim(),
        ftp_dir: values.ftp_dir?.trim() || "/ywa-algo-update",
        timeout_s: values.timeout_s ?? 300,
      });
      onResult(outcome);
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : "算法更新失败");
    } finally {
      setPushing(false);
    }
  };

  return (
    <Modal
      title="算法更新(附录N)"
      open={open}
      onCancel={onClose}
      footer={<AntdButton type="primary" loading={pushing || busy} disabled={!models.length} onClick={() => void submit()}>推送更新</AntdButton>}
      destroyOnHidden
    >
      <Alert type="info" showIcon style={{ marginBottom: 12 }} title="向按国网附录N 实现的外部分析主机推送算法:模型组包上传 FTP 后发送 algorithmUpdate,等待 algorithmUpdateResult 回调。" />
      {result && (
        <Alert type={result.status === "success" ? "success" : result.status === "timeout" ? "warning" : "error"} showIcon style={{ marginBottom: 12 }}
          title={result.message}
          description={<Typography.Text type="secondary" style={{ fontSize: 12 }}>算法包:{result.algorithm_path}</Typography.Text>} />
      )}
      <Form form={form} layout="vertical" initialValues={{ ftp_dir: "/ywa-algo-update", timeout_s: 300 }}>
        <Form.Item name="model_id" label="模型(仅 ONNX / OM)" rules={[{ required: true, message: "请选择模型" }]}>
          <AntdSelect
            placeholder={models.length ? "选择模型" : "没有可用的 ONNX/OM 模型"}
            disabled={!models.length}
            options={models.map((model) => ({ value: model.id, label: `${model.name} · ${model.version} · ${model.format.toUpperCase()}` }))}
          />
        </Form.Item>
        <Form.Item name="target_url" label="分析主机地址(更新端口,附录N 默认 20013)" rules={[{ required: true, message: "请输入目标地址" }]}>
          <AntdInput placeholder="http://10.20.1.15:20013" />
        </Form.Item>
        <Flex gap={8}>
          <Form.Item name="ftp_dir" label="算法包 FTP 目录" style={{ flex: 1 }}>
            <AntdInput placeholder="/ywa-algo-update" />
          </Form.Item>
          <Form.Item name="timeout_s" label="等待回调超时(秒)">
            <InputNumber min={10} max={3600} style={{ width: "100%" }} />
          </Form.Item>
        </Flex>
      </Form>
    </Modal>
  );
}

/** 本地上传模型:onnx/om + 名称/版本 + 关联数据集(定类别),上传后自动选中。 */
function ModelUploadPanel({ uploading, uploadedModel, onUpload }: {
  uploading: boolean;
  uploadedModel: { id: string; name: string; version: string; format: string } | null;
  onUpload: (file: File, name: string, version: string, taskType?: string) => Promise<{ id: string } | null>;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [version, setVersion] = useState("v1");
  const [taskType, setTaskType] = useState("detect");
  const [error, setError] = useState("");

  const submit = async () => {
    if (!file) {
      setError("请选择 .onnx 或 .om 模型文件。");
      return;
    }
    if (!file.name.toLowerCase().endsWith(".onnx") && !file.name.toLowerCase().endsWith(".om")) {
      setError("仅支持 .onnx 或 .om 文件。");
      return;
    }
    setError("");
    const result = await onUpload(file, name.trim() || file.name.replace(/\.(onnx|om)$/i, ""), version.trim() || "v1", taskType);
    if (result) {
      setFile(null);
      setName("");
    }
  };

  if (uploadedModel) {
    return (
      <Alert
        type="success"
        showIcon
        title={`已上传并注册:${uploadedModel.name} ${uploadedModel.version}(${uploadedModel.format.toUpperCase()})`}
        description="本服务将使用该模型部署;测试比对的类别以测试数据集的标注为准。可继续上传替换。"
      />
    );
  }

  return (
    <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: 12, marginBottom: 8 }}>
      {error && <Alert type="error" showIcon title={error} style={{ marginBottom: 8 }} />}
      <Upload.Dragger
        multiple={false}
        maxCount={1}
        accept=".onnx,.om"
        beforeUpload={() => false}
        fileList={file ? [{ uid: "-1", name: file.name, status: "done" }] : []}
        onRemove={() => setFile(null)}
        onChange={({ fileList }) => {
          const picked = fileList[0]?.originFileObj ?? null;
          if (picked) setFile(picked as File);
        }}
      >
        <p className="ant-upload-drag-icon"><UploadOutlined /></p>
        <p className="ant-upload-text">拖拽 .onnx / .om 模型文件到此处,或点击选择</p>
        <p className="ant-upload-hint">纯文件托管:类别无需在此维护,端到端比对以测试数据集标注为准</p>
      </Upload.Dragger>
      <Flex gap={8} style={{ marginTop: 12 }} align="center">
        <AntdInput style={{ width: 240 }} placeholder="模型名称(默认文件名)" value={name} onChange={(event) => setName(event.target.value)} />
        <AntdInput style={{ width: 110 }} placeholder="版本" value={version} onChange={(event) => setVersion(event.target.value)} />
        <AntdSelect style={{ width: 150 }} value={taskType} onChange={setTaskType} options={[
          { value: "detect", label: "目标检测" },
          { value: "classify", label: "图像分类" },
          { value: "segment", label: "语义分割" },
          { value: "obb", label: "旋转框" },
        ]} />
        <AntdButton type="primary" loading={uploading} disabled={!file} onClick={() => void submit()}>上传注册</AntdButton>
      </Flex>
    </div>
  );
}
