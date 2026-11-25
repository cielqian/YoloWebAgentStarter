import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Button as AntdButton,
  Card,
  Drawer,
  Flex,
  Form,
  Input as AntdInput,
  InputNumber,
  Modal,
  Progress,
  Select as AntdSelect,
  Space,
  Statistic,
  Table,
  Tabs,
  Tag as AntdTag,
  Typography,
  type TableProps,
} from "antd";
import { api } from "../api/client";
import { Toast } from "../components/Toast";
import type { AlgorithmService, TestDataset, TestRecordDetail, TestRecordImage, TestRecordSummary, TestTask } from "../types";

const TASK_STATUS: Record<string, { color: string; label: string }> = {
  queued: { color: "default", label: "排队中" },
  preparing: { color: "processing", label: "准备中" },
  running: { color: "processing", label: "运行中" },
  computing: { color: "processing", label: "计算指标" },
  completed: { color: "success", label: "已完成" },
  failed: { color: "error", label: "失败" },
  canceled: { color: "warning", label: "已取消" },
};

/** 测试任务:制定(创建) → 管理(进度/取消/重跑) → 记录历史与详情。 */
export function TestTaskView() {
  const [tab, setTab] = useState<"tasks" | "records">("tasks");
  const [tasks, setTasks] = useState<TestTask[]>([]);
  const [records, setRecords] = useState<TestRecordSummary[]>([]);
  const [services, setServices] = useState<AlgorithmService[]>([]);
  const [datasets, setDatasets] = useState<TestDataset[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [createOpen, setCreateOpen] = useState(false);
  const [recordDetail, setRecordDetail] = useState<TestRecordDetail | null>(null);
  const [form] = Form.useForm();

  const run = useCallback(async (action: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try { await action(); } catch (reason) { setError(reason instanceof Error ? reason.message : "操作失败，请稍后重试。"); } finally { setBusy(false); }
  }, []);

  const refresh = useCallback(async () => {
    await run(async () => {
      const [taskItems, recordItems, serviceItems, datasetItems] = await Promise.all([
        api.listTestTasks(), api.listTestRecords(), api.listAlgorithmServices(), api.listTestDatasets(),
      ]);
      setTasks(taskItems);
      setRecords(recordItems);
      setServices(serviceItems);
      setDatasets(datasetItems);
    });
  }, [run]);

  useEffect(() => { void refresh(); }, [refresh]);
  const hasActive = tasks.some((item) => ["queued", "preparing", "running", "computing"].includes(item.status));
  useEffect(() => {
    if (!hasActive) return;
    const timer = window.setInterval(() => {
      api.listTestTasks().then(setTasks).catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasActive]);

  const submitCreate = async () => {
    const values = await form.validateFields();
    await run(async () => {
      const created = await api.createTestTask({
        name: values.name,
        service_id: values.service_id,
        test_dataset_id: values.test_dataset_id,
        confidence: values.confidence ?? 0.25,
        iou: values.iou ?? 0.5,
        warmup_discard: values.warmup_discard ?? 3,
      });
      setCreateOpen(false);
      form.resetFields();
      setTab("tasks");
      await refresh();
      setNotice(`任务「${created.name}」已创建并进入队列。`);
    });
  };

  const openRecord = async (record: TestRecordSummary) => {
    await run(async () => setRecordDetail(await api.getTestRecord(record.id)));
  };

  const serviceById = (id: string) => services.find((item) => item.id === id);

  const taskColumns: TableProps<TestTask>["columns"] = [
    { title: "任务", key: "name", render: (_, item) => (
      <div>
        <Typography.Text strong>{item.name}</Typography.Text>
        <div><Typography.Text type="secondary" style={{ fontSize: 12 }}>
          {serviceById(item.service_id)?.name ?? item.service_id} · {datasets.find((d) => d.id === item.test_dataset_id)?.name ?? item.test_dataset_id}
        </Typography.Text></div>
      </div>
    ) },
    { title: "参数", key: "params", width: 170, render: (_, item) => (
      <Typography.Text type="secondary" style={{ fontSize: 12 }}>
        conf {item.params?.confidence ?? "—"} · IoU {item.params?.iou ?? "—"}
      </Typography.Text>
    ) },
    { title: "状态", key: "status", width: 200, render: (_, item) => {
      const tag = TASK_STATUS[item.status] ?? { color: "default", label: item.status };
      return (
        <Space direction="vertical" size={2} style={{ width: 170 }}>
          <AntdTag color={tag.color}>{tag.label}</AntdTag>
          {["preparing", "running", "computing"].includes(item.status) && <Progress percent={Math.round(item.progress)} size="small" status="active" />}
          {item.status === "failed" && item.error_message && (
            <Typography.Text type="danger" style={{ fontSize: 11 }} ellipsis={{ tooltip: item.error_message }}>{item.error_message}</Typography.Text>
          )}
        </Space>
      );
    } },
    { title: "创建时间", key: "created", width: 140, render: (_, item) => new Date(item.created_at).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }) },
    { title: "操作", key: "actions", width: 160, render: (_, item) => (
      <Space size={4}>
        {["queued", "preparing", "running", "computing"].includes(item.status) && (
          <AntdButton type="link" size="small" danger disabled={busy} onClick={() => void run(async () => { await api.cancelTestTask(item.id); await refresh(); setNotice("任务已取消。"); })}>取消</AntdButton>
        )}
        {item.status !== "queued" && (
          <AntdButton type="link" size="small" disabled={busy} onClick={() => void run(async () => { await api.rerunTestTask(item.id); await refresh(); setNotice("已按原参数创建重跑任务。"); })}>重跑</AntdButton>
        )}
      </Space>
    ) },
  ];

  const recordColumns: TableProps<TestRecordSummary>["columns"] = [
    { title: "模型", key: "model", render: (_, item) => (
      <div>
        <Typography.Text strong>{item.model_name}</Typography.Text>
        <Typography.Text type="secondary"> · {item.model_version}</Typography.Text>
        <div><Typography.Text type="secondary" style={{ fontSize: 12 }}>{item.test_dataset_name} {item.test_dataset_version} · conf {item.params?.confidence ?? "—"}</Typography.Text></div>
      </div>
    ) },
    { title: "mAP50", key: "map50", width: 90, render: (_, item) => item.map50 != null ? item.map50.toFixed(3) : item.top1_accuracy != null ? `${(item.top1_accuracy * 100).toFixed(1)}%` : "—" },
    { title: "mAP50-95", key: "map50_95", width: 100, render: (_, item) => item.map50_95 != null ? item.map50_95.toFixed(3) : "—" },
    { title: "P95 延迟", key: "p95", width: 100, render: (_, item) => item.p95_latency_ms != null ? `${item.p95_latency_ms} ms` : "—" },
    { title: "时间", key: "created", width: 140, render: (_, item) => new Date(item.created_at).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }) },
    { title: "操作", key: "actions", width: 100, render: (_, item) => (
      <AntdButton type="link" size="small" disabled={busy} onClick={() => void openRecord(item)}>详情</AntdButton>
    ) },
  ];

  return (
    <main className="panel workspace-panel" style={{ padding: 20 }}>
      <Toast kind="error" message={error} onClose={() => setError("")} />
      <Toast kind="success" message={notice} onClose={() => setNotice("")} />
      <header style={{ marginBottom: 16 }}>
        <Typography.Title level={4} style={{ margin: 0 }}>算法测试 · 测试任务</Typography.Title>
        <Typography.Text type="secondary">选择运行中的算法服务与测试数据集创建任务;同一服务串行执行,延迟指标独占。</Typography.Text>
      </header>
      <Tabs
        activeKey={tab}
        onChange={(key) => setTab(key as "tasks" | "records")}
        items={[
          { key: "tasks", label: `任务 (${tasks.length})`, children: (
            <>
              <div style={{ marginBottom: 12, display: "flex", justifyContent: "flex-end" }}>
                <AntdButton type="primary" disabled={busy} onClick={() => setCreateOpen(true)}>创建测试任务</AntdButton>
              </div>
              <Table<TestTask> rowKey="id" columns={taskColumns} dataSource={tasks} pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }} locale={{ emptyText: "还没有任务" }} />
            </>
          ) },
          { key: "records", label: `记录 (${records.length})`, children: (
            <Table<TestRecordSummary> rowKey="id" columns={recordColumns} dataSource={records} pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }} locale={{ emptyText: "还没有测试记录" }} />
          ) },
        ]}
      />

      <Modal
        title="创建测试任务"
        open={createOpen}
        onCancel={() => setCreateOpen(false)}
        onOk={() => void submitCreate()}
        okText="创建并运行"
        cancelText="取消"
        okButtonProps={{ disabled: busy }}
        destroyOnHidden
      >
        <Alert type="info" showIcon style={{ marginBottom: 12 }} title="提交后进入队列;执行时图片会上传 FTP 并逐张调用服务,单张失败会记录并继续。" />
        <Form form={form} layout="vertical" initialValues={{ confidence: 0.25, iou: 0.5, warmup_discard: 3 }}>
          <Form.Item name="name" label="任务名称" rules={[{ required: true, message: "请输入名称" }]}>
            <AntdInput placeholder="例如:裂缝回归验证" autoFocus />
          </Form.Item>
          <Form.Item name="service_id" label="算法服务(仅运行中可选)" rules={[{ required: true, message: "请选择服务" }]}>
            <AntdSelect
              placeholder={services.some((item) => item.status === "running") ? "选择服务" : "没有运行中的服务"}
              disabled={!services.some((item) => item.status === "running")}
              options={services.filter((item) => item.status === "running").map((item) => ({ value: item.id, label: `${item.name} · :${item.port}` }))}
            />
          </Form.Item>
          <Form.Item name="test_dataset_id" label="测试数据集" rules={[{ required: true, message: "请选择数据集" }]}>
            <AntdSelect
              placeholder="选择数据集"
              options={datasets.map((item) => ({ value: item.id, label: `${item.name} · ${item.marked_count}/${item.image_count} 已标记` }))}
            />
          </Form.Item>
          <Flex gap={8}>
            <Form.Item name="confidence" label="置信度阈值"><InputNumber min={0} max={1} step={0.05} style={{ width: "100%" }} /></Form.Item>
            <Form.Item name="iou" label="IoU 阈值"><InputNumber min={0} max={1} step={0.05} style={{ width: "100%" }} /></Form.Item>
            <Form.Item name="warmup_discard" label="预热剔除(张)" tooltip="前 N 张含模型加载预热,不计入延迟分位"><InputNumber min={0} max={100} style={{ width: "100%" }} /></Form.Item>
          </Flex>
        </Form>
      </Modal>

      <Drawer title={`测试记录 · ${recordDetail?.model_name ?? ""} ${recordDetail?.model_version ?? ""}`} open={Boolean(recordDetail)} onClose={() => setRecordDetail(null)} width={760}>
        {recordDetail && <RecordDetail record={recordDetail} />}
      </Drawer>
    </main>
  );
}

function RecordDetail({ record }: { record: TestRecordDetail }) {
  const [images, setImages] = useState<TestRecordImage[]>([]);
  const metrics = record.metrics_auto || {};
  const latency = record.latency_stats;
  const overall = metrics.overall;

  useEffect(() => {
    api.getTestRecordImages(record.id, 0, 50).then((page) => setImages(page.items)).catch(() => undefined);
  }, [record.id]);

  return (
    <div>
      {record.error_message && <Alert type="warning" showIcon style={{ marginBottom: 12 }} title={record.error_message} />}
      <Card size="small" style={{ marginBottom: 12 }}>
        <Flex wrap gap={24}>
          {metrics.classify ? (
            <Statistic title="Top-1 准确率" value={((metrics.classify.top1_accuracy ?? 0) * 100).toFixed(1)} suffix="%" />
          ) : (
            <Statistic title="mAP50" value={metrics.map50 ?? "—"} precision={3} />
          )}
          {metrics.map50_95 != null && <Statistic title="mAP50-95" value={metrics.map50_95} precision={3} />}
          {overall && <Statistic title="精确率" value={((overall.precision ?? 0) * 100).toFixed(1)} suffix="%" />}
          {overall && <Statistic title="召回率" value={((overall.recall ?? 0) * 100).toFixed(1)} suffix="%" />}
          {overall && <Statistic title="单图准确率" value={((overall.image_accuracy ?? 0) * 100).toFixed(1)} suffix="%" />}
          {latency?.p50 != null && <Statistic title="P50 / P95" value={`${latency.p50} / ${latency.p95} ms`} />}
          {latency?.mean != null && <Statistic title="均值(剔预热)" value={`${latency.mean} ms`} suffix={`(${latency.samples} 张)`} />}
        </Flex>
      </Card>
      {metrics.classify && (
        <Card size="small" title="混淆矩阵" style={{ marginBottom: 12 }}>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>真实 → 预测</Typography.Text>
          <div style={{ display: "grid", gridTemplateColumns: `auto repeat(${metrics.classify.classes.length + 1}, minmax(64, 1fr))`, gap: 4, fontSize: 12, marginTop: 8 }}>
            <span />
            {metrics.classify.classes.map((name) => <Typography.Text key={name} style={{ fontSize: 11 }}>{name}</Typography.Text>)}
            {metrics.classify.classes.map((truthName, rowIndex) => (
              <>
                <Typography.Text key={truthName} style={{ fontSize: 11 }}>{truthName}</Typography.Text>
                {metrics.classify!.classes.map((predName, colIndex) => {
                  const count = metrics.classify!.confusion.filter(([t, p, c]) => metrics.classify!.classes[t] === truthName && metrics.classify!.classes[p] === predName).reduce((sum, entry) => sum + (entry[2] || 0), 0);
                  return <span key={`${truthName}-${predName}`} style={{ background: count ? "#e6f4ff" : "#fafafa", padding: "2px 6px", borderRadius: 4, textAlign: "center" }}>{count || ""}</span>;
                })}
              </>
            ))}
          </div>
        </Card>
      )}
      {metrics.per_class && metrics.per_class.length > 0 && (
        <Card size="small" title="分类别指标" style={{ marginBottom: 12 }}>
          <Table
            size="small"
            rowKey="class"
            pagination={false}
            dataSource={metrics.per_class}
            columns={[
              { title: "类别", dataIndex: "class", key: "class" },
              { title: "样本数", dataIndex: "support", key: "support", width: 80 },
              { title: "mAP50", key: "map50", width: 90, render: (_, row) => row.map50 != null ? row.map50.toFixed(3) : "—" },
              { title: "mAP50-95", key: "map50_95", width: 96, render: (_, row) => row.map50_95 != null ? row.map50_95.toFixed(3) : "—" },
              { title: "P", key: "precision", width: 80, render: (_, row) => (row.precision * 100).toFixed(1) },
              { title: "R", key: "recall", width: 80, render: (_, row) => (row.recall * 100).toFixed(1) },
              { title: "F1", key: "f1", width: 80, render: (_, row) => row.f1.toFixed(3) },
            ]}
          />
        </Card>
      )}
      {metrics.error_samples && (
        <Card size="small" title="错误样本" style={{ marginBottom: 12 }}>
          <Space direction="vertical" size={4} style={{ width: "100%" }}>
            {([
              ["漏检", metrics.error_samples.missed, "orange"],
              ["误检", metrics.error_samples.false_positive, "red"],
              ["错类", metrics.error_samples.wrong_class, "purple"],
              ["低置信度", metrics.error_samples.low_confidence, "gold"],
            ] as const).filter(([, list]) => list.length > 0).map(([label, list, color]) => (
              <div key={label}>
                <AntdTag color={color}>{label} {list.length}</AntdTag>
                <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                  {list.slice(0, 5).map((item: { image?: string }) => item.image).join("、")}{list.length > 5 ? " …" : ""}
                </Typography.Text>
              </div>
            ))}
            {!metrics.error_samples.missed.length && !metrics.error_samples.false_positive.length && !metrics.error_samples.wrong_class.length && !metrics.error_samples.low_confidence.length && (
              <Typography.Text type="secondary">无错误样本。</Typography.Text>
            )}
          </Space>
        </Card>
      )}
      <Card size="small" title={`每图结果(${images.length >= 50 ? "前 50" : images.length} 张)`}>
        <Table
          size="small"
          rowKey="id"
          pagination={false}
          dataSource={images}
          scroll={{ y: 240 }}
          columns={[
            { title: "图片", key: "image", render: (_, item: TestRecordImage) => item.test_image_id.slice(-8) },
            { title: "状态", key: "status", width: 90, render: (_, item: TestRecordImage) => item.status === "ok" ? <AntdTag color="green">ok</AntdTag> : <AntdTag color="red">{item.status}</AntdTag> },
            { title: "延迟", key: "latency", width: 90, render: (_, item: TestRecordImage) => item.latency_ms != null ? `${item.latency_ms} ms` : "—" },
            { title: "预测", key: "preds", render: (_, item: TestRecordImage) => (
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                {item.predictions.map((pred) => `${pred.label} ${pred.score.toFixed(2)}`).join(" · ") || "—"}
              </Typography.Text>
            ) },
          ]}
        />
      </Card>
    </div>
  );
}
