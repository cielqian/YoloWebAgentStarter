import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Button as AntdButton,
  Flex,
  Form,
  Input as AntdInput,
  InputNumber,
  Modal,
  Popconfirm,
  Progress,
  Select as AntdSelect,
  Space,
  Table,
  Tabs,
  Tag as AntdTag,
  Typography,
  type TableProps,
} from "antd";
import { api } from "../api/client";
import { Toast } from "../components/Toast";
import { RecordDetailDrawer } from "./RecordDetailDrawer";
import type {
  AlgorithmService,
  RecordCompareResult,
  TestDataset,
  TestRecordSummary,
  TestTask,
} from "../types";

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
  const [openRecordId, setOpenRecordId] = useState<string | null>(null);
  const [compareResult, setCompareResult] = useState<RecordCompareResult | null>(null);
  const [selectedRecordIds, setSelectedRecordIds] = useState<string[]>([]);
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
        tolerance: values.tolerance ?? 0,
      });
      setCreateOpen(false);
      form.resetFields();
      setTab("tasks");
      await refresh();
      setNotice(`任务「${created.name}」已创建并进入队列。`);
    });
  };

  const runCompare = async () => {
    if (selectedRecordIds.length !== 2) return;
    await run(async () => setCompareResult(await api.compareRecords(selectedRecordIds[0], selectedRecordIds[1])));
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
    { title: "操作", key: "actions", width: 200, render: (_, item) => (
      <Space size={4}>
        {["queued", "preparing", "running", "computing"].includes(item.status) && (
          <AntdButton type="link" size="small" danger disabled={busy} onClick={() => void run(async () => { await api.cancelTestTask(item.id); await refresh(); setNotice("任务已取消。"); })}>取消</AntdButton>
        )}
        {item.status !== "queued" && (
          <AntdButton type="link" size="small" disabled={busy} onClick={() => void run(async () => { await api.rerunTestTask(item.id); await refresh(); setNotice("已按原参数创建重跑任务。"); })}>重跑</AntdButton>
        )}
        {["completed", "failed", "canceled"].includes(item.status) && (
          <Popconfirm
            title={`删除任务「${item.name}」？`}
            description="其测试记录、每图结果与复核标记会一并删除,不可恢复。"
            okText="删除"
            okButtonProps={{ danger: true }}
            cancelText="取消"
            onConfirm={() => void run(async () => { await api.deleteTestTask(item.id); await refresh(); setNotice("任务及其记录已删除。"); })}
          >
            <AntdButton type="link" size="small" danger disabled={busy}>删除</AntdButton>
          </Popconfirm>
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
      <AntdButton type="link" size="small" disabled={busy} onClick={() => setOpenRecordId(item.id)}>详情</AntdButton>
    ) },
  ];

  // 页面框架(面板/标题/分区切换)由 AlgorithmTestView 统一渲染:这里只输出本分区内容
  return (
    <>
      <Toast kind="error" message={error} onClose={() => setError("")} />
      <Toast kind="success" message={notice} onClose={() => setNotice("")} />
      <Tabs
        activeKey={tab}
        onChange={(key) => setTab(key as "tasks" | "records")}
        items={[
          { key: "tasks", label: `任务 (${tasks.length})`, children: (
            <>
              <div style={{ marginBottom: 12, display: "flex", justifyContent: "flex-end" }}>
                <AntdButton type="primary" disabled={busy} onClick={() => setCreateOpen(true)}>创建测试任务</AntdButton>
              </div>
              <Table<TestTask> rowKey="id" className="fill-table" columns={taskColumns} dataSource={tasks} pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }} scroll={{ y: 1 }} locale={{ emptyText: "还没有任务" }} />
            </>
          ) },
          { key: "records", label: `记录 (${records.length})`, children: (
            <>
              <div style={{ marginBottom: 12, display: "flex", justifyContent: "space-between" }}>
                <Typography.Text type="secondary">勾选 2 条记录可做回归对比(同任务类型)。</Typography.Text>
                <AntdButton disabled={selectedRecordIds.length !== 2 || busy} onClick={() => void runCompare()}>对比选中 ({selectedRecordIds.length}/2)</AntdButton>
              </div>
              <Table<TestRecordSummary>
                rowKey="id"
                className="fill-table"
                columns={recordColumns}
                dataSource={records}
                pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }}
                scroll={{ y: 1 }}
                locale={{ emptyText: "还没有测试记录" }}
                rowSelection={{
                  selectedRowKeys: selectedRecordIds,
                  onChange: (keys) => setSelectedRecordIds((keys as string[]).slice(0, 2)),
                  getCheckboxProps: () => ({}),
                }}
              />
            </>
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
          <Form.Item noStyle shouldUpdate={(prev, next) => prev.test_dataset_id !== next.test_dataset_id}>
            {({ getFieldValue }) => datasets.find((item) => item.id === getFieldValue("test_dataset_id"))?.task_type === "reading" ? (
              <Form.Item name="tolerance" label="读数容差(绝对值)" initialValue={0} tooltip="|算法读数 − 期望读数| ≤ 容差判正确;标注里可按点位单独设置容差覆盖此值">
                <InputNumber min={0} step={0.1} style={{ width: "100%" }} placeholder="0" />
              </Form.Item>
            ) : null}
          </Form.Item>
        </Form>
      </Modal>

      <RecordDetailDrawer recordId={openRecordId} onClose={() => setOpenRecordId(null)} onNotice={setNotice} />

      {compareResult && (
        <CompareModal result={compareResult} onClose={() => setCompareResult(null)} />
      )}
    </>
  );
}

/** 回归对比:指标 delta + 错误样本三组(回归/修复/仍错)。 */
function CompareModal({ result, onClose }: { result: RecordCompareResult; onClose: () => void }) {
  const metricRows: Array<{ key: string; label: string; a: number | null; b: number | null; delta: number | null }> = [
    { key: "map50", label: "mAP50", a: result.record_a.map50, b: result.record_b.map50, delta: result.deltas.map50 },
    { key: "map50_95", label: "mAP50-95", a: result.record_a.map50_95, b: result.record_b.map50_95, delta: result.deltas.map50_95 },
    { key: "precision", label: "精确率", a: result.record_a.precision, b: result.record_b.precision, delta: result.deltas.precision },
    { key: "recall", label: "召回率", a: result.record_a.recall, b: result.record_b.recall, delta: result.deltas.recall },
    { key: "f1", label: "F1", a: result.record_a.f1, b: result.record_b.f1, delta: result.deltas.f1 },
    { key: "p95", label: "P95 延迟(ms)", a: result.record_a.p95_latency_ms, b: result.record_b.p95_latency_ms, delta: result.deltas.p95_latency_ms },
  ];
  return (
    <Modal title="回归对比" open onCancel={onClose} footer={null} width={760}>
      <Typography.Text type="secondary">
        A:{result.record_a.model_name} {result.record_a.model_version}({result.record_a.test_dataset_name}) → B:{result.record_b.model_name} {result.record_b.model_version}({result.record_b.test_dataset_name}) · 口径:{result.metrics_source === "reviewed" ? "人工复核" : "自动"}
      </Typography.Text>
      <Table
        size="small"
        style={{ marginTop: 12 }}
        rowKey="key"
        pagination={false}
        dataSource={metricRows}
        columns={[
          { title: "指标", dataIndex: "label", key: "label" },
          { title: "A", key: "a", width: 100, render: (_, row) => row.a != null ? row.a.toFixed(3) : "—" },
          { title: "B", key: "b", width: 100, render: (_, row) => row.b != null ? row.b.toFixed(3) : "—" },
          { title: "Δ(B-A)", key: "delta", width: 120, render: (_, row) => row.delta == null ? "—" : (
            <Typography.Text type={row.key === "p95" ? (row.delta > 0 ? "danger" : "success") : row.delta >= 0 ? "success" : "danger"}>
              {row.delta > 0 ? "+" : ""}{row.delta.toFixed(3)}
            </Typography.Text>
          ) },
        ]}
      />
      <Space direction="vertical" style={{ marginTop: 12, width: "100%" }} size={8}>
        {([
          ["新增错误(回归)", result.error_diff.regressed, "red"],
          ["已修复", result.error_diff.fixed, "green"],
          ["仍然错误", result.error_diff.persistent, "orange"],
        ] as const).map(([label, list, color]) => (
          <div key={label}>
            <AntdTag color={color}>{label} {list.length}</AntdTag>
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              {list.slice(0, 8).join("、")}{list.length > 8 ? ` … 共 ${list.length}` : ""}
            </Typography.Text>
          </div>
        ))}
      </Space>
    </Modal>
  );
}
