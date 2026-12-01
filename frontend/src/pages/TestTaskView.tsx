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
  Popconfirm,
  Progress,
  Segmented,
  Select as AntdSelect,
  Space,
  Statistic,
  Table,
  Tabs,
  Tag as AntdTag,
  Typography,
  type TableProps,
} from "antd";
import { api, apiUrl } from "../api/client";
import { Toast } from "../components/Toast";
import type {
  AlgorithmService,
  RecordCompareResult,
  ReviewImageDetail,
  ReviewMarkValue,
  TestDataset,
  TestRecordDetail,
  TestRecordImage,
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
export function TestTaskView({ initialRecordId = "", onInitialRecordConsumed }: {
  /** 看板「详情」跳转入口:挂载/更新时打开指定记录的详情抽屉。 */
  initialRecordId?: string;
  onInitialRecordConsumed?: () => void;
}) {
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
  const [reviewTarget, setReviewTarget] = useState<{ recordId: string; detail: ReviewImageDetail } | null>(null);
  const [resultDetail, setResultDetail] = useState<ReviewImageDetail | null>(null);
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

  const openRecord = async (record: TestRecordSummary) => {
    await run(async () => setRecordDetail(await api.getTestRecord(record.id)));
  };

  // 看板跳转:打开指定记录详情并切到记录页签
  useEffect(() => {
    if (!initialRecordId) return;
    setTab("records");
    void run(async () => setRecordDetail(await api.getTestRecord(initialRecordId)));
    onInitialRecordConsumed?.();
  }, [initialRecordId, run, onInitialRecordConsumed]);

  const openReview = async (recordId: string, imageResultId: string) => {
    await run(async () => setReviewTarget({ recordId, detail: await api.getReviewImageDetail(recordId, imageResultId) }));
  };

  const openResultDetail = async (recordId: string, imageResultId: string) => {
    await run(async () => setResultDetail(await api.getReviewImageDetail(recordId, imageResultId)));
  };

  const runCompare = async () => {
    if (selectedRecordIds.length !== 2) return;
    await run(async () => setCompareResult(await api.compareRecords(selectedRecordIds[0], selectedRecordIds[1])));
  };

  const finishReview = async (recordId: string) => {
    await run(async () => {
      await api.finishReview(recordId);
      setRecordDetail(await api.getTestRecord(recordId));
      setNotice("复核完成,已生成复核口径指标。");
    });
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
      <AntdButton type="link" size="small" disabled={busy} onClick={() => void openRecord(item)}>详情</AntdButton>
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
              <Table<TestTask> rowKey="id" columns={taskColumns} dataSource={tasks} pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }} locale={{ emptyText: "还没有任务" }} />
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
                columns={recordColumns}
                dataSource={records}
                pagination={{ pageSize: 10, showSizeChanger: false, hideOnSinglePage: true }}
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

      <Drawer title={`测试记录 · ${recordDetail?.model_name ?? ""} ${recordDetail?.model_version ?? ""}`} open={Boolean(recordDetail)} onClose={() => setRecordDetail(null)} width={760}>
        {recordDetail && (
          <RecordDetail
            record={recordDetail}
            onOpenReview={(imageResultId) => void openReview(recordDetail.id, imageResultId)}
            onOpenDetail={(imageResultId) => void openResultDetail(recordDetail.id, imageResultId)}
            onFinishReview={() => void finishReview(recordDetail.id)}
            busy={busy}
          />
        )}
      </Drawer>

      {resultDetail && (
        <ResultDetailModal detail={resultDetail} onClose={() => setResultDetail(null)} />
      )}

      {reviewTarget && (
        <ReviewModal
          recordId={reviewTarget.recordId}
          detail={reviewTarget.detail}
          busy={busy}
          onClose={() => setReviewTarget(null)}
          onSubmitted={async (marks) => {
            setReviewTarget((current) => (current ? { ...current, detail: { ...current.detail, review_marks: marks } } : current));
            setNotice("复核标记已保存,全部复核后点「完成复核」生成复核口径。");
          }}
        />
      )}

      {compareResult && (
        <CompareModal result={compareResult} onClose={() => setCompareResult(null)} />
      )}
    </>
  );
}

function RecordDetail({ record, onOpenReview, onOpenDetail, onFinishReview, busy }: { record: TestRecordDetail; onOpenReview: (imageResultId: string) => void; onOpenDetail: (imageResultId: string) => void; onFinishReview: () => void; busy: boolean }) {
  const [images, setImages] = useState<TestRecordImage[]>([]);
  const [scope, setScope] = useState<"auto" | "reviewed">("auto");
  const latency = record.latency_stats;
  const metrics = (scope === "reviewed" && record.metrics_reviewed ? record.metrics_reviewed : record.metrics_auto) || {};
  const overall = metrics.overall;

  useEffect(() => {
    api.getTestRecordImages(record.id, 0, 50).then((page) => setImages(page.items)).catch(() => undefined);
  }, [record.id]);

  return (
    <div>
      <Flex justify="space-between" align="center" style={{ marginBottom: 12 }}>
        <Segmented
          value={record.metrics_reviewed ? scope : "auto"}
          onChange={(value) => setScope(value as "auto" | "reviewed")}
          disabled={!record.metrics_reviewed}
          options={[
            { value: "auto", label: "自动口径" },
            { value: "reviewed", label: record.metrics_reviewed ? "复核口径" : "复核口径(未复核)" },
          ]}
        />
        <Space size={8}>
          <a href={apiUrl(`/api/algorithm-test/records/${record.id}/images-metrics.csv`)} download>
            <AntdButton size="small">{metrics.point ? "导出逐点位明细" : "导出逐图明细"}</AntdButton>
          </a>
          {!metrics.point && <AntdButton type="primary" size="small" disabled={busy} onClick={onFinishReview}>完成复核</AntdButton>}
        </Space>
      </Flex>
      {record.error_message && <Alert type="warning" showIcon style={{ marginBottom: 12 }} title={record.error_message} />}
      <Card size="small" style={{ marginBottom: 12 }}>
        <Flex wrap gap={24}>
          {metrics.point ? (
            <>
              <Statistic title={metrics.point.kind === "reading" ? "容差内率" : "点位准确率"} value={((metrics.point.accuracy ?? 0) * 100).toFixed(1)} suffix="%" />
              <Statistic title="正确 / 点位总数" value={`${metrics.point.correct} / ${metrics.point.total}`} />
              {metrics.point.kind === "reading" && metrics.point.mae != null && <Statistic title="MAE" value={metrics.point.mae} precision={4} />}
              {metrics.point.kind === "reading" && metrics.point.max_abs_error != null && <Statistic title="最大绝对误差" value={metrics.point.max_abs_error} precision={4} />}
              {metrics.point.kind === "reading" && metrics.point.tolerance != null && <Statistic title="任务容差" value={metrics.point.tolerance} precision={4} />}
            </>
          ) : metrics.classify ? (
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
      {metrics.point && (metrics.per_class?.length ?? 0) > 0 && (
        <Card size="small" title={metrics.point.kind === "reading" ? "分表计指标" : "分状态指标"} style={{ marginBottom: 12 }}>
          <Table
            size="small"
            rowKey="class"
            pagination={false}
            dataSource={(metrics.per_class ?? []) as unknown as Array<{ class: string; total: number; correct: number; accuracy: number }>}
            columns={[
              { title: metrics.point.kind === "reading" ? "表计/点位" : "期望状态", dataIndex: "class", key: "class" },
              { title: "点位数", dataIndex: "total", key: "total", width: 90 },
              { title: "正确", dataIndex: "correct", key: "correct", width: 80 },
              { title: "准确率", key: "accuracy", width: 100, render: (_, row) => `${(row.accuracy * 100).toFixed(1)}%` },
            ]}
          />
        </Card>
      )}
      {!metrics.point && metrics.per_class && metrics.per_class.length > 0 && (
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
      {metrics.point?.kind === "status" && metrics.confusion && (
        <Card size="small" title="期望 × 实际混淆(点位)" style={{ marginBottom: 12 }}>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>行 = 期望状态,列 = 实际结论;非对角即状态判错,(未识别)= 调用失败。</Typography.Text>
          <div style={{ display: "grid", gridTemplateColumns: `auto repeat(${metrics.confusion.classes.length}, minmax(64, 1fr))`, gap: 4, fontSize: 12, marginTop: 8 }}>
            <span />
            {metrics.confusion.classes.map((name) => <Typography.Text key={name} style={{ fontSize: 11 }}>{name}</Typography.Text>)}
            {metrics.confusion.classes.map((truthName, rowIndex) => (
              <>
                <Typography.Text key={truthName} style={{ fontSize: 11 }}>{truthName}</Typography.Text>
                {metrics.confusion!.classes.map((predName, colIndex) => {
                  const count = (metrics.confusion!.matrix as unknown as number[][]).filter(([t, p, c]) => metrics.confusion!.classes[t] === truthName && metrics.confusion!.classes[p] === predName).reduce((sum, entry) => sum + (entry[2] || 0), 0);
                  const diagonal = rowIndex === colIndex;
                  return <span key={`${truthName}-${predName}`} style={{ background: count ? (diagonal ? "#f6ffed" : "#fff1f0") : "#fafafa", padding: "2px 6px", borderRadius: 4, textAlign: "center" }}>{count || ""}</span>;
                })}
              </>
            ))}
          </div>
        </Card>
      )}
      {metrics.confusion && !metrics.classify && !metrics.point && (
        <Card size="small" title="混淆矩阵" style={{ marginBottom: 12 }}>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>真实(行) → 预测(列);背景列 = 漏检,背景行 = 误检。类别无关 IoU 匹配,非对角即错类。</Typography.Text>
          <div style={{ display: "grid", gridTemplateColumns: `auto repeat(${metrics.confusion.classes.length}, minmax(56, 1fr))`, gap: 4, fontSize: 12, marginTop: 8 }}>
            <span />
            {metrics.confusion.classes.map((name) => <Typography.Text key={name} style={{ fontSize: 11 }}>{name}</Typography.Text>)}
            {metrics.confusion.classes.map((truthName, rowIndex) => (
              <>
                <Typography.Text key={truthName} style={{ fontSize: 11 }}>{truthName}</Typography.Text>
                {metrics.confusion!.classes.map((predName, colIndex) => {
                  const count = metrics.confusion!.matrix[rowIndex]?.[colIndex] ?? 0;
                  const diagonal = rowIndex === colIndex && rowIndex < metrics.confusion!.classes.length - 1;
                  return <span key={`${truthName}-${predName}`} style={{ background: count ? (diagonal ? "#f6ffed" : "#fff1f0") : "#fafafa", padding: "2px 6px", borderRadius: 4, textAlign: "center" }}>{count || ""}</span>;
                })}
              </>
            ))}
          </div>
        </Card>
      )}
      {metrics.by_area && (
        <Card size="small" title="面积分段指标(GT 面积分档,各档独立匹配)" style={{ marginBottom: 12 }}>
          <Table
            size="small"
            rowKey="bucket"
            pagination={false}
            dataSource={metrics.by_area}
            columns={[
              { title: "分档", dataIndex: "bucket", key: "bucket", width: 90, render: (_, row) => ({ small: "小目标", medium: "中目标", large: "大目标" })[row.bucket as "small" | "medium" | "large"] ?? row.bucket },
              { title: "标注数", dataIndex: "support", key: "support", width: 80 },
              { title: "TP", dataIndex: "tp", key: "tp", width: 60 },
              { title: "FP", dataIndex: "fp", key: "fp", width: 60 },
              { title: "FN", dataIndex: "fn", key: "fn", width: 60 },
              { title: "P", key: "precision", width: 80, render: (_, row) => `${(row.precision * 100).toFixed(1)}%` },
              { title: "R", key: "recall", width: 80, render: (_, row) => `${(row.recall * 100).toFixed(1)}%` },
            ]}
          />
        </Card>
      )}
      {metrics.point && metrics.error_samples && (
        <Card size="small" title="错点明细" style={{ marginBottom: 12 }}>
          <Space direction="vertical" size={4} style={{ width: "100%" }}>
            {(metrics.error_samples.over_limit ?? []).slice(0, 10).map((item, index) => (
              <Typography.Text key={`over-${index}`} type="secondary" style={{ fontSize: 12 }}>
                <AntdTag color="red">超差</AntdTag>{item.image} #{item.point} 期望 {item.expected} · 实际 {item.actual ?? "—"}{item.diff != null ? ` · 差 ${item.diff}` : ""}(容差 {item.tolerance},{item.reason})
              </Typography.Text>
            ))}
            {(metrics.error_samples.wrong ?? []).slice(0, 10).map((item, index) => (
              <Typography.Text key={`wrong-${index}`} type="secondary" style={{ fontSize: 12 }}>
                <AntdTag color="purple">状态错</AntdTag>{item.image} #{item.point} 期望 {item.expected} · 实际 {item.actual ?? "—"}({item.reason})
              </Typography.Text>
            ))}
            {(metrics.error_samples.invalid ?? []).slice(0, 10).map((item, index) => (
              <Typography.Text key={`invalid-${index}`} type="secondary" style={{ fontSize: 12 }}>
                <AntdTag color="gold">标注非法</AntdTag>{item.image} #{item.point} 期望「{item.expected}」{item.reason}
              </Typography.Text>
            ))}
            {!(metrics.error_samples.over_limit?.length || metrics.error_samples.wrong?.length || metrics.error_samples.invalid?.length) && (
              <Typography.Text type="secondary">全部点位判定正确。</Typography.Text>
            )}
          </Space>
        </Card>
      )}
      {!metrics.point && metrics.error_samples && (
        <Card size="small" title="错误样本" style={{ marginBottom: 12 }}>
          <Space direction="vertical" size={4} style={{ width: "100%" }}>
            {([
              ["漏检", metrics.error_samples.missed ?? [], "orange"],
              ["误检", metrics.error_samples.false_positive ?? [], "red"],
              ["错类", metrics.error_samples.wrong_class ?? [], "purple"],
              ["低置信度", metrics.error_samples.low_confidence ?? [], "gold"],
            ] as const).filter(([, list]) => list.length > 0).map(([label, list, color]) => (
              <div key={label}>
                <AntdTag color={color}>{label} {list.length}</AntdTag>
                <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                  {list.slice(0, 5).map((item: { image?: string }) => item.image).join("、")}{list.length > 5 ? " …" : ""}
                </Typography.Text>
              </div>
            ))}
            {!(metrics.error_samples.missed?.length || metrics.error_samples.false_positive?.length || metrics.error_samples.wrong_class?.length || metrics.error_samples.low_confidence?.length) && (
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
            { title: "操作", key: "actions", width: 130, render: (_, item: TestRecordImage) => (
              <Space size={4}>
                <AntdButton type="link" size="small" onClick={() => onOpenDetail(item.id)}>详情</AntdButton>
                {item.status === "ok" && (
                  <Space size={4}>
                    {item.reviewed && <AntdTag color="blue">已复核</AntdTag>}
                    <AntdButton type="link" size="small" onClick={() => onOpenReview(item.id)}>复核</AntdButton>
                  </Space>
                )}
              </Space>
            ) },
          ]}
        />
      </Card>
    </div>
  );
}

/** 请求参数 JSON 展示块:首行 method + URL,其后 headers/body。 */
function RequestPayloadBlock({ payload }: { payload: ReviewImageDetail["request_payload"] }) {
  if (!payload) return null;
  const lines = [`${payload.method || "POST"} ${payload.url || ""}`];
  if (payload.headers && Object.keys(payload.headers).length > 0) lines.push(JSON.stringify(payload.headers));
  lines.push(JSON.stringify(payload.body ?? {}, null, 2));
  return (
    <div style={{ marginTop: 12 }}>
      <Typography.Text strong>请求参数</Typography.Text>
      <pre style={{ background: "#f6f8fa", padding: 8, borderRadius: 6, fontSize: 12, maxHeight: 260, overflow: "auto", margin: "4px 0 0" }}>
        {lines.join("\n")}
      </pre>
    </div>
  );
}

/** 响应/回调结果 JSON 展示块;回调模式标签为「回调结果」。 */
function ResponsePayloadBlock({ payload, mode }: { payload: unknown; mode?: string }) {
  if (payload == null) return null;
  return (
    <div style={{ marginTop: 12 }}>
      <Typography.Text strong>{mode === "callback" ? "回调结果" : "响应结果"}</Typography.Text>
      <pre style={{ background: "#f6f8fa", padding: 8, borderRadius: 6, fontSize: 12, maxHeight: 300, overflow: "auto", margin: "4px 0 0" }}>
        {JSON.stringify(payload, null, 2)}
      </pre>
    </div>
  );
}

/** 每图结果详情:状态/延迟 + 图片 + 预测 + 请求参数与回调结果。 */
function ResultDetailModal({ detail, onClose }: { detail: ReviewImageDetail; onClose: () => void }) {
  return (
    <Modal title={`每图结果 · ${detail.test_image_id.slice(-8)}`} open onCancel={onClose} footer={null} width={860}>
      <Space size={16} style={{ marginBottom: 8 }}>
        {detail.status === "ok" ? <AntdTag color="green">ok</AntdTag> : <AntdTag color="red">{detail.status}</AntdTag>}
        {detail.latency_ms != null && <Typography.Text type="secondary">延迟 {detail.latency_ms} ms</Typography.Text>}
        {detail.response_mode === "callback" && <AntdTag>附录N 回调模式</AntdTag>}
      </Space>
      {detail.image_url && (
        <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, overflow: "hidden", maxWidth: "100%" }}>
          <img src={apiUrl(detail.image_url)} alt="" style={{ maxWidth: "100%", display: "block" }} />
        </div>
      )}
      {detail.predictions.length > 0 && (
        <div style={{ marginTop: 12 }}>
          <Typography.Text strong>预测</Typography.Text>
          <Typography.Text type="secondary" style={{ fontSize: 12, marginLeft: 8 }}>
            {detail.predictions.map((pred) => `${pred.label} ${pred.score.toFixed(2)}`).join(" · ")}
          </Typography.Text>
        </div>
      )}
      <RequestPayloadBlock payload={detail.request_payload} />
      <ResponsePayloadBlock payload={detail.response_payload} mode={detail.response_mode} />
      {detail.request_payload == null && detail.response_payload == null && (
        <Typography.Text type="secondary" style={{ display: "block", marginTop: 12 }}>
          该结果没有留存请求/响应数据(旧版本记录或未发起调用)。
        </Typography.Text>
      )}
    </Modal>
  );
}

/** 单图复核:图片 + 预测(蓝)/预期(彩)叠加,逐个预测/GT 打标。 */
function ReviewModal({ recordId, detail, busy, onClose, onSubmitted }: {
  recordId: string;
  detail: ReviewImageDetail;
  busy: boolean;
  onClose: () => void;
  onSubmitted: (marks: ReviewImageDetail["review_marks"]) => Promise<void>;
}) {
  const [localMarks, setLocalMarks] = useState<ReviewImageDetail["review_marks"]>(detail.review_marks);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => { setLocalMarks(detail.review_marks); }, [detail]);

  const markOf = (target: "prediction" | "match", index: number) =>
    localMarks.find((item) => item.target === target && item.target_index === index)?.mark;

  const setMark = (target: "prediction" | "match", index: number, mark: ReviewMarkValue | null) => {
    setLocalMarks((current) => {
      const rest = current.filter((item) => !(item.target === target && item.target_index === index));
      return mark ? [...rest, { target, target_index: index, mark }] : rest;
    });
  };

  const submit = async () => {
    setSaving(true);
    setError("");
    try {
      await api.submitReviewMarks(
        recordId,
        localMarks.map((item) => ({ image_result_id: detail.id, ...item })),
      );
      await onSubmitted(localMarks);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "保存失败");
    } finally {
      setSaving(false);
    }
  };

  const width = detail.width || 400;
  const height = detail.height || 300;

  const renderBox = (key: string, bbox: number[], color: string, label: string, dashed = false) => (
    <div
      key={key}
      style={{
        position: "absolute",
        left: `${(bbox[0] / width) * 100}%`,
        top: `${(bbox[1] / height) * 100}%`,
        width: `${(bbox[2] / width) * 100}%`,
        height: `${(bbox[3] / height) * 100}%`,
        border: `2px ${dashed ? "dashed" : "solid"} ${color}`,
        borderRadius: 2,
        pointerEvents: "none",
      }}
    >
      <span style={{ position: "absolute", top: -18, left: 0, background: color, color: "#fff", fontSize: 10, padding: "0 4px", borderRadius: 2, whiteSpace: "nowrap" }}>{label}</span>
    </div>
  );

  return (
    <Modal
      title={`结果复核 · ${detail.test_image_id.slice(-8)}`}
      open
      onCancel={onClose}
      width={860}
      footer={
        <Space>
          {error && <Typography.Text type="danger">{error}</Typography.Text>}
          <AntdButton onClick={onClose}>关闭</AntdButton>
          <AntdButton type="primary" loading={saving || busy} onClick={() => void submit()}>保存复核标记</AntdButton>
        </Space>
      }
    >
      <div style={{ position: "relative", display: "inline-block", maxWidth: "100%", border: "1px solid #e5e7eb", borderRadius: 8, overflow: "hidden" }}>
        <img src={apiUrl(detail.image_url ?? "")} alt="" style={{ maxWidth: "100%", display: "block" }} />
        {detail.predictions.map((prediction, index) => prediction.bbox
          ? renderBox(`p-${index}`, prediction.bbox, "#2563eb", `#${index} ${prediction.label} ${prediction.score.toFixed(2)}`)
          : null)}
        {detail.ground_truth.map((truth) => truth.bbox
          ? renderBox(`g-${truth.index}`, truth.bbox, truth.color || "#16a34a", `GT ${truth.label}`, true)
          : null)}
      </div>
      <Typography.Text type="secondary" style={{ fontSize: 12 }}>蓝框=算法预测 · 彩色虚框=预期标注;对预测打标会影响复核口径指标。</Typography.Text>
      <div style={{ marginTop: 12 }}>
        <Typography.Text strong>预测</Typography.Text>
        {detail.predictions.length === 0 && <Typography.Text type="secondary"> 无预测。</Typography.Text>}
        {detail.predictions.map((prediction, index) => {
          const current = markOf("prediction", index);
          return (
            <div key={index} style={{ display: "flex", alignItems: "center", gap: 8, padding: "4px 0" }}>
              <Typography.Text style={{ minWidth: 180 }}>#{index} {prediction.label} · {prediction.score.toFixed(2)}</Typography.Text>
              <Segmented
                size="small"
                value={current ?? ""}
                onChange={(value) => setMark("prediction", index, (value || null) as ReviewMarkValue | null)}
                options={[
                  { value: "confirm_tp", label: "确认TP" },
                  { value: "confirm_fp", label: "误检FP" },
                  { value: "ignore", label: "忽略" },
                ]}
              />
            </div>
          );
        })}
      </div>
      <div style={{ marginTop: 12 }}>
        <Typography.Text strong>预期标注(漏检确认 / GT 画错忽略)</Typography.Text>
        {detail.ground_truth.map((truth) => {
          const current = markOf("match", truth.index);
          return (
            <div key={truth.index} style={{ display: "flex", alignItems: "center", gap: 8, padding: "4px 0" }}>
              <Typography.Text style={{ minWidth: 180 }}>GT {truth.label}{truth.difficult ? "(难例)" : ""}</Typography.Text>
              <Segmented
                size="small"
                value={current ?? ""}
                onChange={(value) => setMark("match", truth.index, (value || null) as ReviewMarkValue | null)}
                options={[
                  { value: "missed_confirm", label: "确认漏检" },
                  { value: "ignore", label: "GT 画错,忽略" },
                ]}
              />
            </div>
          );
        })}
      </div>
      <RequestPayloadBlock payload={detail.request_payload} />
      <ResponsePayloadBlock payload={detail.response_payload} mode={detail.response_mode} />
    </Modal>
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
