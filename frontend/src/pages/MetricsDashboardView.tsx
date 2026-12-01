import { useCallback, useEffect, useState } from "react";
import {
  Button as AntdButton,
  Card,
  Input as AntdInput,
  Segmented,
  Space,
  Table,
  Tag as AntdTag,
  Typography,
  type TableProps,
} from "antd";
import { api } from "../api/client";
import { Toast } from "../components/Toast";
import { RecordDetailDrawer } from "./RecordDetailDrawer";
import type { MetricsDashboardRow } from "../types";

const TASK_TYPE_LABELS: Record<string, string> = {
  detect: "目标检测(安防)",
  classify: "图像分类(整图判别)",
  status: "状态识别(巡检点位)",
  reading: "读数识别(巡检点位)",
};

const percent = (value: number | null | undefined) => (value == null ? "—" : `${(value * 100).toFixed(1)}%`);
const plain = (value: number | null | undefined) => (value == null ? "—" : value);

/** 算法指标看板:所有 算法服务 × 测试数据集 组合的当前(最新一次测试)指标,支持查询。 */
export function MetricsDashboardView() {
  const [rows, setRows] = useState<MetricsDashboardRow[]>([]);
  const [keyword, setKeyword] = useState("");
  const [taskType, setTaskType] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [detailTarget, setDetailTarget] = useState<{ recordId: string; title: string } | null>(null);

  const refresh = useCallback(async (q: string, type: string) => {
    setBusy(true);
    setError("");
    try {
      setRows(await api.getMetricsDashboard(q, type));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "加载失败，请稍后重试。");
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => { void refresh(keyword, taskType); }, [refresh, keyword, taskType]);

  const columns: TableProps<MetricsDashboardRow>["columns"] = [
    { title: "算法服务", key: "service", width: 220, render: (_, item) => (
      <div>
        <Typography.Text strong>{item.service_name || item.service_id}</Typography.Text>
        {(item.model_name || item.model_version) && (
          <div><Typography.Text type="secondary" style={{ fontSize: 12 }}>{item.model_name} {item.model_version}</Typography.Text></div>
        )}
      </div>
    ) },
    { title: "任务类型", key: "task_type", width: 130, render: (_, item) => <AntdTag>{TASK_TYPE_LABELS[item.task_type] ?? item.task_type ?? "—"}</AntdTag> },
    { title: "测试数据集", key: "dataset", width: 190, render: (_, item) => (
      <div>
        <Typography.Text>{item.test_dataset_name}</Typography.Text>
        <div><Typography.Text type="secondary" style={{ fontSize: 12 }}>{item.test_dataset_version} · 测试 {item.runs} 次</Typography.Text></div>
      </div>
    ) },
    { title: "mAP50", dataIndex: "map50", key: "map50", width: 90, render: (_, item) => item.map50 != null ? item.map50.toFixed(3) : "—" },
    { title: "mAP50-95", dataIndex: "map50_95", key: "map50_95", width: 96, render: (_, item) => item.map50_95 != null ? item.map50_95.toFixed(3) : "—" },
    { title: "精确率", key: "precision", width: 84, render: (_, item) => percent(item.precision) },
    { title: "召回率", key: "recall", width: 84, render: (_, item) => percent(item.recall) },
    { title: "F1", key: "f1", width: 80, render: (_, item) => item.f1 != null ? item.f1.toFixed(3) : "—" },
    { title: "准确率", key: "accuracy", width: 84, render: (_, item) => percent(item.accuracy) },
    { title: "MAE", key: "mae", width: 80, render: (_, item) => plain(item.mae) },
    { title: "P95 延迟", key: "p95", width: 96, render: (_, item) => item.p95_latency_ms != null ? `${item.p95_latency_ms} ms` : "—" },
    { title: "最近测试", key: "created", width: 140, render: (_, item) => new Date(item.created_at).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }) },
    { title: "操作", key: "actions", width: 90, render: (_, item) => (
      <AntdButton type="link" size="small" disabled={busy} onClick={() => setDetailTarget({
        recordId: item.record_id,
        title: `算法指标 · ${item.service_name || item.service_id}(${item.test_dataset_name})`,
      })}>详情</AntdButton>
    ) },
  ];

  return (
    <div className="fill-col">
      <Toast kind="error" message={error} onClose={() => setError("")} />
      <Toast kind="success" message={notice} onClose={() => setNotice("")} />
      <Card size="small" style={{ marginBottom: 12 }}>
        <Space size={12} wrap>
          <AntdInput.Search
            placeholder="搜索算法服务 / 模型 / 测试数据集名称"
            style={{ width: 300 }}
            allowClear
            onSearch={(value) => setKeyword(value.trim())}
          />
          <Segmented
            value={taskType || "all"}
            onChange={(value) => setTaskType(value === "all" ? "" : String(value))}
            options={[
              { value: "all", label: "全部" },
              { value: "detect", label: "目标检测" },
              { value: "classify", label: "图像分类" },
              { value: "status", label: "状态识别" },
              { value: "reading", label: "读数识别" },
            ]}
          />
          <Typography.Text type="secondary">共 {rows.length} 个组合,每行取该组合最近一次测试的指标。</Typography.Text>
        </Space>
      </Card>
      <Table<MetricsDashboardRow>
        rowKey={(item) => `${item.service_id}:${item.test_dataset_id}`}
        className="fill-table"
        columns={columns}
        dataSource={rows}
        loading={busy}
        pagination={{ pageSize: 20, showSizeChanger: false, hideOnSinglePage: true }}
        locale={{ emptyText: "还没有测试记录" }}
        scroll={{ x: 1420, y: 1 }}
        size="small"
      />
      <RecordDetailDrawer
        recordId={detailTarget?.recordId ?? null}
        title={detailTarget?.title}
        onClose={() => setDetailTarget(null)}
        onNotice={setNotice}
      />
    </div>
  );
}
