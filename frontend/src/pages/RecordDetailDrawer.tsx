import { useEffect, useState } from "react";
import {
  Alert,
  Button as AntdButton,
  Card,
  Drawer,
  Flex,
  Modal,
  Segmented,
  Space,
  Statistic,
  Table,
  Tag as AntdTag,
  Typography,
} from "antd";
import { api, apiUrl } from "../api/client";
import { Toast } from "../components/Toast";
import type { ReviewImageDetail, ReviewMarkValue, TestRecordDetail, TestRecordImage } from "../types";

/**
 * 记录详情抽屉(自包含):指标卡 + 每图结果 + 复核 + 请求参数/回调结果展示。
 * 测试任务的记录列表与算法指标看板共用——传入 recordId 即打开,内部完成
 * 拉取/复核提交/口径切换,不依赖父组件的任何流程状态。
 */
export function RecordDetailDrawer({ recordId, title, onClose, onNotice }: {
  recordId: string | null;
  /** 抽屉标题;缺省用「测试记录 · 模型名 版本」。 */
  title?: string;
  onClose: () => void;
  onNotice?: (message: string) => void;
}) {
  const [recordDetail, setRecordDetail] = useState<TestRecordDetail | null>(null);
  const [reviewTarget, setReviewTarget] = useState<{ recordId: string; detail: ReviewImageDetail } | null>(null);
  const [resultDetail, setResultDetail] = useState<ReviewImageDetail | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setRecordDetail(null);
    if (!recordId) return;
    let cancelled = false;
    setBusy(true);
    api.getTestRecord(recordId)
      .then((detail) => { if (!cancelled) setRecordDetail(detail); })
      .catch((reason) => { if (!cancelled) setError(reason instanceof Error ? reason.message : "加载记录失败。"); })
      .finally(() => { if (!cancelled) setBusy(false); });
    return () => { cancelled = true; };
  }, [recordId]);

  const openReview = async (id: string, imageResultId: string) => {
    setBusy(true);
    try {
      setReviewTarget({ recordId: id, detail: await api.getReviewImageDetail(id, imageResultId) });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "加载复核数据失败。");
    } finally {
      setBusy(false);
    }
  };

  const openResultDetail = async (id: string, imageResultId: string) => {
    setBusy(true);
    try {
      setResultDetail(await api.getReviewImageDetail(id, imageResultId));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "加载每图详情失败。");
    } finally {
      setBusy(false);
    }
  };

  const finishReview = async (id: string) => {
    setBusy(true);
    try {
      await api.finishReview(id);
      setRecordDetail(await api.getTestRecord(id));
      onNotice?.("复核完成,已生成复核口径指标。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "完成复核失败。");
    } finally {
      setBusy(false);
    }
  };

  const heading = title ?? `测试记录 · ${recordDetail?.model_name ?? ""} ${recordDetail?.model_version ?? ""}`;

  return (
    <>
      <Toast kind="error" message={error} onClose={() => setError("")} />
      <Drawer title={heading} open={Boolean(recordId)} onClose={onClose} width={760}>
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
            onNotice?.("复核标记已保存,全部复核后点「完成复核」生成复核口径。");
          }}
        />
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
