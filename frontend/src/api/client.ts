import type {
  Annotation,
  ClassLabel,
  ClassTemplate,
  Dataset,
  DatasetYoloMergeResult,
  DatasetVersion,
  DatasetQualityReport,
  DuplicateReport,
  ImageItem,
  ImageListFilters,
  ImageNeighbors,
  ImagePage,
  SplitName,
  TaskType,
  TrainingLog,
  TrainingTask,
  ModelVersion,
  OmConvertJob,
  PluginMeta,
  InferenceResult,
  ModelComparison,
  ModelEvaluationRecord,
  ModelTestRecord,
  AutoAnnotationLog,
  AutoAnnotationTask,
  SamPrediction,
  SamSettings,
  WebhookSettings,
  WebhookDeliveryResult,
  LLMSettings,
  LLMConnectionTestResult,
  LLMAuthScheme,
  FtpSettings,
  FtpConnectionTestResult,
  FtpEntry,
  FtpListResult,
  SourceDataset, SourceStats,
  SourceImagePage,
  SourceTag,
  TagTemplate,
  MaterialType,
  SystemInfo,
  RuntimeLogResponse,
  PluginLogEntry,
  VideoImportTask,
  BaseWeight,
  TrainingDevice,
  TrainingNode,
  TrainingNodeStatus,
  TrainingNodeTestResult,
  ValidationReport,
  TestDataset,
  TestTaskType,
  TestPurposeTag,
  TestClassLabel,
  TestImage,
  TestImagePage,
  TestImageNeighbors,
  TestAnnotation,
  AlgorithmService,
  ServiceRequestConfig,
  ServiceParseConfig,
  ServiceDeployConfig,
  ServicePrecheckResult,
  ServiceValidateResult,
  DeployNode,
  TestTask,
  TestRecordSummary,
  MetricsDashboardRow,
  TestRecordDetail,
  TestRecordImage,
  ReviewImageDetail,
  ReviewMark,
  RecordCompareResult,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export type UploadProgress = { loaded: number; total: number; percent: number };

// fetch 无法报告请求体上传进度；需要 onProgress 的上传走 XHR，其余仍走 request()。
function uploadForm<T>(path: string, form: FormData, onProgress?: (progress: UploadProgress) => void): Promise<T> {
  if (!onProgress) return request<T>(path, { method: "POST", body: form });
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl(path));
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress({ loaded: event.loaded, total: event.total, percent: Math.min(100, (event.loaded / event.total) * 100) });
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve((xhr.status === 204 ? undefined : xhr.response) as T);
        return;
      }
      let message = `Request failed (${xhr.status})`;
      const body = xhr.response as { error?: { message?: string } } | null;
      if (body?.error?.message) message = body.error.message;
      reject(new Error(message));
    };
    xhr.onerror = () => reject(new Error("网络错误，上传中断。"));
    xhr.onabort = () => reject(new Error("上传已取消。"));
    xhr.send(form);
  });
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as {
        error?: { message?: string };
        // FastAPI 校验错误(422):detail 为逐字段条目,如 {loc: ["body","base_image"], msg: "Field required"}
        detail?: Array<{ msg?: string; loc?: unknown[] }> | string;
      };
      message = body.error?.message
        ?? (Array.isArray(body.detail) && body.detail.length
          ? body.detail.map((item) => `${(item.loc ?? []).filter((part) => part !== "body").join(".")}${item.msg ? `: ${item.msg}` : ""}`).join("; ")
          : typeof body.detail === "string" ? body.detail : message);
    } catch {
      // Keep the HTTP status when the server does not return JSON.
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

const json = (body: unknown, method = "POST"): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export type DatasetImportResult = { dataset: Dataset; imported_images?: number; imported_annotations?: number };

export type FtpSyncProgressEvent = { stage: "download" | "save"; synced: number; skipped: number };
export type FtpSyncResult = { synced: number; skipped: number; truncated: boolean };

export const api = {
  getSystemInfo: () => request<SystemInfo>("/api/system/info"),
  getSamSettings: () => request<SamSettings>("/api/settings/sam"),
  updateSamSettings: (payload: Omit<SamSettings, "model_configured">) => request<SamSettings>("/api/settings/sam", json(payload, "PUT")),
  getLlmSettings: () => request<LLMSettings>("/api/settings/llm"),
  updateLlmSettings: (payload: Omit<LLMSettings, "api_key_configured"> & { api_key?: string }) =>
    request<LLMSettings>("/api/settings/llm", json(payload, "PUT")),
  testLlmConnection: (payload: {
    api_base: string;
    model: string;
    api_key?: string;
    timeout_seconds: number;
    auth_scheme: LLMAuthScheme;
    auth_header_name: string;
  }) => request<LLMConnectionTestResult>("/api/settings/llm/test", json(payload)),
  getFtpSettings: () => request<FtpSettings>("/api/ftp/config"),
  updateFtpSettings: (payload: Omit<FtpSettings, "password_configured"> & { password?: string }) =>
    request<FtpSettings>("/api/ftp/config", json(payload, "PUT")),
  testFtpConnection: () => request<FtpConnectionTestResult>("/api/ftp/config/test", json({})),
  getWebhookSettings: () => request<WebhookSettings>("/api/settings/webhook"),
  updateWebhookSettings: (payload: WebhookSettings) => request<WebhookSettings>("/api/settings/webhook", json(payload, "PUT")),
  testWebhook: () => request<WebhookDeliveryResult>("/api/settings/webhook/test", json({})),
  listFtp: (path: string) => request<FtpListResult>(`/api/ftp/list?path=${encodeURIComponent(path)}`),
  ftpDownloadUrl: (path: string) => apiUrl(`/api/ftp/download?path=${encodeURIComponent(path)}`),
  uploadFtp: async (directory: string, files: File[], onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    form.append("directory", directory);
    files.forEach((file) => form.append("files", file));
    return uploadForm<{ uploaded: FtpEntry[] }>("/api/ftp/upload", form, onProgress);
  },
  ftpMkdir: (path: string) => request<FtpEntry>("/api/ftp/mkdir", json({ path })),
  ftpRename: (source: string, target: string) => request<{ ok: boolean }>("/api/ftp/rename", json({ source, target })),
  ftpDelete: (path: string) => request<{ ok: boolean }>("/api/ftp/delete", json({ path })),
  listSourceDatasets: () => request<SourceDataset[]>("/api/source-datasets"),
  sourceStats: () => request<SourceStats>("/api/source-datasets/stats"),
  createSourceDataset: (name: string, description?: string, materialTypes?: string[]) =>
    request<SourceDataset>("/api/source-datasets", json({ name, description: description || null, material_types: materialTypes?.length ? materialTypes : null })),
  updateSourceDataset: (datasetId: string, payload: { name?: string; description?: string | null; material_types?: string[] | null }) =>
    request<SourceDataset>(`/api/source-datasets/${datasetId}`, json(payload, "PATCH")),
  deleteSourceDataset: (datasetId: string) => request<void>(`/api/source-datasets/${datasetId}`, { method: "DELETE" }),
  listSourceImages: (datasetId: string, options: { offset?: number; limit?: number; tagIds?: string[]; tagMatch?: "all" | "any"; tagValues?: Record<string, string>; query?: string } = {}) => {
    const params = new URLSearchParams();
    if (options.offset) params.set("offset", String(options.offset));
    if (options.limit) params.set("limit", String(options.limit));
    options.tagIds?.forEach((id) => params.append("tag_ids", id));
    if (options.tagValues && Object.keys(options.tagValues).length) params.set("tag_values", JSON.stringify(options.tagValues));
    if (options.tagMatch) params.set("tag_match", options.tagMatch);
    if (options.query) params.set("query", options.query);
    const suffix = params.toString() ? `?${params.toString()}` : "";
    return request<SourceImagePage>(`/api/source-datasets/${datasetId}/images${suffix}`);
  },
  uploadSourceImages: async (datasetId: string, files: File[], tagIds: string[] = [], tagValues: Record<string, string> = {}, onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    tagIds.forEach((tagId) => form.append("tag_ids", tagId));
    if (Object.keys(tagValues).length) form.append("tag_values", JSON.stringify(tagValues));
    return uploadForm<{ imported: number; invalid: number }>(`/api/source-datasets/${datasetId}/images/upload`, form, onProgress);
  },
  batchUpdateSourceImageTags: (datasetId: string, imageIds: string[], tagIds: string[], remove = false, tagValues: Record<string, string> = {}) =>
    request<{ updated: number }>(`/api/source-datasets/${datasetId}/images/batch-tags`, json({ image_ids: imageIds, tag_ids: tagIds, remove, ...(Object.keys(tagValues).length ? { tag_values: tagValues } : {}) })),
  syncSourceFromFtp: async (
    datasetId: string,
    payload: { path: string; recursive: boolean; filePaths?: string[]; tagIds?: string[]; tagValues?: Record<string, string> },
    onEvent?: (event: FtpSyncProgressEvent) => void,
  ): Promise<FtpSyncResult> => {
    const response = await fetch(
      apiUrl(`/api/source-datasets/${datasetId}/images/ftp-sync`),
      json({
        path: payload.path,
        recursive: payload.recursive,
        ...(payload.filePaths?.length ? { file_paths: payload.filePaths } : {}),
        ...(payload.tagIds?.length ? { tag_ids: payload.tagIds } : {}),
        ...(payload.tagValues && Object.keys(payload.tagValues).length ? { tag_values: payload.tagValues } : {}),
      }),
    );
    if (!response.ok || !response.body) {
      let text = `Request failed (${response.status})`;
      try {
        const body = (await response.json()) as { error?: { message?: string } };
        text = body.error?.message ?? text;
      } catch {
        // 服务端未返回 JSON 时保留 HTTP 状态描述。
      }
      throw new Error(text);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result: FtpSyncResult | undefined;
    const consume = (block: string) => {
      const dataLine = block.split("\n").find((line) => line.startsWith("data: "));
      if (!dataLine) return;
      const event = JSON.parse(dataLine.slice(6)) as
        | ({ type: "progress" } & FtpSyncProgressEvent)
        | ({ type: "done" } & FtpSyncResult)
        | { type: "error"; message: string };
      if (event.type === "error") throw new Error(event.message);
      if (event.type === "done") {
        result = { synced: event.synced, skipped: event.skipped, truncated: event.truncated };
        return;
      }
      onEvent?.({ stage: event.stage, synced: event.synced, skipped: event.skipped });
    };
    for (;;) {
      const { value, done: finished } = await reader.read();
      if (finished) break;
      buffer += decoder.decode(value, { stream: true });
      for (;;) {
        const index = buffer.indexOf("\n\n");
        if (index < 0) break;
        consume(buffer.slice(0, index));
        buffer = buffer.slice(index + 2);
      }
    }
    if (buffer.trim()) consume(buffer);
    if (!result) throw new Error("FTP 同步中断，请重试。");
    return result;
  },
  updateSourceImage: (datasetId: string, imageId: string, payload: { file_name?: string; tag_ids?: string[]; tag_values?: Record<string, string> }) =>
    request<SourceImagePage["items"][number]>(`/api/source-datasets/${datasetId}/images/${imageId}`, json(payload, "PATCH")),
  translateClassNames: (datasetId: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return uploadForm<{ dataset_id: string; total_classes: number; updated: number; renamed: Array<{ class_index: number; old_name: string; new_name: string }> }>(`/api/datasets/${datasetId}/classes/translate`, form);
  },
  deleteDatasetImage: (datasetId: string, imageId: string) =>
    request<void>(`/api/datasets/${datasetId}/images/${imageId}`, { method: "DELETE" }),
  deleteDatasetImages: (datasetId: string, imageIds: string[]) =>
    request<{ deleted: number; split_counts: Record<string, number> }>(`/api/datasets/${datasetId}/images/bulk-delete`, json({ image_ids: imageIds })),
  deleteSourceImage: (datasetId: string, imageId: string) =>
    request<void>(`/api/source-datasets/${datasetId}/images/${imageId}`, { method: "DELETE" }),
  listTagTemplates: () => request<TagTemplate[]>("/api/tag-templates"),
  createTagTemplate: (payload: { name: string; color: string; values?: string[] | null; description?: string | null; material_types?: string[] | null }) =>
    request<TagTemplate>("/api/tag-templates", json(payload)),
  updateTagTemplate: (id: string, payload: { name?: string; color?: string; values?: string[] | null; value_renames?: Record<string, string>; description?: string | null; material_types?: string[] | null }) =>
    request<TagTemplate>(`/api/tag-templates/${id}`, json(payload, "PATCH")),
  deleteTagTemplate: (id: string) => request<void>(`/api/tag-templates/${id}`, { method: "DELETE" }),
  syncTagTemplates: (datasetId: string) => request<TagTemplate[]>(`/api/tag-templates/sync/${datasetId}`, json({})),
  listMaterialTypes: () => request<MaterialType[]>("/api/material-types"),
  createMaterialType: (payload: { name: string; description?: string | null }) =>
    request<MaterialType>("/api/material-types", json(payload)),
  updateMaterialType: (id: string, payload: { name?: string; description?: string | null }) =>
    request<MaterialType>(`/api/material-types/${id}`, json(payload, "PATCH")),
  deleteMaterialType: (id: string) => request<void>(`/api/material-types/${id}`, { method: "DELETE" }),
  listSourceTags: (datasetId: string) => request<SourceTag[]>(`/api/source-datasets/${datasetId}/tags`),
  createSourceTag: (datasetId: string, name: string, color = "#3157d5", values?: string[] | null) =>
    request<SourceTag>(`/api/source-datasets/${datasetId}/tags`, json({ name, color, values: values ?? null })),
  updateSourceTag: (datasetId: string, tagId: string, payload: { name?: string; color?: string; values?: string[] | null }) =>
    request<SourceTag>(`/api/source-datasets/${datasetId}/tags/${tagId}`, json(payload, "PATCH")),
  deleteSourceTag: (datasetId: string, tagId: string) =>
    request<void>(`/api/source-datasets/${datasetId}/tags/${tagId}`, { method: "DELETE" }),
  listDatasets: () => request<Dataset[]>("/api/datasets"),
  createDataset: (name: string, taskType: TaskType, description?: string, poseConfig?: { kpt_count: number; kpt_dim: number }, modelName?: string) =>
    request<Dataset>("/api/datasets", json({ name, task_type: taskType, description: description || null, ...(poseConfig ? { pose_config: poseConfig } : {}), ...(modelName?.trim() ? { model_name: modelName.trim() } : {}) })),
  deleteDataset: (datasetId: string) => request<void>(`/api/datasets/${datasetId}`, { method: "DELETE" }),
  listDatasetVersions: (datasetId: string) => request<DatasetVersion[]>(`/api/datasets/${datasetId}/versions`),
  updateDataset: (datasetId: string, payload: { name?: string; model_name?: string | null; description?: string | null }) =>
    request<Dataset>(`/api/datasets/${datasetId}`, json(payload, "PATCH")),
  getDatasetSplitCounts: (datasetId: string) => request<Record<string, number>>(`/api/datasets/${datasetId}/split-counts`),
  createDatasetVersion: (datasetId: string, note?: string, versionLabel?: string) =>
    request<DatasetVersion>(
      `/api/datasets/${datasetId}/versions`,
      json({ note: note?.trim() || null, version_label: versionLabel?.trim() || null }),
    ),
  renameDatasetVersion: (datasetId: string, versionId: string, versionLabel: string) =>
    request<DatasetVersion>(`/api/datasets/${datasetId}/versions/${versionId}`, json({ version_label: versionLabel }, "PATCH")),
  activateDatasetVersion: (datasetId: string, versionId: string) =>
    request<{ version: DatasetVersion; restored_images: number; skipped_images: number }>(
      `/api/datasets/${datasetId}/versions/${versionId}/activate`,
      json({}),
    ),
  cloneDatasetVersion: (datasetId: string, versionId: string, name: string, description?: string) =>
    request<{ dataset: Dataset; imported_images: number; imported_annotations: number; skipped_images: number }>(
      `/api/datasets/${datasetId}/versions/${versionId}/clone`,
      json({ name, description: description?.trim() || null }),
    ),
  cloneDataset: (datasetId: string, name: string, description?: string) =>
    request<{ dataset: Dataset; imported_images: number; imported_annotations: number; skipped_images: number }>(
      `/api/datasets/${datasetId}/clone`,
      json({ version_id: null, name, description: description?.trim() || null }),
    ),
  deleteDatasetVersion: (datasetId: string, versionId: string) =>
    request<void>(`/api/datasets/${datasetId}/versions/${versionId}`, { method: "DELETE" }),
  listClasses: (datasetId: string) => request<ClassLabel[]>(`/api/datasets/${datasetId}/classes`),
  createClass: (datasetId: string, name: string, color = "#22c55e", sam3Prompt?: string) =>
    request<ClassLabel>(`/api/datasets/${datasetId}/classes`, json({ name, color, ...(sam3Prompt !== undefined ? { sam3_prompt: sam3Prompt } : {}) })),
  patchClass: (datasetId: string, classId: string, payload: { name?: string; color?: string; sam3_prompt?: string }) =>
    request<ClassLabel>(`/api/datasets/${datasetId}/classes/${classId}`, json(payload, "PATCH")),
  deleteClass: (datasetId: string, classId: string) =>
    request<void>(`/api/datasets/${datasetId}/classes/${classId}`, { method: "DELETE" }),
  importClasses: (datasetId: string, templateIds: string[]) =>
    request<{ imported: ClassLabel[]; skipped_names: string[] }>(`/api/datasets/${datasetId}/classes/import`, json({ template_ids: templateIds })),
  listClassTemplates: () => request<ClassTemplate[]>("/api/class-templates"),
  createClassTemplate: (payload: { name: string; color: string; sam3_prompt?: string }) =>
    request<ClassTemplate>("/api/class-templates", json(payload)),
  updateClassTemplate: (templateId: string, payload: { name?: string; color?: string; sam3_prompt?: string }) =>
    request<ClassTemplate>(`/api/class-templates/${templateId}`, json(payload, "PATCH")),
  deleteClassTemplate: (templateId: string) => request<void>(`/api/class-templates/${templateId}`, { method: "DELETE" }),
  translateSam3Prompt: (name: string) => request<{ sam3_prompt: string | null; source: string }>("/api/class-templates/translate", json({ name })),
  /** 数据库分页的图片列表:只取一页,筛选与定位都在服务端完成。 */
  listImagesPage: (datasetId: string, offset: number, limit: number, filters: ImageListFilters = {}) => {
    const params = new URLSearchParams({ offset: String(offset), limit: String(limit) });
    if (filters.split) params.set("split", filters.split);
    if (filters.status) params.set("status", filters.status);
    if (filters.anchor) params.set("anchor", filters.anchor);
    return request<ImagePage>(`/api/datasets/${datasetId}/images?${params.toString()}`);
  },
  getImage: (datasetId: string, imageId: string) => request<ImageItem>(`/api/datasets/${datasetId}/images/${imageId}`),
  imageNeighbors: (datasetId: string, imageId: string) => request<ImageNeighbors>(`/api/datasets/${datasetId}/images/${imageId}/neighbors`),
  uploadImages: async (datasetId: string, files: File[], split: SplitName, onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    form.append("split", split);
    return uploadForm<{ imported: number; items: ImageItem[]; duplicates?: string[] }>(`/api/datasets/${datasetId}/images/upload`, form, onProgress);
  },
  updateImageSplit: (datasetId: string, imageId: string, split: SplitName) =>
    request<ImageItem>(`/api/datasets/${datasetId}/images/${imageId}`, json({ split }, "PATCH")),
  syncDatasetFromSource: (datasetId: string, payload: { sourceDatasetId: string; tagIds?: string[]; tagMatch?: "all" | "any"; tagValues?: Record<string, string>; imageIds?: string[]; split: SplitName }) =>
    request<{ imported: number; skipped: number }>(`/api/datasets/${datasetId}/images/from-source`, json({
      source_dataset_id: payload.sourceDatasetId,
      tag_ids: payload.tagIds?.length ? payload.tagIds : null,
      tag_match: payload.tagMatch ?? "all",
      tag_values: payload.tagValues && Object.keys(payload.tagValues).length ? payload.tagValues : null,
      image_ids: payload.imageIds?.length ? payload.imageIds : null,
      split: payload.split,
    })),
  updateImageSplits: (datasetId: string, imageIds: string[], split: SplitName) => request<{ updated: number; split_counts: Record<SplitName, number> }>(`/api/datasets/${datasetId}/images/bulk-split`, json({ image_ids: imageIds, split })),
  autoSplitImages: (datasetId: string, data: { train_ratio: number; val_ratio: number; test_ratio: number; seed: number }) => request<{ updated: number; split_counts: Record<SplitName, number> }>(`/api/datasets/${datasetId}/images/auto-split`, json(data)),
  scanImages: (datasetId: string, path: string, split: SplitName) =>
    request<{ total_found: number; imported: number; skipped: number; invalid: number }>(`/api/datasets/${datasetId}/images/scan`, json({ path, recursive: true, split })),
  getAnnotations: (datasetId: string, imageId: string) =>
    request<Annotation[]>(`/api/datasets/${datasetId}/images/${imageId}/annotations`),
  replaceAnnotations: (datasetId: string, imageId: string, annotations: unknown[]) =>
    request<Annotation[]>(`/api/datasets/${datasetId}/images/${imageId}/annotations`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ annotations }),
    }),
  samPredict: (payload: { image_id: string; class_id: string; prompt_type: "box" | "point"; box?: { x: number; y: number; width: number; height: number }; points?: { x: number; y: number; label?: 0 | 1 }[] }) =>
    request<SamPrediction>("/api/sam/predict", json(payload)),
  validateDataset: (datasetId: string) => request<ValidationReport>(`/api/datasets/${datasetId}/validate`, { method: "POST" }),
  qualityReport: (datasetId: string) => request<DatasetQualityReport>(`/api/datasets/${datasetId}/quality/report`),
  duplicateReport: (datasetId: string) => request<DuplicateReport>(`/api/datasets/${datasetId}/duplicates`),
  createVideoImport: async (payload: { file: File; name: string; taskType: TaskType; split: SplitName; samplingMode: "fps" | "interval_seconds" | "frame_interval"; samplingValue: number; startSeconds: number; endSeconds?: number; splitStrategy: "single" | "time_blocks"; timeBlockSeconds: number; trainRatio: number; valRatio: number; testRatio: number; kptCount?: number }, onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    form.append("file", payload.file);
    form.append("name", payload.name);
    form.append("task_type", payload.taskType);
    form.append("split", payload.split);
    if (payload.kptCount !== undefined) form.append("kpt_count", String(payload.kptCount));
    form.append("sampling_mode", payload.samplingMode);
    form.append("sampling_value", String(payload.samplingValue));
    form.append("start_seconds", String(payload.startSeconds));
    if (payload.endSeconds !== undefined) form.append("end_seconds", String(payload.endSeconds));
    form.append("split_strategy", payload.splitStrategy);
    form.append("time_block_seconds", String(payload.timeBlockSeconds));
    form.append("train_ratio", String(payload.trainRatio));
    form.append("val_ratio", String(payload.valRatio));
    form.append("test_ratio", String(payload.testRatio));
    return uploadForm<VideoImportTask>("/api/video-imports", form, onProgress);
  },
  getVideoImport: (taskId: string) => request<VideoImportTask>(`/api/video-imports/${taskId}`),
  startVideoImport: (taskId: string) => request<VideoImportTask>(`/api/video-imports/${taskId}/start`, { method: "POST" }),
  retryVideoImport: (taskId: string) => request<VideoImportTask>(`/api/video-imports/${taskId}/retry`, { method: "POST" }),
  importYolo: async (file: File, name: string, taskType: TaskType, wait = true, modelName?: string, onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    form.append("file", file);
    form.append("name", name);
    form.append("task_type", taskType);
    if (modelName?.trim()) form.append("model_name", modelName.trim());
    return uploadForm<DatasetImportResult>(`/api/datasets/import/yolo${wait ? "" : "?wait=false"}`, form, onProgress);
  },
  imageThumbnailUrl: (imageId: string) => apiUrl(`/api/images/${imageId}/thumbnail`),
  imageUrl: (imageId: string) => apiUrl(`/api/images/${imageId}/file`),

  // -- 算法测试模块:测试数据集与预期结果标注 --

  listTestDatasets: () => request<TestDataset[]>("/api/algorithm-test/datasets"),
  createTestDataset: (payload: { name: string; task_type: TestTaskType; purpose_tag?: TestPurposeTag | null; ftp_dir?: string | null; notes?: string | null }) =>
    request<TestDataset>("/api/algorithm-test/datasets", json(payload)),
  getTestDataset: (testDatasetId: string) => request<TestDataset>(`/api/algorithm-test/datasets/${testDatasetId}`),
  patchTestDataset: (testDatasetId: string, payload: { name?: string; version?: string; purpose_tag?: TestPurposeTag | null; ftp_dir?: string | null; notes?: string | null }) =>
    request<TestDataset>(`/api/algorithm-test/datasets/${testDatasetId}`, json(payload, "PATCH")),
  deleteTestDataset: (testDatasetId: string) => request<void>(`/api/algorithm-test/datasets/${testDatasetId}`, { method: "DELETE" }),
  createTestDatasetFromFtp: (payload: { name: string; task_type: TestTaskType; purpose_tag?: TestPurposeTag | null; ftp_dir?: string | null; notes?: string | null; path: string; source: "zip" | "dir" }) =>
    request<TestDataset>("/api/algorithm-test/datasets/from-ftp", json(payload)),
  cancelTestDatasetImport: (testDatasetId: string) => request<TestDataset>(`/api/algorithm-test/datasets/${testDatasetId}/import/cancel`, json({})),
  listTestClasses: (testDatasetId: string) => request<TestClassLabel[]>(`/api/algorithm-test/datasets/${testDatasetId}/classes`),
  createTestClass: (testDatasetId: string, name: string, color = "#22c55e") =>
    request<TestClassLabel>(`/api/algorithm-test/datasets/${testDatasetId}/classes`, json({ name, color })),
  patchTestClass: (testDatasetId: string, classId: string, payload: { name?: string; color?: string }) =>
    request<TestClassLabel>(`/api/algorithm-test/datasets/${testDatasetId}/classes/${classId}`, json(payload, "PATCH")),
  deleteTestClass: (testDatasetId: string, classId: string) =>
    request<void>(`/api/algorithm-test/datasets/${testDatasetId}/classes/${classId}`, { method: "DELETE" }),
  importTestClasses: (testDatasetId: string, templateIds: string[]) =>
    request<{ imported: TestClassLabel[]; skipped_names: string[] }>(`/api/algorithm-test/datasets/${testDatasetId}/classes/import`, json({ template_ids: templateIds })),
  uploadTestImages: async (testDatasetId: string, files: File[], onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    return uploadForm<{ imported: number; items: TestImage[]; duplicates: string[] }>(`/api/algorithm-test/datasets/${testDatasetId}/images/upload`, form, onProgress);
  },
  syncTestImagesFromSource: (testDatasetId: string, payload: { source_dataset_id: string; tag_ids?: string[]; tag_match?: "all" | "any"; tag_values?: Record<string, string> }) =>
    request<{ imported: number; duplicates: number; skipped: number }>(`/api/algorithm-test/datasets/${testDatasetId}/images/from-source`, json(payload)),
  listTestImagesPage: (testDatasetId: string, offset: number, limit: number, filters: { status?: "" | "marked" | "unmarked"; anchor?: string } = {}) => {
    const params = new URLSearchParams({ offset: String(offset), limit: String(limit) });
    if (filters.status) params.set("status", filters.status);
    if (filters.anchor) params.set("anchor", filters.anchor);
    return request<TestImagePage>(`/api/algorithm-test/datasets/${testDatasetId}/images?${params.toString()}`);
  },
  testImageNeighbors: (testDatasetId: string, imageId: string) => request<TestImageNeighbors>(`/api/algorithm-test/datasets/${testDatasetId}/images/${imageId}/neighbors`),
  patchTestImage: (testDatasetId: string, imageId: string, payload: { point_id?: string | null }) =>
    request<TestImage>(`/api/algorithm-test/datasets/${testDatasetId}/images/${imageId}`, json(payload, "PATCH")),
  deleteTestImage: (testDatasetId: string, imageId: string) =>
    request<void>(`/api/algorithm-test/datasets/${testDatasetId}/images/${imageId}`, { method: "DELETE" }),
  getTestAnnotations: (testDatasetId: string, imageId: string) =>
    request<TestAnnotation[]>(`/api/algorithm-test/datasets/${testDatasetId}/images/${imageId}/annotations`),
  replaceTestAnnotations: (testDatasetId: string, imageId: string, annotations: unknown[]) =>
    request<TestAnnotation[]>(`/api/algorithm-test/datasets/${testDatasetId}/images/${imageId}/annotations`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ annotations }),
    }),
  testImageThumbnailUrl: (imageId: string) => apiUrl(`/api/algorithm-test/images/${imageId}/thumbnail`),
  testImageUrl: (imageId: string) => apiUrl(`/api/algorithm-test/images/${imageId}/file`),
  listAlgorithmServices: () => request<AlgorithmService[]>("/api/algorithm-test/services"),
  getAlgorithmService: (serviceId: string) => request<AlgorithmService>(`/api/algorithm-test/services/${serviceId}`),
  createAlgorithmService: (payload: {
    name: string;
    algo_name: string;
    node_id: string;
    request_config: ServiceRequestConfig;
    parse_config: ServiceParseConfig;
    deploy_config: ServiceDeployConfig;
  }) => request<AlgorithmService>("/api/algorithm-test/services", json(payload)),
  precheckAlgorithmService: (payload: { algo_name: string; node_id: string; base_image: string; port?: number | null }) =>
    request<ServicePrecheckResult>("/api/algorithm-test/services/precheck", json(payload)),
  updateAlgorithmService: (serviceId: string, payload: {
    name?: string;
    algo_name?: string;
    node_id?: string;
    request_config?: { method?: string; url_template: string; headers?: Record<string, string>; body_template?: Record<string, unknown> | null };
    parse_config?: { root_path?: string; label_path?: string; score_path?: string; bbox_path?: string; bbox_format?: string; polygon_path?: string | null; type_class_map?: Record<string, string>; sample_response?: string | null };
    deploy_config?: {
      base_image?: string;
      container_name?: string;
      container_port?: number | null;
      host_port?: number | null;
      start_cmd?: string;
      model_target_dir?: string;
      health_timeout_s?: number;
      restart_policy?: string;
      gpu_device?: string | null;
      network?: string;
      response_mode?: string;
      callback_timeout_s?: number;
      task_type_map?: Record<string, string>;
      env?: Record<string, string>;
    };
  }) => request<AlgorithmService>(`/api/algorithm-test/services/${serviceId}`, json(payload, "PATCH")),
  startAlgorithmService: (serviceId: string) => request<AlgorithmService>(`/api/algorithm-test/services/${serviceId}/start`, json({})),
  stopAlgorithmService: (serviceId: string) => request<AlgorithmService>(`/api/algorithm-test/services/${serviceId}/stop`, json({})),
  redeployAlgorithmService: (serviceId: string) => request<AlgorithmService>(`/api/algorithm-test/services/${serviceId}/redeploy`, json({})),
  algorithmServiceLogs: (serviceId: string, tail = 400) => request<{ service_id: string; logs: string }>(`/api/algorithm-test/services/${serviceId}/logs?tail=${tail}`),
  algorithmServiceDeployLogs: (serviceId: string) => request<{ service_id: string; logs: string }>(`/api/algorithm-test/services/${serviceId}/deploy-logs`),
  deleteAlgorithmService: (serviceId: string) => request<void>(`/api/algorithm-test/services/${serviceId}`, { method: "DELETE" }),
  validateAlgorithmService: (serviceId: string, payload: { test_dataset_id: string; image_id: string; confidence?: number; iou?: number }) =>
    request<ServiceValidateResult>(`/api/algorithm-test/services/${serviceId}/validate`, json(payload)),
  listDeployNodes: () => request<DeployNode[]>("/api/algorithm-test/deploy/nodes"),
  listDeployNodeImages: (nodeId: string) =>
    request<{ images: Array<{ name: string; id: string; size: string }> }>(`/api/algorithm-test/deploy/nodes/${nodeId}/images`),
  createDeployNode: (name: string, url: string, token: string) =>
    request<TrainingNode>("/api/algorithm-test/deploy/nodes", json({ name, url, token, enabled: true })),
  deleteDeployNode: (nodeId: string) => request<void>(`/api/algorithm-test/deploy/nodes/${nodeId}`, { method: "DELETE" }),
  testDeployNode: (url: string, token: string) =>
    request<TrainingNodeTestResult>("/api/algorithm-test/deploy/nodes/test", json({ url, token })),
  createTestTask: (payload: { name: string; service_id: string; test_dataset_id: string; confidence: number; iou: number; warmup_discard?: number; tolerance?: number }) =>
    request<TestTask>("/api/algorithm-test/tasks", json(payload)),
  listTestTasks: (status?: string) => request<TestTask[]>(`/api/algorithm-test/tasks${status ? `?status=${status}` : ""}`),
  getTestTask: (taskId: string) => request<TestTask>(`/api/algorithm-test/tasks/${taskId}`),
  cancelTestTask: (taskId: string) => request<TestTask>(`/api/algorithm-test/tasks/${taskId}/cancel`, json({})),
  deleteTestTask: (taskId: string) => request<void>(`/api/algorithm-test/tasks/${taskId}`, { method: "DELETE" }),
  rerunTestTask: (taskId: string) => request<TestTask>(`/api/algorithm-test/tasks/${taskId}/rerun`, json({})),
  listTestRecords: () => request<TestRecordSummary[]>("/api/algorithm-test/records"),
  getMetricsDashboard: (q = "", taskType = "") =>
    request<MetricsDashboardRow[]>(`/api/algorithm-test/dashboard?q=${encodeURIComponent(q)}&task_type=${encodeURIComponent(taskType)}`),
  getTestRecord: (recordId: string) => request<TestRecordDetail>(`/api/algorithm-test/records/${recordId}`),
  getTestRecordImages: (recordId: string, offset = 0, limit = 50) =>
    request<{ items: TestRecordImage[]; total: number; offset: number }>(`/api/algorithm-test/records/${recordId}/images?offset=${offset}&limit=${limit}`),
  getReviewImageDetail: (recordId: string, imageResultId: string) =>
    request<ReviewImageDetail>(`/api/algorithm-test/records/${recordId}/images/${imageResultId}/detail`),
  submitReviewMarks: (recordId: string, marks: Array<{ image_result_id: string; target: "prediction" | "match"; target_index: number; mark: string; note?: string | null }>) =>
    request<{ accepted: number }>(`/api/algorithm-test/records/${recordId}/reviews`, json({ marks })),
  finishReview: (recordId: string) =>
    request<{ id: string; metrics_reviewed: unknown }>(`/api/algorithm-test/records/${recordId}/finish-review`, json({})),
  compareRecords: (recordA: string, recordB: string) =>
    request<RecordCompareResult>("/api/algorithm-test/records/compare", json({ record_a: recordA, record_b: recordB })),
  pushAlgorithmUpdate: (payload: { model_id: string; target_url: string; ftp_dir?: string; timeout_s?: number }) =>
    request<{ request_id: string; status: string; algorithm_path: string; message: string }>("/api/algorithm-test/appendix-n/algorithm-update", json(payload)),
  listWeights: () => request<{ items: BaseWeight[] }>("/api/weights"),
  uploadWeight: async (file: File, onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    form.append("file", file);
    return uploadForm<BaseWeight>("/api/weights", form, onProgress);
  },
  deleteWeight: (name: string) => request<void>(`/api/weights/${encodeURIComponent(name)}`, { method: "DELETE" }),
  mergeDatasetFromFtp: (datasetId: string, payload: { path: string; source: "zip" | "dir" }) =>
    request<{ dataset: Dataset }>(`/api/datasets/${datasetId}/images/merge-from-ftp`, json(payload)),
  mergeDatasetYoloZip: async (datasetId: string, file: File, onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    form.append("file", file);
    return uploadForm<{ dataset: Dataset }>(`/api/datasets/${datasetId}/images/upload-yolo`, form, onProgress);
  },
  cancelDatasetImport: (datasetId: string) => request<Dataset>(`/api/datasets/${datasetId}/import/cancel`, json({})),
  importDatasetFromFtp: (payload: { path: string; name: string; model_name?: string; task_type: TaskType; format: "yolo" | "coco"; source?: "zip" | "dir"; description?: string }, wait = true) =>
    request<DatasetImportResult>(`/api/datasets/import/from-ftp${wait ? "" : "?wait=false"}`, json(payload)),
  exportYoloUrl: (datasetId: string) => apiUrl(`/api/datasets/${datasetId}/export/yolo`),
  exportCocoUrl: (datasetId: string) => apiUrl(`/api/datasets/${datasetId}/export/coco`),
  importCoco: async (file: File, name: string, taskType: TaskType, wait = true, modelName?: string, onProgress?: (progress: UploadProgress) => void) => { const form = new FormData(); form.append("file", file); form.append("name", name); form.append("task_type", taskType); if (modelName?.trim()) form.append("model_name", modelName.trim()); return uploadForm<DatasetImportResult>(`/api/datasets/import/coco${wait ? "" : "?wait=false"}`, form, onProgress); },
  tileDataset: (datasetId: string, data: { name: string; description?: string; tile_size: number; overlap: number; keep_empty_tiles: boolean }) => request<{ dataset_id: string; source_dataset_id: string; generated_images: number; generated_annotations: number; skipped_empty_tiles: number }>(`/api/datasets/${datasetId}/tile`, json(data)),
  listTrainingTasks: (datasetId?: string, datasetVersion?: number) => {
    const params = new URLSearchParams();
    if (datasetId) params.set("dataset_id", datasetId);
    if (datasetVersion) params.set("dataset_version", String(datasetVersion));
    const suffix = params.toString() ? `?${params.toString()}` : "";
    return request<{ items: TrainingTask[] }>(`/api/training/tasks${suffix}`);
  },
  listTrainingDevices: () =>
    request<{ items: TrainingDevice[]; nodes: TrainingNodeStatus[] }>("/api/training/devices"),
  listTrainingNodes: () => request<TrainingNode[]>("/api/training/nodes"),
  createTrainingNode: (name: string, url: string, token: string, enabled = true) =>
    request<TrainingNode>("/api/training/nodes", json({ name, url, token, enabled })),
  deleteTrainingNode: (nodeId: string) => request<void>(`/api/training/nodes/${nodeId}`, { method: "DELETE" }),
  listOmNodes: () => request<TrainingNode[]>("/api/om-convert/nodes"),
  listOmNodeStatuses: () => request<TrainingNodeStatus[]>("/api/om-convert/nodes/status"),
  listPlugins: () => request<{ items: PluginMeta[]; dropins_dir: string }>("/api/plugins"),
  installPlugin: async (file: File, onProgress?: (progress: UploadProgress) => void) => {
    const form = new FormData();
    form.append("file", file);
    return uploadForm<PluginMeta>("/api/plugins/install", form, onProgress);
  },
  scanPluginDropins: () => request<PluginMeta[]>("/api/plugins/dropins/scan", json({})),
  deletePlugin: (pluginId: string) => request<void>(`/api/plugins/${pluginId}`, { method: "DELETE" }),
  pluginAssetUrl: (pluginId: string, path: string) => apiUrl(`/api/plugins/${pluginId}/asset/${path.replace(/^\/+/, "")}`),
  createOmNode: (name: string, url: string, token: string, enabled = true) =>
    request<TrainingNode>("/api/om-convert/nodes", json({ name, url, token, enabled })),
  deleteOmNode: (nodeId: string) => request<void>(`/api/om-convert/nodes/${nodeId}`, { method: "DELETE" }),
  testOmNode: (url: string, token: string) =>
    request<TrainingNodeTestResult>("/api/om-convert/nodes/test", json({ url, token })),
  testTrainingNode: (url: string, token: string) =>
    request<TrainingNodeTestResult>("/api/training/nodes/test", json({ url, token })),
  createTrainingTask: (payload: {
    dataset_id: string;
    dataset_version_number?: number | null;
    include_unannotated?: boolean;
    hsv_h?: number;
    degrees?: number;
    mixup?: number;
    fliplr?: number;
    name: string;
    model: string;
    task_type: TaskType;
    epochs?: number;
    img_size?: number;
    batch_size?: number;
    device: string;
    node_id?: string;
    workers?: number;
    seed?: number;
    optimizer?: string;
    lr0?: number;
    patience?: number;
  }) => request<TrainingTask>("/api/training/tasks", json(payload)),
  stopTrainingTask: (taskId: string) => request<TrainingTask>(`/api/training/tasks/${taskId}/stop`, { method: "POST" }),
  deleteTrainingTask: (taskId: string) => request<void>(`/api/training/tasks/${taskId}`, { method: "DELETE" }),
  resumeTrainingTask: (taskId: string, data: { name?: string; epochs?: number; resume_epoch?: boolean } = {}) => request<TrainingTask>(`/api/training/tasks/${taskId}/resume`, json(data)),
  getTrainingLogs: (taskId: string, tail = 200) => request<TrainingLog>(`/api/training/tasks/${taskId}/logs?tail=${tail}`),
  getTrainingSummary: (taskId: string) => request<import("../types").TrainingSummary>(`/api/training/tasks/${taskId}/summary`),
  downloadCheckpointUrl: (taskId: string, checkpoint: "best" | "last") => apiUrl(`/api/training/tasks/${taskId}/checkpoints/${checkpoint}`),
  downloadTrainingLogsUrl: (taskId: string) => apiUrl(`/api/training/tasks/${taskId}/logs/file`),
  listModels: (datasetId?: string, includeArchived = true, datasetVersion?: number) => {
    const params = new URLSearchParams();
    if (datasetId) params.set("dataset_id", datasetId);
    params.set("include_archived", String(includeArchived));
    if (datasetVersion) params.set("dataset_version", String(datasetVersion));
    return request<{ items: ModelVersion[]; total: number }>(`/api/models?${params.toString()}`);
  },
  getModel: (modelId: string) => request<ModelVersion>(`/api/models/${modelId}`),
  updateModel: (modelId: string, payload: { name?: string; version?: string; notes?: string }) => request<ModelVersion>(`/api/models/${modelId}`, json(payload, "PATCH")),
  archiveModel: (modelId: string) => request<ModelVersion>(`/api/models/${modelId}/archive`, { method: "POST" }),
  restoreModel: (modelId: string) => request<ModelVersion>(`/api/models/${modelId}/restore`, { method: "POST" }),
  deleteModel: (modelId: string) => request<void>(`/api/models/${modelId}`, { method: "DELETE" }),
  exportModelOnnx: (modelId: string, options?: { batch?: number; dynamic?: boolean; imgsz?: number; opset?: number }) => request<ModelVersion>(`/api/models/${modelId}/export-onnx`, json(options ?? { batch: 1, dynamic: false, imgsz: 640, opset: 11 })),
  convertModelToOm: (modelId: string, payload: { node_id: string; soc_version: string; input_shape: string }) =>
    request<OmConvertJob>(`/api/models/${modelId}/convert-om`, json(payload)),
  testModel: async (modelId: string, file: File, confidence: number, iou: number) => { const form = new FormData(); form.append("file", file); return request<InferenceResult>(`/api/models/${modelId}/test?confidence=${confidence}&iou=${iou}`, { method: "POST", body: form }); },
  createAutoAnnotation: (datasetId: string, payload: { model_id: string; confidence: number; iou: number; clean_old_annotations: boolean; skip_annotated_images: boolean; class_mapping?: Record<string, string> }) => request<AutoAnnotationTask>(`/api/datasets/${datasetId}/auto-annotation`, json(payload)),
  listAutoAnnotations: (datasetId: string) => request<AutoAnnotationTask[]>(`/api/datasets/${datasetId}/auto-annotation`),
  getAutoAnnotation: (taskId: string) => request<AutoAnnotationTask>(`/api/auto-annotation/${taskId}`),
  stopAutoAnnotation: (taskId: string) => request<AutoAnnotationTask>(`/api/auto-annotation/${taskId}/stop`, { method: "POST" }),
  autoAnnotationLogs: (taskId: string, tail = 120) => request<AutoAnnotationLog>(`/api/auto-annotation/${taskId}/logs?tail=${tail}`),
  listModelTests: (modelId: string) => request<ModelTestRecord[]>(`/api/models/${modelId}/tests`),
  evaluateModel: (modelId: string, split: SplitName = "val") => request<ModelEvaluationRecord>(`/api/models/${modelId}/evaluate`, json({ split })),
  listModelEvaluations: (modelId: string) => request<ModelEvaluationRecord[]>(`/api/models/${modelId}/evaluations`),
  modelEvaluationLogs: (modelId: string, evaluationId: string, tail = 500) => request<{ evaluation_id: string; logs: string; line_count: number }>(`/api/models/${modelId}/evaluations/${evaluationId}/logs?tail=${tail}`),
  modelEvaluationArtifactUrl: (modelId: string, evaluationId: string, artifact: "confusion_matrix" | "pr_curve" | "box_pr_curve" | "mask_pr_curve" | "predictions") => apiUrl(`/api/models/${modelId}/evaluations/${evaluationId}/artifacts/${artifact}`),
  compareModels: (baselineModelId: string, candidateModelId: string) => request<ModelComparison>("/api/models/compare", json({ baseline_model_id: baselineModelId, candidate_model_id: candidateModelId })),
  downloadModelUrl: (modelId: string) => apiUrl(`/api/models/${modelId}/download`),
  runtimeLogs: (options: { lines?: number; level?: string } = {}) => {
    const query = new URLSearchParams();
    if (options.lines) query.set("lines", String(options.lines));
    if (options.level) query.set("level", options.level);
    return request<RuntimeLogResponse>(`/api/logs/runtime${query.toString() ? `?${query.toString()}` : ""}`);
  },
  listPluginLogs: () => request<{ items: PluginLogEntry[] }>("/api/logs/plugins"),
  pluginLogTail: (pluginId: string, lines: number) =>
    request<RuntimeLogResponse>(`/api/logs/plugins/${encodeURIComponent(pluginId)}?lines=${lines}`),
  pluginLogDownloadUrl: (pluginId: string) => apiUrl(`/api/logs/plugins/${encodeURIComponent(pluginId)}/download`),
};
