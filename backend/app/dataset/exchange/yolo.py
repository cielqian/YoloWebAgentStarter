from __future__ import annotations

from collections.abc import Callable

import io
import math
import posixpath
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import ValidationError
from app.core.ids import new_id
from app.core.models import Annotation, ClassLabel, Dataset, ImageItem
from app.core.schemas import BBox, DatasetCreate, OBB, SplitName
from app.core.storage import SUPPORTED_IMAGE_SUFFIXES, Storage

# YOLO 目录导入需要同时收集的标签与配置后缀（供 FTP 目录采集复用）
SUPPORTED_LABEL_SUFFIXES = {".txt"}
from app.dataset.annotation.geometry import MIN_SHAPE_SIZE, obb_corners, validate_bbox, validate_obb, validate_polygon
from app.dataset.service import get_dataset, refresh_dataset_counts


_SAFE_MEMBER = re.compile(r"^[^/]+(?:/[^/]+)*$")
_MAX_DATA_YAML_BYTES = 1024 * 1024
_MAX_LABEL_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class YoloArchiveLimits:
    """Defence-in-depth limits for untrusted YOLO ZIP uploads."""

    max_members: int = 1_000_000
    max_member_bytes: int = 100 * 1024 * 1024
    max_total_uncompressed_bytes: int = 5 * 1024 * 1024 * 1024
    max_compression_ratio: float = 100.0


def _safe_member_name(name: str) -> str:
    normalized = posixpath.normpath(name.replace("\\", "/"))
    if normalized in {"", "."} or normalized.startswith("../") or normalized == ".." or normalized.startswith("/"):
        raise ValidationError("unsafe_archive_path", "YOLO archive contains an unsafe path.")
    if not _SAFE_MEMBER.fullmatch(normalized):
        raise ValidationError("unsafe_archive_path", "YOLO archive contains an unsafe path.")
    return normalized


def _normalize_tree_root(names: list[str]) -> dict[str, str]:
    """目录树导入：去掉所有文件共享的最外层目录前缀（如整个 v3/ 包一层）。"""
    split = [[part for part in name.split("/") if part] for name in names]
    prefixes = [parts[:-1] for parts in split if len(parts) > 1]
    if not prefixes:
        return {name: None for name in names}
    common = []
    for index in range(min(len(parts) for parts in prefixes)):
        candidate = prefixes[0][index]
        if all(parts[index] == candidate for parts in prefixes):
            common.append(candidate)
        else:
            break
    keep = len(common)
    return {name: "/".join(parts[keep:]) for parts, name in zip(split, names)}


def _tree_zip_bytes(tree: dict[str, bytes], limits: YoloArchiveLimits) -> bytes:
    """把 {相对路径: 内容} 的 YOLO 目录树打包为 zip 字节流，走既有导入管线。"""
    if len(tree) > limits.max_members:
        raise ValidationError("archive_too_many_members", f"目录包含超过 {limits.max_members} 个文件。")
    total = sum(len(data) for data in tree.values())
    if total > limits.max_total_uncompressed_bytes:
        raise ValidationError("archive_too_large", f"目录总大小超过 {limits.max_total_uncompressed_bytes // (1024 * 1024)} MB 上限。")
    normalized = _normalize_tree_root(list(tree.keys()))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for original, data in tree.items():
            zf.writestr(normalized[original], data)
    return buffer.getvalue()


def _archive_entries(payload: bytes, limits: YoloArchiveLimits) -> tuple[zipfile.ZipFile, dict[str, zipfile.ZipInfo]]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise ValidationError("invalid_yolo_archive", "The uploaded file is not a valid ZIP archive.") from exc
    entries: dict[str, zipfile.ZipInfo] = {}
    total_uncompressed_bytes = 0
    try:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = _safe_member_name(info.filename)
            if name in entries:
                raise ValidationError("duplicate_archive_path", "The YOLO archive contains duplicate file paths.")
            if len(entries) >= limits.max_members:
                raise ValidationError("archive_too_many_members", "The YOLO archive contains too many files.")
            if info.file_size > limits.max_member_bytes:
                raise ValidationError("archive_member_too_large", "A YOLO archive member is too large.")
            total_uncompressed_bytes += info.file_size
            if total_uncompressed_bytes > limits.max_total_uncompressed_bytes:
                raise ValidationError("archive_total_too_large", "The YOLO archive expands beyond the configured total size limit.")
            if info.file_size and (not info.compress_size or info.file_size / info.compress_size > limits.max_compression_ratio):
                raise ValidationError("archive_compression_ratio_exceeded", "A YOLO archive member exceeds the configured compression ratio limit.")
            entries[name] = info
    except Exception:
        archive.close()
        raise
    if not entries:
        archive.close()
        raise ValidationError("empty_yolo_archive", "The YOLO archive is empty.")
    return archive, entries


def _read_archive_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> bytes:
    if info.file_size > max_bytes:
        raise ValidationError("archive_member_too_large", "A YOLO archive text member is too large.")
    chunks: list[bytes] = []
    total = 0
    try:
        with archive.open(info) as source:
            while chunk := source.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise ValidationError("archive_member_too_large", "A YOLO archive text member is too large.")
                chunks.append(chunk)
    except zipfile.BadZipFile as exc:
        raise ValidationError("invalid_yolo_archive", "The YOLO archive contains a corrupt member.") from exc
    return b"".join(chunks)


def _names_from_yaml(archive: zipfile.ZipFile, entries: dict[str, zipfile.ZipInfo]) -> list[str]:
    return _names_from_document(_dataset_yaml_document(archive, entries))


def _dataset_yaml_document(archive: zipfile.ZipFile, entries: dict[str, zipfile.ZipInfo]) -> dict:
    yaml_name = next((name for name in entries if PurePosixPath(name).name.lower() in {"data.yaml", "dataset.yaml"}), None)
    if yaml_name is None:
        return {}
    try:
        document = yaml.safe_load(_read_archive_member(archive, entries[yaml_name], _MAX_DATA_YAML_BYTES)) or {}
    except yaml.YAMLError as exc:
        raise ValidationError("invalid_dataset_yaml", "The YOLO data.yaml file is invalid.") from exc
    return document if isinstance(document, dict) else {}


def _names_from_document(document: dict) -> list[str]:
    names = document.get("names", [])
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    if isinstance(names, list):
        return [str(item) for item in names]
    return []


def _pose_shape_from_yaml(archive: zipfile.ZipFile, entries: dict[str, zipfile.ZipInfo]) -> tuple[int, int] | None:
    """Read Ultralytics `kpt_shape: [num_keypoints, dim]` from a managed data.yaml."""

    shape = _dataset_yaml_document(archive, entries).get("kpt_shape")
    if isinstance(shape, (list, tuple)) and len(shape) == 2:
        try:
            kpt_count, kpt_dim = int(shape[0]), int(shape[1])
        except (TypeError, ValueError):
            return None
        if 1 <= kpt_count <= 133 and kpt_dim in (2, 3):
            return kpt_count, kpt_dim
    return None


def _infer_pose_shape(archive: zipfile.ZipFile, labels: dict[str, zipfile.ZipInfo]) -> tuple[int, int] | None:
    """Fall back to inferring kpt_shape from the first parseable label line.

    A pose line is class + 4 box values + kpt_count * kpt_dim keypoint values,
    so the remainder after the box decides both the dimension and the count.
    """

    for info in labels.values():
        try:
            text = _read_archive_member(archive, info, _MAX_LABEL_BYTES).decode("utf-8", errors="ignore")
        except ValidationError:
            continue
        for line in text.splitlines():
            values = line.split()
            if len(values) < 2:
                continue
            try:
                remainder = len(values) - 1 - 4
                if remainder <= 0 or int(values[0]) < 0:
                    continue
            except ValueError:
                continue
            for kpt_dim in (3, 2):
                if remainder % kpt_dim == 0:
                    return remainder // kpt_dim, kpt_dim
    return None


def _relative_key(name: str, kind: str) -> str:
    path = PurePosixPath(name)
    parts = list(path.parts)
    if kind in parts:
        parts = parts[parts.index(kind) + 1 :]
    if parts and parts[0] in {"train", "val", "test"}:
        return "/".join(parts)
    return "/".join(parts)


def _split_for_image(name: str, default: SplitName) -> SplitName:
    parts = PurePosixPath(name).parts
    for split in ("train", "val", "test"):
        if split in parts:
            return split  # type: ignore[return-value]
    return default


def _label_for_image(image_name: str, labels: dict[str, zipfile.ZipInfo]) -> zipfile.ZipInfo | None:
    key = _relative_key(image_name, "images")
    candidate = str(PurePosixPath(key).with_suffix(".txt"))
    return labels.get(candidate)


def _class_for_image(image_name: str) -> str | None:
    """Read a YOLO classification class folder from a managed archive member."""

    parts = PurePosixPath(image_name).parts
    for index, split in enumerate(parts):
        if split in {"train", "val", "test"}:
            if index + 2 != len(parts) - 1:
                return None
            return parts[index + 1]
    return None


def _obb_from_yolo(numbers: list[float], image_width: int, image_height: int, source_name: str = "label file") -> OBB:
    if len(numbers) != 8:
        raise ValidationError("invalid_obb_label", f"OBB labels require four point pairs (in {source_name}).")
    if any(coordinate < 0 or coordinate > 1 for coordinate in numbers):
        raise ValidationError("invalid_obb_label", "OBB point coordinates must be normalized to the [0, 1] range.")
    points = [(numbers[index] * image_width, numbers[index + 1] * image_height) for index in range(0, 8, 2)]
    center_x = sum(point[0] for point in points) / 4
    center_y = sum(point[1] for point in points) / 4
    width = math.dist(points[0], points[1])
    height = math.dist(points[1], points[2])
    angle = math.degrees(math.atan2(points[1][1] - points[0][1], points[1][0] - points[0][0]))
    obb = OBB(cx=center_x, cy=center_y, width=width, height=height, angle=angle)
    validate_obb(obb, image_width, image_height)
    # Ultralytics OBB labels contain four adjacent rectangle corners.  The
    # persisted Starter contract is centre/width/height/angle, so accepting a
    # general quadrilateral would silently change its geometry on export.
    expected = obb_corners(obb)
    tolerance = max(0.01, max(image_width, image_height) * 1e-7)
    if any(math.dist(actual, rebuilt) > tolerance for actual, rebuilt in zip(points, expected, strict=True)):
        raise ValidationError("invalid_obb_label", "OBB points must describe an ordered rectangle.")
    return obb


def _obb_to_yolo(obb: dict | None, image_width: int, image_height: int) -> str:
    try:
        resolved = OBB(**(obb or {}))
    except Exception as exc:
        raise ValidationError("invalid_obb_annotation", "Oriented bounding-box annotation is invalid.") from exc
    validate_obb(resolved, image_width, image_height)
    return " ".join(
        f"{coordinate:.8f}"
        for point in obb_corners(resolved)
        for coordinate in (point[0] / image_width, point[1] / image_height)
    )


def _classification_for_image(annotations: list[Annotation]) -> Annotation | None:
    classified = [annotation for annotation in annotations if annotation.type == "classify"]
    if len(classified) > 1:
        raise ValidationError("classify_multiple", "Classification datasets allow exactly one class per image.")
    return classified[0] if classified else None


def _pose_label_values(
    annotation: Annotation,
    image_width: int,
    image_height: int,
    kpt_dim: int,
) -> str:
    """Serialize one pose annotation: normalized bbox plus [x, y, (v)] keypoints.

    Unlabeled keypoints (visibility 0) are written as zeros, matching the
    Ultralytics pose label contract where their coordinates carry no meaning.
    """

    center_x = ((annotation.x or 0) + (annotation.width or 0) / 2) / image_width
    center_y = ((annotation.y or 0) + (annotation.height or 0) / 2) / image_height
    box = f"{center_x:.8f} {center_y:.8f} {(annotation.width or 0) / image_width:.8f} {(annotation.height or 0) / image_height:.8f}"
    parts: list[str] = []
    for keypoint in annotation.keypoints or []:
        if len(keypoint) != 3 or int(keypoint[2]) == 0:
            parts.append("0.00000000 0.00000000" + (" 0" if kpt_dim == 3 else ""))
            continue
        parts.append(
            f"{float(keypoint[0]) / image_width:.8f} {float(keypoint[1]) / image_height:.8f}"
            + (f" {int(keypoint[2])}" if kpt_dim == 3 else "")
        )
    return f"{box} {' '.join(parts)}".strip()


def _parse_yolo_labels(
    content: bytes | None,
    task_type: str,
    image_width: int,
    image_height: int,
    class_ids: dict[int, str],
    source_name: str = "label file",
    pose_kpt_shape: tuple[int, int] | None = None,
) -> list[Annotation]:
    if content is None:
        return []
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError("invalid_label_file", "A YOLO label file is not UTF-8 text.") from exc
    annotations: list[Annotation] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        values = line.split()
        try:
            class_index = int(values[0])
            numbers = [float(value) for value in values[1:]]
        except (ValueError, IndexError) as exc:
            raise ValidationError("invalid_label_line", f"Invalid YOLO label at line {line_number} of {source_name}.") from exc
        if class_index not in class_ids or not all(math.isfinite(value) for value in numbers):
            raise ValidationError("invalid_label_line", f"Invalid class or coordinate at line {line_number} of {source_name}.")
        if task_type == "detect":
            if len(numbers) != 4:
                raise ValidationError("invalid_bbox_label", f"Detect labels require four values at line {line_number} of {source_name}.")
            center_x, center_y, width, height = numbers
            x = (center_x - width / 2) * image_width
            y = (center_y - height / 2) * image_height
            box_width = width * image_width
            box_height = height * image_height
            # YOLO 训练容忍标注越界：导入时统一夹回图片边界，夹回后退化(<3px)的行跳过。
            x = min(max(x, 0.0), image_width)
            y = min(max(y, 0.0), image_height)
            box_width = min(box_width, image_width - x)
            box_height = min(box_height, image_height - y)
            if box_width < MIN_SHAPE_SIZE or box_height < MIN_SHAPE_SIZE:
                continue
            bbox = BBox(x=x, y=y, width=box_width, height=box_height)
            validate_bbox(bbox, image_width, image_height)
            annotations.append(
                Annotation(
                    id=new_id("ann"),
                    class_id=class_ids[class_index],
                    type="bbox",
                    x=bbox.x,
                    y=bbox.y,
                    width=bbox.width,
                    height=bbox.height,
                    source="imported",
                )
            )
        elif task_type == "segment":
            if len(numbers) < 6 or len(numbers) % 2:
                raise ValidationError("invalid_polygon_label", f"Segment labels require point pairs at line {line_number} of {source_name}.")
            polygon = [
                (
                    min(max(numbers[index] * image_width, 0.0), image_width),
                    min(max(numbers[index + 1] * image_height, 0.0), image_height),
                )
                for index in range(0, len(numbers), 2)
            ]
            try:
                validate_polygon(polygon, image_width, image_height)
            except ValidationError as exc:
                if exc.error_code != "polygon_too_small":
                    raise
                continue
            annotations.append(
                Annotation(
                    id=new_id("ann"),
                    class_id=class_ids[class_index],
                    type="polygon",
                    polygon=[list(point) for point in polygon],
                    source="imported",
                )
            )
        elif task_type == "obb":
            obb = _obb_from_yolo(numbers, image_width, image_height)
            try:
                validate_obb(obb, image_width, image_height)
            except ValidationError as exc:
                if exc.error_code != "obb_out_of_bounds":
                    raise
            annotations.append(
                Annotation(
                    id=new_id("ann"),
                    class_id=class_ids[class_index],
                    type="obb",
                    obb=obb.model_dump(),
                    source="imported",
                )
            )
        elif task_type == "pose":
            if pose_kpt_shape is None:
                raise ValidationError("pose_shape_missing", f"Pose dataset has no kpt_shape configuration (in {source_name}).")
            kpt_count, kpt_dim = pose_kpt_shape
            if len(numbers) != 4 + kpt_count * kpt_dim:
                raise ValidationError(
                    "invalid_pose_label",
                    f"Pose labels require 4 box values plus {kpt_count} × {kpt_dim} keypoint values at line {line_number} of {source_name}.",
                )
            center_x, center_y, box_width, box_height = numbers[:4]
            x = (center_x - box_width / 2) * image_width
            y = (center_y - box_height / 2) * image_height
            width = box_width * image_width
            height = box_height * image_height
            x = min(max(x, 0.0), image_width)
            y = min(max(y, 0.0), image_height)
            width = min(width, image_width - x)
            height = min(height, image_height - y)
            if width < MIN_SHAPE_SIZE or height < MIN_SHAPE_SIZE:
                continue
            keypoints: list[list[float]] = []
            for index in range(kpt_count):
                offset = 4 + index * kpt_dim
                keypoint_x = numbers[offset] * image_width
                keypoint_y = numbers[offset + 1] * image_height
                visibility = numbers[offset + 2] if kpt_dim == 3 else 2
                if visibility in (0, 1, 2):
                    visibility = int(visibility)
                else:
                    raise ValidationError(
                        "invalid_pose_label",
                        f"Keypoint visibility must be 0, 1, or 2 at line {line_number} of {source_name}.",
                    )
                if visibility != 0:
                    keypoint_x = min(max(keypoint_x, 0.0), image_width)
                    keypoint_y = min(max(keypoint_y, 0.0), image_height)
                else:
                    keypoint_x, keypoint_y = 0.0, 0.0
                keypoints.append([keypoint_x, keypoint_y, visibility])
            annotations.append(
                Annotation(
                    id=new_id("ann"),
                    class_id=class_ids[class_index],
                    type="pose",
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    keypoints=keypoints,
                    source="imported",
                )
            )
        else:
            raise ValidationError("unsupported_yolo_task", f"YOLO label files are not supported for {task_type} datasets.")
    return annotations


def _pose_shape_for(dataset: Dataset) -> tuple[int, int]:
    config = dataset.pose_config_json or {}
    kpt_count = int(config.get("kpt_count", 0))
    kpt_dim = int(config.get("kpt_dim", 3))
    if kpt_count < 1 or kpt_dim not in (2, 3):
        raise ValidationError("pose_config_missing", "Pose dataset is missing a valid kpt_shape configuration.")
    return kpt_count, kpt_dim


def _data_yaml_payload(dataset: Dataset, classes: list[ClassLabel], *, path: str) -> dict:
    payload = {"path": path, "train": "images/train", "val": "images/val", "test": "images/test", "names": [item.name for item in classes]}
    if dataset.task_type == "pose":
        kpt_count, kpt_dim = _pose_shape_for(dataset)
        payload["kpt_shape"] = [kpt_count, kpt_dim]
    return payload


def _label_lines(
    dataset: Dataset,
    image: ImageItem,
    annotations: list[Annotation],
    class_indexes: dict[str, int],
) -> list[str]:
    """Serialize one image's annotations into YOLO label lines."""

    lines: list[str] = []
    kpt_dim = _pose_shape_for(dataset)[1] if dataset.task_type == "pose" else None
    for annotation in annotations:
        class_index = class_indexes.get(annotation.class_id)
        if class_index is None:
            raise ValidationError("annotation_class_mismatch", "Annotation class does not belong to this dataset.")
        if annotation.type == "bbox":
            center_x = ((annotation.x or 0) + (annotation.width or 0) / 2) / image.width
            center_y = ((annotation.y or 0) + (annotation.height or 0) / 2) / image.height
            lines.append(
                f"{class_index} {center_x:.8f} {center_y:.8f} {(annotation.width or 0) / image.width:.8f} {(annotation.height or 0) / image.height:.8f}"
            )
        elif annotation.type == "polygon":
            normalized = " ".join(
                f"{point[0] / image.width:.8f} {point[1] / image.height:.8f}"
                for point in (annotation.polygon or [])
            )
            lines.append(f"{class_index} {normalized}")
        elif annotation.type == "obb":
            lines.append(f"{class_index} {_obb_to_yolo(annotation.obb, image.width, image.height)}")
        elif annotation.type == "pose":
            assert kpt_dim is not None
            lines.append(f"{class_index} {_pose_label_values(annotation, image.width, image.height, kpt_dim)}")
        else:
            raise ValidationError("unsupported_annotation_type", "Annotation type cannot be exported to YOLO labels.")
    return lines


def export_dataset(session: Session, storage: Storage, dataset_id: str) -> tuple[bytes, str]:
    dataset = get_dataset(session, dataset_id)
    classes = list(session.scalars(select(ClassLabel).where(ClassLabel.dataset_id == dataset_id).order_by(ClassLabel.class_index)))
    images = list(session.scalars(select(ImageItem).where(ImageItem.dataset_id == dataset_id).order_by(ImageItem.split, ImageItem.id)))
    annotations = list(session.scalars(select(Annotation).where(Annotation.dataset_id == dataset_id).order_by(Annotation.image_id, Annotation.id)))
    annotations_by_image: dict[str, list[Annotation]] = {}
    for annotation in annotations:
        annotations_by_image.setdefault(annotation.image_id, []).append(annotation)
    class_indexes = {item.id: item.class_index for item in classes}
    class_names = {item.id: item.name for item in classes}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        if dataset.task_type != "classify":
            archive.writestr("data.yaml", yaml.safe_dump(_data_yaml_payload(dataset, classes, path="."), sort_keys=False))
        for image in images:
            path = storage.image_path(dataset_id, image.storage_name)
            if not path.is_file():
                raise ValidationError("image_file_missing", f"Managed image file is missing: {image.file_name}.")
            suffix = path.suffix.lower()
            export_stem = f"{image.id}_{PurePosixPath(image.file_name).stem}"
            if dataset.task_type == "classify":
                annotation = _classification_for_image(annotations_by_image.get(image.id, []))
                if annotation is None:
                    continue
                class_name = class_names.get(annotation.class_id)
                if class_name is None:
                    raise ValidationError("annotation_class_mismatch", "Annotation class does not belong to this dataset.")
                archive.writestr(f"{image.split}/{class_name}/{export_stem}{suffix}", path.read_bytes())
                continue
            archive.writestr(f"images/{image.split}/{export_stem}{suffix}", path.read_bytes())
            label_lines = _label_lines(dataset, image, annotations_by_image.get(image.id, []), class_indexes)
            archive.writestr(f"labels/{image.split}/{export_stem}.txt", "\n".join(label_lines) + ("\n" if label_lines else ""))
    return output.getvalue(), f"{dataset.name.replace(' ', '_') or 'dataset'}.zip"


_CLASS_COLORS = ("#22c55e", "#3157d5", "#f97316", "#9b5de5", "#0ea5e9", "#ef4444", "#14b8a6", "#eab308")


def merge_yolo_into_dataset(
    session: Session,
    storage: Storage,
    dataset: Dataset,
    payload: bytes,
    default_split: SplitName = "train",
    limits: YoloArchiveLimits = YoloArchiveLimits(),
    should_cancel: Callable[[], bool] | None = None,
) -> dict:
    """把标准 YOLO 数据集压缩包合并进已有数据集：图片追加、类别按名称映射（缺则创建）、标签解析为标注。

    同名图片跳过。进度写在 dataset.import_progress 并分段提交（每 25 张），
    失败/停止只回滚未提交的分段，已提交部分保留——重试时同名图片自动跳过。
    """
    archive, entries = _archive_entries(payload, limits)
    try:
        image_entries = {name: info for name, info in entries.items() if PurePosixPath(name).suffix.lower() in SUPPORTED_IMAGE_SUFFIXES}
        if not image_entries:
            raise ValidationError("no_images_in_archive", "The YOLO archive does not contain supported images.")
        labels = {
            _relative_key(name, "labels"): info
            for name, info in entries.items()
            if PurePosixPath(name).suffix.lower() == ".txt" and ("labels" in PurePosixPath(name).parts or PurePosixPath(name).name != "classes.txt")
        }
        task_type = dataset.task_type
        if task_type == "classify":
            folder_classes = {_class_for_image(member_name) for member_name in image_entries}
            if None in folder_classes:
                raise ValidationError("invalid_classification_layout", "Classification archives must use train|val|test/<class-name>/<image> paths.")
            names = sorted(str(name) for name in folder_classes)
        else:
            names = _names_from_yaml(archive, entries)
            max_class_index = -1
            if not names:
                for info in labels.values():
                    for line in _read_archive_member(archive, info, _MAX_LABEL_BYTES).decode("utf-8", errors="ignore").splitlines():
                        if line.strip():
                            try:
                                max_class_index = max(max_class_index, int(line.split()[0]))
                            except (ValueError, IndexError):
                                pass
                names = [f"class_{index}" for index in range(max_class_index + 1)]
        # 空类别压缩包(纯背景图)允许合并:图片按未标注导入,不创建新类别
        # (仅当压缩包也没有 data.yaml names 和非空标签行时 names 为空)

        pose_kpt_shape: tuple[int, int] | None = None
        if task_type == "pose":
            config = dataset.pose_config_json or {}
            if config.get("kpt_count") and config.get("kpt_dim"):
                pose_kpt_shape = (int(config["kpt_count"]), int(config["kpt_dim"]))
            else:
                pose_kpt_shape = _pose_shape_from_yaml(archive, entries) or _infer_pose_shape(archive, labels)
            if pose_kpt_shape is None:
                raise ValidationError("pose_shape_missing", "数据集未配置关键点骨架，且压缩包无法推断 kpt_shape。")

        existing_classes = {item.name: item for item in session.scalars(select(ClassLabel).where(ClassLabel.dataset_id == dataset.id))}
        # 类别翻译(数据集按 names 序号重命名类名)后,再合并的压缩包里还是原名:
        # 名称匹配不到时按序号回退——序号是类别翻译的映射键,也是数据集类别的稳定身份,
        # 复用已有类别而不是再建一套,否则同一类别会出现「翻译名 + 原名」两套
        existing_by_index = {item.class_index: item for item in existing_classes.values()}
        mapped_by_index: dict[int, str] = {}
        next_index = session.scalar(select(func.max(ClassLabel.class_index)).where(ClassLabel.dataset_id == dataset.id))
        next_index = (next_index if next_index is not None else -1) + 1
        class_ids: dict[int, str] = {}
        created_classes = 0
        for index, name in enumerate(names):
            existing = existing_classes.get(name)
            if existing is None:
                existing = existing_by_index.get(index)
                if existing is not None:
                    mapped_by_index[index] = name
            if existing is not None:
                class_ids[index] = existing.id
                continue
            created = ClassLabel(
                id=new_id("cls"),
                dataset_id=dataset.id,
                class_index=next_index,
                name=name,
                color=_CLASS_COLORS[next_index % len(_CLASS_COLORS)],
            )
            session.add(created)
            existing_classes[name] = created
            class_ids[index] = created.id
            next_index += 1
            created_classes += 1
        class_ids_by_name = {name: item.id for name, item in existing_classes.items()}
        session.flush()

        existing_filenames = {
            row[0]
            for row in session.execute(select(ImageItem.file_name).where(ImageItem.dataset_id == dataset.id))
        }
        staged_paths: list[tuple[str, str]] = []
        imported_images = 0
        imported_annotations = 0
        skipped_images = 0
        split_counts: dict[str, int] = {}
        try:
            total_members = len(image_entries)
            processed = 0
            for member_name, info in sorted(image_entries.items()):
                if should_cancel is not None and should_cancel():
                    raise ValidationError("import_cancelled", "合并已停止。")
                file_name = PurePosixPath(member_name).name
                processed += 1
                if file_name in existing_filenames:
                    skipped_images += 1
                    continue
                image_id = new_id("img")
                storage_name = storage.safe_storage_name(file_name, image_id)
                try:
                    with archive.open(info) as source:
                        width, height = storage.write_image_stream(dataset.id, storage_name, source, max_bytes=limits.max_member_bytes)
                except zipfile.BadZipFile as exc:
                    raise ValidationError("invalid_yolo_archive", "The YOLO archive contains a corrupt image member.") from exc
                staged_paths.append((dataset.id, storage_name))
                split = _split_for_image(member_name, default_split)
                image = ImageItem(
                    id=image_id,
                    dataset_id=dataset.id,
                    file_name=file_name,
                    storage_name=storage_name,
                    width=width,
                    height=height,
                    split=split,
                    status="unannotated",
                )
                session.add(image)
                session.flush()
                if task_type == "classify":
                    class_name = _class_for_image(member_name)
                    class_id = class_ids_by_name.get(class_name or "")
                    if class_id is None:
                        raise ValidationError("invalid_classification_layout", "Image class folder is not defined by the archive.")
                    parsed = [Annotation(id=new_id("ann"), class_id=class_id, type="classify", source="imported")]
                else:
                    label_info = _label_for_image(member_name, labels)
                    label = _read_archive_member(archive, label_info, _MAX_LABEL_BYTES) if label_info else None
                    parsed = _parse_yolo_labels(
                        label,
                        task_type,
                        width,
                        height,
                        class_ids,
                        source_name=getattr(label_info, "filename", None) or member_name,
                        pose_kpt_shape=pose_kpt_shape,
                    )
                for annotation in parsed:
                    annotation.image_id = image.id
                    annotation.dataset_id = dataset.id
                session.add_all(parsed)
                image.status = "annotated" if parsed else "unannotated"
                imported_annotations += len(parsed)
                imported_images += 1
                existing_filenames.add(file_name)
                split_counts[split] = split_counts.get(split, 0) + 1
                dataset.import_progress = round(min(10.0 + 80.0 * processed / max(total_members, 1), 90.0), 1)
                dataset.import_message = f"正在合并 YOLO 压缩包… {processed}/{total_members}"
                if processed % 25 == 0:
                    session.commit()
                    staged_paths.clear()
            refresh_dataset_counts(session, dataset.id)
            session.commit()
        except Exception:
            session.rollback()
            for stored_dataset_id, storage_name in staged_paths:
                storage.image_path(stored_dataset_id, storage_name).unlink(missing_ok=True)
            raise
        return {
            "imported_images": imported_images,
            "imported_annotations": imported_annotations,
            "created_classes": created_classes,
            "mapped_by_index_classes": len(mapped_by_index),
            "skipped_images": skipped_images,
            "split_counts": split_counts,
        }
    finally:
        archive.close()

def export_dataset_directory(
    session: Session,
    storage: Storage,
    dataset_id: str,
    target_dir: Path,
    *,
    include_unannotated: bool = False,
) -> dict[str, object]:
    """Materialize a training-ready YOLO directory using persisted image splits.

    Unannotated images are skipped by default.  Including them would write empty
    label files that Ultralytics treats as background; on partially annotated
    datasets this floods the val split with unlabelled objects and collapses
    precision/mAP.  Upstream only keeps unannotated images for finalized
    auto-annotation versions, so training and evaluation stay conservative.
    """

    dataset = get_dataset(session, dataset_id)
    classes = list(
        session.scalars(
            select(ClassLabel).where(ClassLabel.dataset_id == dataset_id).order_by(ClassLabel.class_index)
        )
    )
    images = list(
        session.scalars(
            select(ImageItem).where(ImageItem.dataset_id == dataset_id).order_by(ImageItem.split, ImageItem.id)
        )
    )
    annotations = list(
        session.scalars(
            select(Annotation).where(Annotation.dataset_id == dataset_id).order_by(Annotation.image_id, Annotation.id)
        )
    )
    return _write_yolo_export(storage, dataset, classes, images, annotations, target_dir, include_unannotated=include_unannotated)


def export_dataset_version_directory(
    session: Session,
    storage: Storage,
    dataset_id: str,
    version_number: int,
    target_dir: Path,
    *,
    include_unannotated: bool = False,
) -> dict[str, object]:
    """按版本快照导出训练目录：不依赖当前工作区状态，训练历史版本数据时使用。"""
    from app.dataset.versions import get_version_by_number, load_version_payload

    dataset = get_dataset(session, dataset_id)
    version = get_version_by_number(session, dataset_id, version_number)
    payload = load_version_payload(storage, dataset_id, version)
    classes = [ClassLabel(**item) for item in payload["classes"]]
    images: list[ImageItem] = []
    annotations: list[Annotation] = []
    for item in payload["images"]:
        image_fields = {key: item[key] for key in (
            "id", "file_name", "storage_name", "width", "height", "split", "status",
            "source_type", "source_file", "source_group_id", "source_video_task_id",
            "source_checksum", "frame_index", "timestamp",
        ) if key in item}
        images.append(ImageItem(**image_fields))
        for raw in item.get("annotations", []):
            annotations.append(Annotation(**{key: raw[key] for key in (
                "id", "class_id", "type", "x", "y", "width", "height",
                "polygon", "obb", "keypoints", "source",
            ) if key in raw}))
    annotations.sort(key=lambda item: (item.image_id, item.id))
    images.sort(key=lambda item: (item.split or "", item.id))
    return _write_yolo_export(storage, dataset, classes, images, annotations, target_dir, include_unannotated=include_unannotated)


def _write_yolo_export(
    storage: Storage,
    dataset: Dataset,
    classes: list[ClassLabel],
    images: list[ImageItem],
    annotations: list[Annotation],
    target_dir: Path,
    *,
    include_unannotated: bool = False,
) -> dict[str, object]:
    target = Path(target_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    class_indexes = {item.id: item.class_index for item in classes}
    class_names = {item.id: item.name for item in classes}
    annotations_by_image: dict[str, list[Annotation]] = {}
    for annotation in annotations:
        annotations_by_image.setdefault(annotation.image_id, []).append(annotation)
    counts = {"train": 0, "val": 0, "test": 0}
    annotated_image_counts = {"train": 0, "val": 0, "test": 0}
    total_image_counts = {"train": 0, "val": 0, "test": 0}
    skipped_image_counts = {"train": 0, "val": 0, "test": 0}
    label_count = 0

    for image in images:
        if image.split not in counts:
            raise ValidationError("invalid_image_split", f"Unsupported image split: {image.split}.")
        total_image_counts[image.split] += 1
        source = storage.image_path(dataset.id, image.storage_name)
        if not source.is_file():
            raise ValidationError("image_file_missing", f"Managed image file is missing: {image.file_name}.")
        stem = f"{image.id}_{PurePosixPath(image.file_name).stem}"
        image_annotations = annotations_by_image.get(image.id, [])
        if not include_unannotated and not image_annotations:
            skipped_image_counts[image.split] += 1
            continue
        if dataset.task_type == "classify":
            annotation = _classification_for_image(image_annotations)
            if annotation is None:
                skipped_image_counts[image.split] += 1
                continue
            class_name = class_names.get(annotation.class_id)
            if class_name is None:
                raise ValidationError("annotation_class_mismatch", "Annotation class does not belong to this dataset.")
            image_destination = target / image.split / class_name / f"{stem}{source.suffix.lower()}"
            image_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, image_destination)
            counts[image.split] += 1
            annotated_image_counts[image.split] += 1
            label_count += 1
            continue
        image_destination = target / "images" / image.split / f"{stem}{source.suffix.lower()}"
        label_destination = target / "labels" / image.split / f"{stem}.txt"
        image_destination.parent.mkdir(parents=True, exist_ok=True)
        label_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, image_destination)
        lines = _label_lines(dataset, image, image_annotations, class_indexes)
        if lines:
            annotated_image_counts[image.split] += 1
            label_count += len(lines)
        label_destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[image.split] += 1

    if dataset.task_type == "classify":
        return {
            "root": str(target),
            "data_yaml": str(target),
            "counts": counts,
            "annotated_image_counts": annotated_image_counts,
            "total_image_counts": total_image_counts,
            "skipped_image_counts": skipped_image_counts,
            "label_count": label_count,
        }

    data_yaml = target / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(_data_yaml_payload(dataset, classes, path=str(target)), sort_keys=False),
        encoding="utf-8",
    )
    return {
        "root": str(target),
        "data_yaml": str(data_yaml),
        "counts": counts,
        "annotated_image_counts": annotated_image_counts,
        "total_image_counts": total_image_counts,
        "skipped_image_counts": skipped_image_counts,
        "label_count": label_count,
    }


def import_dataset(
    session: Session,
    storage: Storage,
    payload: bytes,
    dataset_payload: DatasetCreate,
    default_split: SplitName = "train",
    limits: YoloArchiveLimits = YoloArchiveLimits(),
    dataset_id: str | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[Dataset, int, int]:
    archive, entries = _archive_entries(payload, limits)
    try:
        image_entries = {name: info for name, info in entries.items() if PurePosixPath(name).suffix.lower() in SUPPORTED_IMAGE_SUFFIXES}
        if not image_entries:
            raise ValidationError("no_images_in_archive", "The YOLO archive does not contain supported images.")
        labels = {
            _relative_key(name, "labels"): info
            for name, info in entries.items()
            if PurePosixPath(name).suffix.lower() == ".txt" and ("labels" in PurePosixPath(name).parts or PurePosixPath(name).name != "classes.txt")
        }
        if dataset_payload.task_type.value == "classify":
            classification_classes = {_class_for_image(member_name) for member_name in image_entries}
            if None in classification_classes:
                raise ValidationError(
                    "invalid_classification_layout",
                    "Classification archives must use train|val|test/<class-name>/<image> paths.",
                )
            names = sorted(str(name) for name in classification_classes)
        else:
            names = _names_from_yaml(archive, entries)
            max_class_index = -1
            if not names:
                for info in labels.values():
                    for line in _read_archive_member(archive, info, _MAX_LABEL_BYTES).decode("utf-8", errors="ignore").splitlines():
                        if line.strip():
                            try:
                                max_class_index = max(max_class_index, int(line.split()[0]))
                            except (ValueError, IndexError):
                                pass
                names = [f"class_{index}" for index in range(max_class_index + 1)]
        if not names:
            raise ValidationError("no_classes_in_archive", "The YOLO archive does not define any classes.")

        pose_kpt_shape: tuple[int, int] | None = None
        pose_config_payload: dict | None = None
        if dataset_payload.task_type.value == "pose":
            pose_kpt_shape = _pose_shape_from_yaml(archive, entries) or _infer_pose_shape(archive, labels)
            if pose_kpt_shape is None:
                raise ValidationError(
                    "pose_shape_missing",
                    "Pose archives must define kpt_shape in data.yaml or carry pose label lines to infer it from.",
                )
            if dataset_payload.pose_config is not None:
                provided = dataset_payload.pose_config
                if (provided.kpt_count, provided.kpt_dim) != pose_kpt_shape:
                    raise ValidationError(
                        "pose_shape_mismatch",
                        f"The requested pose config ({provided.kpt_count}×{provided.kpt_dim}) does not match the archive ({pose_kpt_shape[0]}×{pose_kpt_shape[1]}).",
                    )
                pose_config_payload = provided.model_dump()
            else:
                pose_config_payload = {"kpt_count": pose_kpt_shape[0], "kpt_dim": pose_kpt_shape[1]}

        dataset = session.get(Dataset, dataset_id) if dataset_id else None
        if dataset is None:
            dataset = Dataset(
                id=dataset_id or new_id("ds"),
                name=dataset_payload.name,
                description=dataset_payload.description,
                task_type=dataset_payload.task_type.value,
                pose_config_json=pose_config_payload,
            )
            session.add(dataset)
        elif pose_config_payload is not None and dataset.pose_config_json is None:
            # 异步导入：占位数据集已存在，这里补上推断出的骨架配置。
            dataset.pose_config_json = pose_config_payload
        class_records = [ClassLabel(id=new_id("cls"), dataset_id=dataset.id, class_index=index, name=name, color="#22c55e") for index, name in enumerate(names)]
        session.add_all(class_records)
        class_ids = {item.class_index: item.id for item in class_records}
        class_ids_by_name = {item.name: item.id for item in class_records}
        staged_paths: list[tuple[str, str]] = []
        imported_annotations = 0
        try:
            session.flush()
            for member_name, info in sorted(image_entries.items()):
                if should_cancel is not None and should_cancel():
                    raise ValidationError("import_cancelled", "导入已停止。")
                image_id = new_id("img")
                storage_name = storage.safe_storage_name(PurePosixPath(member_name).name, image_id)
                try:
                    with archive.open(info) as source:
                        width, height = storage.write_image_stream(dataset.id, storage_name, source, max_bytes=limits.max_member_bytes)
                except zipfile.BadZipFile as exc:
                    raise ValidationError("invalid_yolo_archive", "The YOLO archive contains a corrupt image member.") from exc
                staged_paths.append((dataset.id, storage_name))
                split = _split_for_image(member_name, default_split)
                image = ImageItem(
                    id=image_id,
                    dataset_id=dataset.id,
                    file_name=PurePosixPath(member_name).name,
                    storage_name=storage_name,
                    width=width,
                    height=height,
                    split=split,
                    status="unannotated",
                )
                session.add(image)
                session.flush()
                if dataset.task_type == "classify":
                    class_name = _class_for_image(member_name)
                    class_id = class_ids_by_name.get(class_name or "")
                    if class_id is None:
                        raise ValidationError("invalid_classification_layout", "Image class folder is not defined by the archive.")
                    parsed = [
                        Annotation(id=new_id("ann"), class_id=class_id, type="classify", source="imported")
                    ]
                else:
                    label_info = _label_for_image(member_name, labels)
                    label = _read_archive_member(archive, label_info, _MAX_LABEL_BYTES) if label_info else None
                    parsed = _parse_yolo_labels(
                        label,
                        dataset.task_type,
                        width,
                        height,
                        class_ids,
                        source_name=getattr(label_info, "filename", None) or member_name,
                        pose_kpt_shape=pose_kpt_shape,
                    )
                for annotation in parsed:
                    annotation.image_id = image.id
                    annotation.dataset_id = dataset.id
                session.add_all(parsed)
                image.status = "annotated" if parsed else "unannotated"
                imported_annotations += len(parsed)
            refresh_dataset_counts(session, dataset.id)
            session.commit()
        except Exception:
            session.rollback()
            for stored_dataset_id, storage_name in staged_paths:
                storage.image_path(stored_dataset_id, storage_name).unlink(missing_ok=True)
            raise
        session.refresh(dataset)
        return dataset, len(image_entries), imported_annotations
    finally:
        archive.close()
