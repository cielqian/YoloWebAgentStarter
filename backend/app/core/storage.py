from __future__ import annotations

import io
import re
import shutil
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.errors import ValidationError

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class Storage:
    def __init__(self, data_dir: Path, import_root: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.import_root = import_root.resolve()
        self.datasets_dir = self.data_dir / "datasets"
        self.source_datasets_dir = self.data_dir / "source-datasets"
        self.test_datasets_dir = self.data_dir / "test-datasets"
        self.exports_dir = self.data_dir / "exports"
        self.training_dir = self.data_dir / "runs" / "training"
        self.evaluation_dir = self.data_dir / "runs" / "evaluation"
        self.auto_annotation_dir = self.data_dir / "runs" / "auto-annotation"
        self.models_dir = self.data_dir / "models"
        self.tmp_dir = self.data_dir / "tmp"
        self.video_imports_dir = self.data_dir / "video-imports"

    def weights_dir(self) -> Path:
        directory = self.data_dir / "weights"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def weight_path(self, name: str) -> Path:
        candidate = (self.weights_dir() / name).resolve()
        if not _is_within(candidate, self.weights_dir().resolve()):
            raise ValidationError("unsafe_path", "Weight name escapes the managed weights directory.")
        return candidate

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.datasets_dir / dataset_id

    def version_snapshot_path(self, dataset_id: str, version_id: str) -> Path:
        """Snapshot JSON for a dataset version; lives under the dataset dir so
        dataset deletion cleans up versions together with images."""

        path = self.dataset_dir(dataset_id) / "versions" / f"{version_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def images_dir(self, dataset_id: str) -> Path:
        path = self.dataset_dir(dataset_id) / "images"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def image_path(self, dataset_id: str, storage_name: str) -> Path:
        candidate = (self.images_dir(dataset_id) / storage_name).resolve()
        if not _is_within(candidate, self.images_dir(dataset_id).resolve()):
            raise ValidationError("unsafe_path", "Image path escapes the managed dataset directory.")
        return candidate

    def resolve_import_directory(self, requested: str) -> Path:
        raw = Path(requested).expanduser()
        candidate = raw.resolve() if raw.is_absolute() else (self.import_root / raw).resolve()
        if not _is_within(candidate, self.import_root):
            raise ValidationError("import_path_outside_root", "Import path must be inside YWA_IMPORT_ROOT.")
        if not candidate.is_dir():
            raise ValidationError("import_directory_missing", "Import directory does not exist.")
        return candidate

    def resolve_import_file(self, candidate: Path) -> Path:
        """Resolve one scanned file without allowing symlinks to escape the import root."""

        resolved = candidate.resolve()
        if not _is_within(resolved, self.import_root):
            raise ValidationError("import_path_outside_root", "Import file must stay inside YWA_IMPORT_ROOT.")
        if not resolved.is_file():
            raise ValidationError("import_file_missing", "Import file does not exist.")
        return resolved

    def safe_storage_name(self, original_name: str, image_id: str) -> str:
        source = Path(original_name).name
        suffix = Path(source).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValidationError("unsupported_image_format", f"Unsupported image format: {suffix or 'unknown'}.")
        stem = _SAFE_NAME.sub("_", Path(source).stem).strip("._") or "image"
        return f"{image_id}_{stem}{suffix}"

    def _verify_image(self, destination: Path) -> tuple[int, int]:
        """Validate a newly written managed image and return its dimensions."""

        try:
            with Image.open(destination) as image:
                image.verify()
            with Image.open(destination) as image:
                width, height = image.size
        except (OSError, UnidentifiedImageError) as exc:
            destination.unlink(missing_ok=True)
            raise ValidationError("invalid_image", "The uploaded file is not a readable image.") from exc
        if width <= 0 or height <= 0:
            destination.unlink(missing_ok=True)
            raise ValidationError("invalid_image_size", "Image dimensions must be greater than zero.")
        return width, height

    def write_image_stream(
        self,
        dataset_id: str,
        storage_name: str,
        source: BinaryIO,
        *,
        max_bytes: int,
        chunk_bytes: int = 1024 * 1024,
    ) -> tuple[int, int]:
        """Stream an image into managed storage without buffering the source in memory."""

        destination = self.image_path(dataset_id, storage_name)
        try:
            total = 0
            with destination.open("wb") as target:
                while chunk := source.read(chunk_bytes):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValidationError("image_too_large", "Image exceeds the configured archive member limit.")
                    target.write(chunk)
        except (OSError, ValidationError):
            destination.unlink(missing_ok=True)
            raise
        return self._verify_image(destination)

    def write_image(self, dataset_id: str, storage_name: str, content: bytes) -> tuple[int, int]:
        return self.write_image_stream(dataset_id, storage_name, io.BytesIO(content), max_bytes=len(content))

    def read_image(self, dataset_id: str, storage_name: str) -> bytes:
        path = self.image_path(dataset_id, storage_name)
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ValidationError("image_read_failed", "Could not read the managed image file.") from exc

    def copy_image(self, source: Path, dataset_id: str, storage_name: str) -> tuple[int, int]:
        try:
            content = source.read_bytes()
        except OSError as exc:
            raise ValidationError("image_read_failed", f"Could not read {source.name}.") from exc
        return self.write_image(dataset_id, storage_name, content)

    def remove_dataset(self, dataset_id: str) -> None:
        directory = self.dataset_dir(dataset_id).resolve()
        if _is_within(directory, self.datasets_dir.resolve()) and directory.exists():
            shutil.rmtree(directory)

    def source_dataset_dir(self, source_dataset_id: str) -> Path:
        return self.source_datasets_dir / source_dataset_id

    def source_images_dir(self, source_dataset_id: str) -> Path:
        path = self.source_dataset_dir(source_dataset_id) / "images"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def source_image_path(self, source_dataset_id: str, storage_name: str) -> Path:
        candidate = (self.source_images_dir(source_dataset_id) / storage_name).resolve()
        if not _is_within(candidate, self.source_images_dir(source_dataset_id).resolve()):
            raise ValidationError("unsafe_path", "Image path escapes the managed source dataset directory.")
        return candidate

    def write_source_image(self, source_dataset_id: str, storage_name: str, content: bytes, *, max_bytes: int) -> tuple[int, int]:
        destination = self.source_image_path(source_dataset_id, storage_name)
        try:
            if len(content) > max_bytes:
                raise ValidationError("image_too_large", "Image exceeds the configured upload limit.")
            destination.write_bytes(content)
        except (OSError, ValidationError):
            destination.unlink(missing_ok=True)
            raise
        return self._verify_image(destination)

    def ensure_source_thumbnail(self, source_dataset_id: str, storage_name: str) -> Path:
        """返回缓存好的 JPEG 缩略图路径；首次访问时从原图生成。"""
        thumbnail = self.source_dataset_dir(source_dataset_id) / "thumbs" / f"{Path(storage_name).stem}.jpg"
        original = self.source_image_path(source_dataset_id, storage_name)
        return self._render_thumbnail(original, thumbnail, missing="source_image_file_not_found")

    def ensure_dataset_thumbnail(self, dataset_id: str, image_id: str, storage_name: str) -> Path:
        """数据集图片的缓存缩略图（标注页列表等小图场景）；首次访问时生成。"""
        thumbnail = self.dataset_dir(dataset_id) / "thumbs" / f"{image_id}.jpg"
        original = self.image_path(dataset_id, storage_name)
        return self._render_thumbnail(original, thumbnail, missing="image_file_not_found")

    def _render_thumbnail(self, original: Path, thumbnail: Path, missing: str) -> Path:
        thumbnail.parent.mkdir(parents=True, exist_ok=True)
        if thumbnail.is_file():
            return thumbnail
        if not original.is_file():
            raise ValidationError(missing, "图片文件不存在。")
        try:
            with Image.open(original) as image:
                image = ImageOps.exif_transpose(image)
                if image.mode != "RGB":
                    image = image.convert("RGB")
                image.thumbnail((320, 320))
                image.save(thumbnail, format="JPEG", quality=80)
        except (OSError, UnidentifiedImageError) as exc:
            thumbnail.unlink(missing_ok=True)
            raise ValidationError("thumbnail_failed", f"生成缩略图失败：{exc}") from exc
        return thumbnail

    def remove_source_dataset(self, source_dataset_id: str) -> None:
        directory = self.source_dataset_dir(source_dataset_id).resolve()
        if _is_within(directory, self.source_datasets_dir.resolve()) and directory.exists():
            shutil.rmtree(directory)

    # -- 算法测试模块:测试数据集存储(data/test-datasets/{id}/images|thumbs) --

    def test_dataset_dir(self, test_dataset_id: str) -> Path:
        return self.test_datasets_dir / test_dataset_id

    def test_images_dir(self, test_dataset_id: str) -> Path:
        path = self.test_dataset_dir(test_dataset_id) / "images"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def test_image_path(self, test_dataset_id: str, storage_name: str) -> Path:
        candidate = (self.test_images_dir(test_dataset_id) / storage_name).resolve()
        if not _is_within(candidate, self.test_images_dir(test_dataset_id).resolve()):
            raise ValidationError("unsafe_path", "Image path escapes the managed test dataset directory.")
        return candidate

    def write_test_image(self, test_dataset_id: str, image_id: str, file_name: str, content: bytes, *, max_bytes: int) -> tuple[str, int, int]:
        """写一张测试图片并返回 (storage_name, width, height);storage_name 带 image_id 前缀防重名。"""

        source = Path(file_name).name
        suffix = Path(source).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValidationError("unsupported_image_format", f"Unsupported image format: {suffix or 'unknown'}.")
        stem = _SAFE_NAME.sub("_", Path(source).stem).strip("._") or "image"
        storage_name = f"{image_id}_{stem}{suffix}"
        destination = self.test_image_path(test_dataset_id, storage_name)
        try:
            if len(content) > max_bytes:
                raise ValidationError("image_too_large", "Image exceeds the configured upload limit.")
            destination.write_bytes(content)
        except (OSError, ValidationError):
            destination.unlink(missing_ok=True)
            raise
        width, height = self._verify_image(destination)
        return storage_name, width, height

    def ensure_test_thumbnail(self, test_dataset_id: str, image_id: str, storage_name: str) -> Path:
        thumbnail = self.test_dataset_dir(test_dataset_id) / "thumbs" / f"{image_id}.jpg"
        original = self.test_image_path(test_dataset_id, storage_name)
        return self._render_thumbnail(original, thumbnail, missing="test_image_file_not_found")

    def remove_test_dataset(self, test_dataset_id: str) -> None:
        directory = self.test_dataset_dir(test_dataset_id).resolve()
        if _is_within(directory, self.test_datasets_dir.resolve()) and directory.exists():
            shutil.rmtree(directory)

    def video_import_task_dir(self, task_id: str) -> Path:
        candidate = (self.video_imports_dir / task_id).resolve()
        if not _is_within(candidate, self.video_imports_dir.resolve()):
            raise ValidationError("unsafe_path", "Video import path escapes managed storage.")
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def video_import_source_path(self, task_id: str, storage_name: str) -> Path:
        directory = self.video_import_task_dir(task_id) / "input"
        directory.mkdir(parents=True, exist_ok=True)
        candidate = (directory / Path(storage_name).name).resolve()
        if not _is_within(candidate, directory.resolve()):
            raise ValidationError("unsafe_path", "Video source path escapes managed storage.")
        return candidate

    def write_video_upload(self, task_id: str, storage_name: str, source: BinaryIO, *, max_bytes: int) -> tuple[Path, int, str]:
        """Stream one video into task-owned storage and return its SHA-256 digest."""

        destination = self.video_import_source_path(task_id, storage_name)
        digest = sha256()
        total = 0
        try:
            with destination.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValidationError("video_upload_too_large", "Video upload exceeds the configured limit.")
                    digest.update(chunk)
                    target.write(chunk)
        except (OSError, ValidationError):
            destination.unlink(missing_ok=True)
            raise
        return destination, total, digest.hexdigest()

    def remove_video_import_task(self, task_id: str) -> None:
        directory = (self.video_imports_dir / task_id).resolve()
        if _is_within(directory, self.video_imports_dir.resolve()) and directory.exists():
            shutil.rmtree(directory)

    def export_path(self, file_name: str) -> Path:
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        candidate = (self.exports_dir / Path(file_name).name).resolve()
        if not _is_within(candidate, self.exports_dir.resolve()):
            raise ValidationError("unsafe_path", "Export path escapes the managed export directory.")
        return candidate

    def training_task_dir(self, task_id: str) -> Path:
        candidate = (self.training_dir / task_id).resolve()
        if not _is_within(candidate, self.training_dir.resolve()):
            raise ValidationError("unsafe_path", "Training task path escapes the managed training directory.")
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def managed_training_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser().resolve()
        if not _is_within(candidate, self.training_dir.resolve()):
            raise ValidationError("unsafe_path", "Training path must stay inside the managed training directory.")
        return candidate

    def evaluation_task_dir(self, evaluation_id: str) -> Path:
        candidate = (self.evaluation_dir / evaluation_id).resolve()
        if not _is_within(candidate, self.evaluation_dir.resolve()):
            raise ValidationError("unsafe_path", "Evaluation task path escapes the managed evaluation directory.")
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def auto_annotation_task_dir(self, task_id: str) -> Path:
        candidate = (self.auto_annotation_dir / task_id).resolve()
        if not _is_within(candidate, self.auto_annotation_dir.resolve()):
            raise ValidationError("unsafe_path", "Auto-annotation task path escapes the managed auto-annotation directory.")
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def managed_evaluation_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser().resolve()
        if not _is_within(candidate, self.evaluation_dir.resolve()):
            raise ValidationError("unsafe_path", "Evaluation path must stay inside the managed evaluation directory.")
        return candidate

    def remove_evaluation_task(self, evaluation_id: str) -> None:
        directory = (self.evaluation_dir / evaluation_id).resolve()
        if _is_within(directory, self.evaluation_dir.resolve()) and directory.exists():
            shutil.rmtree(directory)

    def model_version_dir(self, model_id: str) -> Path:
        candidate = (self.models_dir / model_id).resolve()
        if not _is_within(candidate, self.models_dir.resolve()):
            raise ValidationError("unsafe_path", "Model path escapes the managed model directory.")
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def model_test_path(self, model_id: str, record_id: str, file_name: str) -> Path:
        directory = self.model_version_dir(model_id) / "tests"
        directory.mkdir(parents=True, exist_ok=True)
        candidate = (directory / f"{record_id}_{Path(file_name).name}").resolve()
        if not _is_within(candidate, directory.resolve()):
            raise ValidationError("unsafe_path", "Model test image path escapes managed storage.")
        return candidate

    def write_model_test_image(self, model_id: str, record_id: str, file_name: str, content: bytes) -> Path:
        path = self.model_test_path(model_id, record_id, file_name)
        try:
            path.write_bytes(content)
        except OSError as exc:
            raise ValidationError("model_test_write_failed", "Could not store the managed model test image.") from exc
        return path

    def managed_model_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser().resolve()
        if not _is_within(candidate, self.models_dir.resolve()):
            raise ValidationError("unsafe_path", "Model path must stay inside the managed model directory.")
        return candidate

    def copy_model_artifact(self, source: Path, model_id: str, file_name: str) -> Path:
        source = source.expanduser().resolve()
        if not source.is_file():
            raise ValidationError("model_file_missing", "The model artifact does not exist on disk.")
        return self._write_model_artifact(source.read_bytes(), model_id, file_name)

    def copy_model_artifact_from_bytes(self, content: bytes, model_id: str, file_name: str) -> Path:
        """上传模型直接落盘(与 copy_model_artifact 同目录与安全约束)。"""

        return self._write_model_artifact(content, model_id, file_name)

    def _write_model_artifact(self, content: bytes, model_id: str, file_name: str) -> Path:
        destination = (self.model_version_dir(model_id) / Path(file_name).name).resolve()
        if not _is_within(destination, self.model_version_dir(model_id).resolve()):
            raise ValidationError("unsafe_path", "Model artifact path escapes the managed model directory.")
        destination.write_bytes(content)
        return destination

    def remove_model_version(self, model_id: str) -> None:
        directory = self.model_version_dir(model_id)
        if directory.exists():
            shutil.rmtree(directory)

    def remove_training_task(self, task_id: str) -> None:
        directory = self.training_task_dir(task_id)
        if directory.exists():
            shutil.rmtree(directory)
