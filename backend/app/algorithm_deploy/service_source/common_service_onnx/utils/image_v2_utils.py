import os
import time
import math
import base64
import cv2
import numpy as np

class ImageUtilsV2:
    """图像处理工具类 V2（全静态方法，参数显式传递）"""

    class UniqueImageSet:
        def __init__(self):
            self._sets = {}

        def load_set(self, prefix):
            return self._sets.setdefault(prefix, [])

        def add_img(self, image_data, prefix):
            set_prefix, coord = self._parse_prefix(prefix, image_data)
            self._sets.setdefault(set_prefix, []).append((image_data.copy(), coord))

        def delete_set(self, prefix):
            self._sets.pop(prefix, None)

        @staticmethod
        def _parse_prefix(prefix, image_data):
            if "_" not in prefix:
                return prefix, [0, 0, image_data.shape[1], image_data.shape[0]]
            set_prefix, coord_text = prefix.rsplit("_", 1)
            try:
                coord = [int(float(v)) for v in coord_text.split("-")]
            except ValueError:
                coord = [0, 0, image_data.shape[1], image_data.shape[0]]
            if len(coord) != 4:
                coord = [0, 0, image_data.shape[1], image_data.shape[0]]
            return set_prefix, coord

    # ==================== 基础工具 ====================
    @staticmethod
    def base64_to_cv2(base64string: str):
        """将 base64 字符串解码为 cv2 图像（BGR）"""
        try:
            img_data = base64.b64decode(base64string)
            np_arr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            raise ValueError(f'base64字符串解析错误：{e}')
        if img is None:
            raise ValueError('base64字符串解析错误：图片格式非法')
        return img

    @staticmethod
    def run_inference_session(session, input_tensor):
        """执行 ONNXRuntime 或 ACLLite 模型 session。"""
        if hasattr(session, "execute"):
            return session.execute([input_tensor])[0]
        # if hasattr(session, "execute"):
        #     if not hasattr(session, "input_buffer_sizes") and hasattr(session, "_gen_input_dataset"):
        #         session._gen_input_dataset()
        return session.run(
            [output.name for output in session.get_outputs()],
            {session.get_inputs()[0].name: input_tensor},
        )[0]

    @staticmethod
    def prepare_input(image, new_shape=(640, 640), swapRB=False, is_cls=False):
        """
        图像预处理（YOLOv8风格：resize + padding + 归一化 + 转CHW）
        Args:
            image: numpy.ndarray, BGR格式
            new_shape: tuple (height, width)
            swapRB: bool, 是否交换R/B通道（BGR->RGB）
            is_cls: bool, 是否为分类任务（True时直接resize，不padding）
        Returns:
            input_tensor: (1,3,new_h,new_w) float32
            img_height: 原始高度
            img_width: 原始宽度
        """
        img_height, img_width = image.shape[:2]
        new_h, new_w = new_shape

        if is_cls:
            img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            r = min(new_h / img_height, new_w / img_width)
            new_unpad = int(round(img_height * r)), int(round(img_width * r))
            dh = new_h - new_unpad[0]
            dw = new_w - new_unpad[1]
            top = dh // 2
            bottom = dh - top
            left = dw // 2
            right = dw - left
            actual_h = new_unpad[0] + top + bottom
            actual_w = new_unpad[1] + left + right

            if actual_h != new_h:
                bottom += (new_h - actual_h)
            if actual_w != new_w:
                right += (new_w - actual_w)
            img = cv2.resize(image, (new_unpad[1], new_unpad[0]))
            img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                     cv2.BORDER_CONSTANT, value=(114, 114, 114))

        if swapRB:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        input_tensor = np.expand_dims(img, axis=0)
        return input_tensor, img_height, img_width

    # ==================== NMS 和 IoU ====================
    @staticmethod
    def nms(boxes, scores, iou_threshold):
        """非极大值抑制，返回保留的索引列表"""
        sorted_indices = np.argsort(scores)[::-1]
        keep_boxes = []
        while sorted_indices.size > 0:
            box_id = sorted_indices[0]
            keep_boxes.append(box_id)
            ious = ImageUtilsV2.compute_iou(boxes[box_id, :], boxes[sorted_indices[1:], :])
            keep_indices = np.where(ious < iou_threshold)[0]
            sorted_indices = sorted_indices[keep_indices + 1]
        return keep_boxes

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def compute_iou(box, boxes):
        """计算单个框与多个框的IoU"""
        xmin = np.maximum(box[0], boxes[:, 0])
        ymin = np.maximum(box[1], boxes[:, 1])
        xmax = np.minimum(box[2], boxes[:, 2])
        ymax = np.minimum(box[3], boxes[:, 3])
        intersection_area = np.maximum(0, xmax - xmin) * np.maximum(0, ymax - ymin)
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union_area = box_area + boxes_area - intersection_area
        iou = intersection_area / (union_area + 1e-6)
        return iou

    @staticmethod
    def xywh2xyxy(x):
        """Convert [x, y, w, h] to [x1, y1, x2, y2]"""
        y = np.copy(x)
        y[..., 0] = x[..., 0] - x[..., 2] / 2
        y[..., 1] = x[..., 1] - x[..., 3] / 2
        y[..., 2] = x[..., 0] + x[..., 2] / 2
        y[..., 3] = x[..., 1] + x[..., 3] / 2
        return y

    # ==================== 框缩放与映射 ====================
    @staticmethod
    def rescale_boxes(boxes, img_height, img_width, new_shape):
        """
        将模型输出空间的 xywh 框映射回原图坐标（仍为 xywh）
        boxes: (N,4)
        """
        new_h, new_w = new_shape
        r = min(new_h / img_height, new_w / img_width)
        new_unpad_h = int(round(img_height * r))
        new_unpad_w = int(round(img_width * r))
        dh = new_h - new_unpad_h
        dw = new_w - new_unpad_w
        top = dh // 2
        left = dw // 2
        # 减去 padding 并除以缩放因子
        boxes[:, 0] = (boxes[:, 0] - left) / r
        boxes[:, 1] = (boxes[:, 1] - top) / r
        boxes[:, 2] = boxes[:, 2] / r
        boxes[:, 3] = boxes[:, 3] / r
        return boxes

    @staticmethod
    def extract_boxes(boxes_xywh, img_height, img_width, new_shape):
        """boxes_xywh: shape (N,4) 格式为 [x_center, y_center, width, height]（模型输出空间）"""
        boxes = ImageUtilsV2.rescale_boxes(boxes_xywh, img_height, img_width, new_shape)
        boxes = ImageUtilsV2.xywh2xyxy(boxes)
        boxes[:, 0] = np.clip(boxes[:, 0], 0, img_width)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, img_height)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, img_width)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, img_height)
        return boxes

    @staticmethod
    def clip_boxes(boxes, shape):
        """限制目标框位置"""
        boxes[..., 0] = np.clip(boxes[..., 0], 0, shape[1])
        boxes[..., 1] = np.clip(boxes[..., 1], 0, shape[0])
        boxes[..., 2] = np.clip(boxes[..., 2], 0, shape[1])
        boxes[..., 3] = np.clip(boxes[..., 3], 0, shape[0])

    @staticmethod
    def scale_boxes(img1_shape, boxes, img0_shape):
        """将目标框从新图片尺寸映射到原图尺寸"""
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
        boxes[..., [0, 2]] -= pad[0]
        boxes[..., [1, 3]] -= pad[1]
        boxes[..., :4] /= gain
        ImageUtilsV2.clip_boxes(boxes, img0_shape)
        return boxes

    # ==================== 检测后处理 ====================
    @staticmethod
    def process_output(output, conf_threshold, iou_threshold, img_height, img_width, new_shape, num_classes):
        """
        处理检测模型输出（YOLOv8格式）
        假定 output[0] 形状为 (1, num_classes+4, num_dets)  # 格式 A
        """
        predictions = np.squeeze(output[0]).T  # 现在得到 (num_dets, num_classes+4)
        # 置信度取类别维度的最大值
        scores = np.max(predictions[:, 4:4 + num_classes], axis=1)
        mask = scores > conf_threshold
        predictions = predictions[mask, :]
        scores = scores[mask]
        if len(scores) == 0:
            return np.array([]), np.array([]), np.array([])

        class_ids = np.argmax(predictions[:, 4:4 + num_classes], axis=1)
        # 提取框（xywh格式）
        boxes_xywh = predictions[:, :4]
        # 缩放到原图并转为 xyxy
        boxes = ImageUtilsV2.extract_boxes(boxes_xywh, img_height, img_width, new_shape)

        # 按类别NMS
        box_out, score_out, class_out = [], [], []
        for c in range(num_classes):
            idx = (class_ids == c)
            if not np.any(idx):
                continue
            boxes_c = boxes[idx, :]
            scores_c = scores[idx]
            keep = ImageUtilsV2.nms(boxes_c, scores_c, iou_threshold)
            box_out.extend(boxes_c[keep].tolist())
            score_out.extend(scores_c[keep].tolist())
            class_out.extend([c] * len(keep))
        return np.array(box_out), np.array(score_out), np.array(class_out)

    @staticmethod
    def process_box_output(prediction, confidence, iou_thre, num_classes, max_nms=30000, max_wh=7680, max_det=300):
        """目标框处理（更底层，用于分割模型）"""
        bs = prediction.shape[0]
        nm = prediction.shape[1] - num_classes - 4
        mi = 4 + num_classes
        xc = prediction[:, 4:mi].max(1) > confidence
        output = [np.zeros((0, 6 + nm))] * bs
        for xi, x in enumerate(prediction):
            x = x.transpose(1, 0)[xc[xi]]
            if not x.shape[0]:
                continue
            box = x[:, :4]
            cls = x[:, 4:4+num_classes]
            mask = x[:, 4+num_classes:4+num_classes+nm]
            box = ImageUtilsV2.xywh2xyxy(box)
            conf = cls.max(1, keepdims=True)
            j = np.argmax(cls, axis=1, keepdims=True)
            x = np.concatenate((box, conf, j.astype(np.float32), mask), 1)[conf.reshape(-1) > confidence]
            n = x.shape[0]
            if not n:
                continue
            x = x[x[:, 4].argsort()[::-1][:max_nms]]
            c = x[:, 5:6] * max_wh
            boxes, scores = x[:, :4] + c, x[:, 4]
            i = ImageUtilsV2.nms(boxes, scores, iou_thre)
            i = i[:max_det]
            output[xi] = x[i]
        return output

    # ==================== 分割后处理 ====================
    @staticmethod
    def extract_boxes_segment(box_predictions, img_height, img_width, new_shape):
        """分割任务中提取框"""
        boxes = box_predictions[:, :4]
        boxes = ImageUtilsV2.rescale_boxes(boxes, img_height, img_width, new_shape)
        boxes = ImageUtilsV2.xywh2xyxy(boxes)
        boxes[:, 0] = np.clip(boxes[:, 0], 0, img_width)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, img_height)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, img_width)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, img_height)
        return boxes

    @staticmethod
    def process_box_output_seg(output, conf, iou, img_height, img_width, new_shape, num_masks=32):
        """分割模型输出处理，返回 (boxes, scores, classes, mask_predictions)"""
        predictions = np.squeeze(output).T
        num_classes = output.shape[1] - num_masks - 4
        scores = np.max(predictions[:, 4:4+num_classes], axis=1)
        predictions = predictions[scores > conf, :]
        scores = scores[scores > conf]
        if len(scores) == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        box_predictions = predictions[..., :num_classes+4]
        mask_predictions = predictions[..., num_classes+4:]
        class_ids = np.argmax(box_predictions[:, 4:], axis=1)
        boxes = ImageUtilsV2.extract_boxes_segment(box_predictions, img_height, img_width, new_shape)
        # 按类别NMS
        box_out, score_out, class_out, mask_out = [], [], [], []
        for c in range(num_classes):
            idx = (class_ids == c)
            if not np.any(idx):
                continue
            boxes_c = boxes[idx, :]
            scores_c = scores[idx]
            mask_c = mask_predictions[idx, :]
            keep = ImageUtilsV2.nms(boxes_c, scores_c, iou)
            box_out.extend(boxes_c[keep].tolist())
            score_out.extend(scores_c[keep].tolist())
            class_out.extend([c] * len(keep))
            mask_out.extend(mask_c[keep].tolist())
        return np.array(box_out), np.array(score_out), np.array(class_out), np.array(mask_out)

    @staticmethod
    def process_mask_output(boxes, mask_predictions, mask_output, img_height, img_width, new_shape):
        """将分割掩码缩放到原图尺寸"""
        if mask_predictions.shape[0] == 0:
            return []
        mask_output = np.squeeze(mask_output)   # (num_mask, mask_h, mask_w)
        num_mask, mask_h, mask_w = mask_output.shape
        masks = ImageUtilsV2.sigmoid(mask_predictions @ mask_output.reshape((num_mask, -1)))
        masks = masks.reshape((-1, mask_h, mask_w))
        r = min(mask_h / img_height, mask_w / img_width)
        dh, dw = (mask_h - (r * img_height)) / 2, (mask_w - (r * img_width)) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        boxes0 = boxes * np.array([r, r, r, r])
        scale_boxes = boxes0
        scale_boxes[..., [1, 3]] = boxes0[..., [1, 3]] + top
        scale_boxes[..., [0, 2]] = boxes0[..., [0, 2]] + left
        mask_maps = np.zeros((len(scale_boxes), img_height, img_width))
        # r > 1（crop 宽高均小于 proto 分辨率，如 160x160）时 int(1/r) 为 0，
        # cv2.blur 核尺寸为 0 会触发断言；钳到 1（恒等模糊）
        blur_size = (max(1, int(img_width / (r * img_width))), max(1, int(img_height / (r * img_height))))
        for i in range(len(scale_boxes)):
            scale_x1 = int(math.floor(scale_boxes[i][0]))
            scale_y1 = int(math.floor(scale_boxes[i][1]))
            scale_x2 = int(math.ceil(scale_boxes[i][2]))
            scale_y2 = int(math.ceil(scale_boxes[i][3]))
            x1 = int(math.floor(boxes[i][0]))
            y1 = int(math.floor(boxes[i][1]))
            x2 = int(math.ceil(boxes[i][2]))
            y2 = int(math.ceil(boxes[i][3]))
            scale_crop_mask = masks[i][scale_y1:scale_y2, scale_x1:scale_x2]
            crop_mask = cv2.resize(scale_crop_mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
            crop_mask = cv2.blur(crop_mask, blur_size)
            crop_mask = (crop_mask >= 0.5).astype(np.uint8)
            mask_maps[i, y1:y2, x1:x2] = crop_mask
        return mask_maps

    # ==================== 姿态后处理 ====================
    @staticmethod
    def rescale_coords(coords, img_height, img_width, new_shape):
        """反算点坐标到原图"""
        new_h, new_w = new_shape
        res_coords = []
        for coord in coords:
            coord = coord.reshape(-1, 3)
            gain = min(new_h / img_height, new_w / img_width)
            pad = (new_w - img_width * gain) / 2, (new_h - img_height * gain) / 2
            coord[..., 0] -= pad[0]
            coord[..., 1] -= pad[1]
            coord[..., 0] /= gain
            coord[..., 1] /= gain
            coord = ImageUtilsV2.clip_coords(coord, (img_height, img_width))
            res_coords.append(coord)
        return np.array(res_coords)

    @staticmethod
    def clip_coords(coords, shape):
        coords[..., 0] = np.clip(coords[..., 0], 0, shape[1])
        coords[..., 1] = np.clip(coords[..., 1], 0, shape[0])
        return coords

    @staticmethod
    def scale_coords(img1_shape, coords, img0_shape):
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
        coords[..., 0] -= pad[0]
        coords[..., 1] -= pad[1]
        coords[..., 0] /= gain
        coords[..., 1] /= gain
        ImageUtilsV2.clip_coords(coords, img0_shape)
        return coords

    @staticmethod
    def process_output_pose(output, conf, iou, img_height, img_width, new_shape, num_classes):
        """姿态估计后处理"""
        predictions = np.squeeze(output[0]).T
        scores = np.max(predictions[:, 4:4+num_classes], axis=1)
        predictions = predictions[scores > conf, :]
        coords = predictions[:, 4+num_classes:]
        scores = scores[scores > conf]
        if len(scores) == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        class_ids = np.argmax(predictions[:, 4:4+num_classes], axis=1)
        boxes = ImageUtilsV2.extract_boxes(predictions, img_height, img_width, new_shape)
        # 按类别NMS
        box_out, coords_out, score_out, class_out = [], [], [], []
        for c in range(num_classes):
            idx = (class_ids == c)
            if not np.any(idx):
                continue
            boxes_c = boxes[idx, :]
            coords_c = coords[idx, :]
            scores_c = scores[idx]
            keep = ImageUtilsV2.nms(boxes_c, scores_c, iou)
            box_out.extend(boxes_c[keep].tolist())
            coords_out.extend(coords_c[keep].tolist())
            score_out.extend(scores_c[keep].tolist())
            class_out.extend([c] * len(keep))
        if len(coords_out) > 0:
            coords_out = ImageUtilsV2.rescale_coords(np.array(coords_out), img_height, img_width, new_shape)
        return np.array(box_out), np.array(coords_out), np.array(score_out), np.array(class_out)

    # ==================== 分类后处理 ====================
    @staticmethod
    def process_output_cls(preds):
        """分类输出，返回 TOP1 的类别和置信度"""
        conf_list = np.max(preds, axis=1)
        class_list = np.argmax(preds, axis=1)
        return class_list, conf_list

    # ==================== 旋转框后处理 ====================
    @staticmethod
    def _get_covariance_matrix(obb):
        widths = obb[..., 2] / 2
        heights = obb[..., 3] / 2
        angles = obb[..., 4]
        cos_angle = np.cos(angles)
        sin_angle = np.sin(angles)
        a = (widths * cos_angle) ** 2 + (heights * sin_angle) ** 2
        b = (widths * sin_angle) ** 2 + (heights * cos_angle) ** 2
        c = widths * cos_angle * heights * sin_angle
        return a, b, c

    @staticmethod
    def batch_probiou(obb1, obb2, eps=1e-7):
        x1, y1 = obb1[..., 0], obb1[..., 1]
        x2, y2 = obb2[..., 0], obb2[..., 1]
        a1, b1, c1 = ImageUtilsV2._get_covariance_matrix(obb1)
        a2, b2, c2 = ImageUtilsV2._get_covariance_matrix(obb2)
        t1 = ((a1[:, None] + a2) * (y1[:, None] - y2) ** 2 + (b1[:, None] + b2) * (x1[:, None] - x2) ** 2) / (
                (a1[:, None] + a2) * (b1[:, None] + b2) - (c1[:, None] + c2) ** 2 + eps) * 0.25
        t2 = ((c1[:, None] + c2) * (x2 - x1[:, None]) * (y1[:, None] - y2)) / (
                (a1[:, None] + a2) * (b1[:, None] + b2) - (c1[:, None] + c2) ** 2 + eps) * 0.5
        t3 = np.log(((a1[:, None] + a2) * (b1[:, None] + b2) - (c1[:, None] + c2) ** 2) /
                    (4 * np.sqrt((a1 * b1 - c1 ** 2)[:, None] * (a2 * b2 - c2 ** 2)) + eps) + eps) * 0.5
        bd = np.clip(t1 + t2 + t3, eps, 100.0)
        hd = np.sqrt(1.0 - np.exp(-bd) + eps)
        return 1 - hd

    @staticmethod
    def rotated_nms_with_probiou(boxes, scores, iou_threshold=0.5):
        order = scores.argsort()[::-1]
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            if len(order) == 1:
                break
            remaining_boxes = boxes[order[1:]]
            iou_values = ImageUtilsV2.batch_probiou(boxes[i:i+1], remaining_boxes).squeeze(0)
            mask = iou_values < iou_threshold
            order = order[1:][mask]
        return keep

    @staticmethod
    def calculate_obb_corners(x_center, y_center, width, height, angle):
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        dx = width / 2
        dy = height / 2
        corners = [
            (int(x_center + cos_angle * dx - sin_angle * dy), int(y_center + sin_angle * dx + cos_angle * dy)),
            (int(x_center - cos_angle * dx - sin_angle * dy), int(y_center - sin_angle * dx + cos_angle * dy)),
            (int(x_center - cos_angle * dx + sin_angle * dy), int(y_center - sin_angle * dx - cos_angle * dy)),
            (int(x_center + cos_angle * dx + sin_angle * dy), int(y_center + sin_angle * dx - cos_angle * dy)),
        ]
        return corners

    @staticmethod
    def process_output_obb(preds, conf_threshold, iou_threshold, img_height, img_width, new_shape):
        """旋转框检测后处理"""
        new_h, new_w = new_shape
        r = min(new_h / img_width, new_w / img_height)
        ratio = (r, r)
        new_unpad = int(round(img_width * r)), int(round(img_height * r))
        dw, dh = new_h - new_unpad[0], new_w - new_unpad[1]
        dw //= 2
        dh //= 2
        boxes, scores, classes = [], [], []
        num_detections = preds.shape[2]
        num_classes = preds.shape[1] - 5
        for i in range(num_detections):
            detection = preds[0, :, i]
            x_center, y_center, width, height = detection[0], detection[1], detection[2], detection[3]
            angle = detection[-1]
            if num_classes > 0:
                class_confidences = detection[4:4+num_classes]
                if class_confidences.size == 0:
                    continue
                class_id = np.argmax(class_confidences)
                confidence = class_confidences[class_id]
            else:
                confidence = detection[4]
                class_id = 0
            if confidence > conf_threshold:
                x_center = (x_center - dw) / ratio[0]
                y_center = (y_center - dh) / ratio[1]
                width /= ratio[0]
                height /= ratio[1]
                boxes.append([x_center, y_center, width, height, angle])
                scores.append(confidence)
                classes.append(class_id)
        if not boxes:
            return [], [], [], []
        boxes = np.array(boxes)
        scores = np.array(scores)
        classes = np.array(classes)
        keep = ImageUtilsV2.rotated_nms_with_probiou(boxes, scores, iou_threshold)
        res_box, res_score, res_class, res_angle = [], [], [], []
        for idx in keep:
            xc, yc, w, h, ang = boxes[idx]
            conf = scores[idx]
            cls_id = classes[idx]
            corners = ImageUtilsV2.calculate_obb_corners(xc, yc, w, h, ang)
            res_box.append(corners)
            res_score.append(float(conf))
            res_class.append(int(cls_id))
            res_angle.append(float(ang))
        return np.array(res_box), np.array(res_score), np.array(res_class), np.array(res_angle)

    # ==================== 辅助功能（区域、模板匹配等） ====================
    @staticmethod
    def is_point_in_rectangle(x1, y1, x2, y2, px, py):
        xmin, xmax = min(x1, x2), max(x1, x2)
        ymin, ymax = min(y1, y2), max(y1, y2)
        return xmin <= px <= xmax and ymin <= py <= ymax

    @staticmethod
    def is_in_poly(p, poly):
        px, py = p
        inside = False
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i+1) % n]
            if (y1 == py and y2 == py):
                continue
            if min(y1, y2) < py <= max(y1, y2):
                x = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
                if x == px:
                    inside = True
                    break
                elif x > px:
                    inside = not inside
        return inside

    @staticmethod
    def filter_by_size(boxes, scores, classes, filter_size=48, reverse=False):
        """根据尺寸过滤检测框"""
        new_boxes, new_scores, new_classes = [], [], []
        for box, score, cls in zip(boxes, scores, classes):
            w = abs(box[2] - box[0])
            h = abs(box[3] - box[1])
            if reverse:
                if w <= filter_size and h <= filter_size:
                    new_boxes.append(box)
                    new_scores.append(score)
                    new_classes.append(cls)
            else:
                if w >= filter_size and h >= filter_size:
                    new_boxes.append(box)
                    new_scores.append(score)
                    new_classes.append(cls)
        return np.array(new_boxes), np.array(new_scores), np.array(new_classes)

    @staticmethod
    def filter_by_iou(box1, box2, filter_iou=0.5, mode=None, reverse=None):
        x11, y11, x12, y12 = box1
        x21, y21, x22, y22 = box2
        w1 = abs(x11 - x12)
        h1 = abs(y11 - y12)
        w2 = abs(x21 - x22)
        h2 = abs(y21 - y22)
        a1 = w1 * h1
        a2 = w2 * h2
        xi1 = max(x11, x21)
        yi1 = max(y11, y21)
        xi2 = min(x12, x22)
        yi2 = min(y12, y22)
        wi = max(0, xi2 - xi1)
        hi = max(0, yi2 - yi1)
        ai = wi * hi
        if mode:
            if mode == 'min':
                if reverse:
                    return round(ai / min(a1, a2), 3) >= filter_iou
                else:
                    return round(ai / min(a1, a2), 3) <= filter_iou
            elif mode == 'max':
                if reverse:
                    return round(ai / max(a1, a2), 3) >= filter_iou
                else:
                    return round(ai / max(a1, a2), 3) <= filter_iou
            elif mode == 'both':
                if reverse:
                    return (round(ai / a1, 3) >= filter_iou and round(ai / a2, 3) >= filter_iou)
                else:
                    return (round(ai / a1, 3) <= filter_iou and round(ai / a2, 3) <= filter_iou)
            else:
                return False
        else:
            if reverse:
                return round(ai / (a1 + a2 - ai), 3) >= filter_iou
            else:
                return round(ai / (a1 + a2 - ai), 3) <= filter_iou

    @staticmethod
    def template_matching(cv2_img, cv2_img_crop, thres=0.8):
        if cv2_img.shape[2] != 3:
            cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
        result = cv2.matchTemplate(cv2_img, cv2_img_crop, cv2.TM_CCOEFF_NORMED)
        locations = np.unravel_index(np.argmax(result), result.shape)
        det = []
        if float(result[locations]) >= thres:
            locations = locations[::-1]
            det = [locations[0], locations[1],
                   locations[0] + cv2_img_crop.shape[1],
                   locations[1] + cv2_img_crop.shape[0]]
        return det

    @staticmethod
    def image_deduplication(image_new, alert_xyxy, unique_set, template_thres=0.8,
                            iou_thres=0.5, do_dedup=True, freq='d'):
        """
        图像去重，需要传入 unique_set 对象（ImageUtilsV2.UniqueImageSet 实例）
        """
        if do_dedup:
            if freq == 'd':
                time_format = "%Y%m%d"
                time_delta = 86400
            elif freq == 'h':
                time_format = "%Y%m%d-%H"
                time_delta = 3600
            elif freq == 'm':
                time_format = "%Y%m%d-%H%M"
                time_delta = 60
            else:
                raise ValueError('重复图片库重置频率错误')
            tstruct = time.localtime()
            former_day_str = time.strftime(time_format, time.localtime(time.mktime(tstruct) - time_delta))
            unique_set.delete_set(prefix=former_day_str)
            alert_database = unique_set.load_set(prefix=time.strftime(time_format, tstruct))
            if len(alert_database) == 0:
                unique_set.add_img(image_data=image_new,
                                   prefix=time.strftime("%Y%m%d-%H%M%S", tstruct) + '_' + "-".join(map(str, alert_xyxy)))
                return False
            else:
                for image, coord in alert_database:
                    det = ImageUtilsV2.template_matching(image_new,
                                                         image[coord[1]:coord[3], coord[0]:coord[2]],
                                                         template_thres)
                    if det and ImageUtilsV2.filter_by_iou(alert_xyxy, det, filter_iou=iou_thres, reverse=True):
                        return True
                unique_set.add_img(image_data=image_new,
                                   prefix=time.strftime("%Y%m%d-%H%M%S", tstruct) + '_' + "-".join(map(str, alert_xyxy)))
                return False
        else:
            return False

    @staticmethod
    def order_4points(pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    @staticmethod
    def four_point_transform(image, pts, x_offset=3, y_offset=3):
        rect = ImageUtilsV2.order_4points(pts)
        tl, tr, br, bl = rect
        tl = np.array([max(0, tl[0] - x_offset), max(0, tl[1] - y_offset)])
        tr = np.array([min(image.shape[1], tr[0] + x_offset), max(0, tr[1] - y_offset)])
        bl = np.array([max(0, bl[0] - x_offset), min(image.shape[0], bl[1] + y_offset)])
        br = np.array([min(image.shape[1], br[0] + x_offset), min(image.shape[0], br[1] + y_offset)])
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))
        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
        return warped

    @staticmethod
    def has_valid_areas(pos):
        if not pos:
            return False
        for area_info in pos:
            areas = area_info.get("areas", [])
            if areas:
                return True
        return False

    @staticmethod
    def is_point_in_areas(point_x, point_y, pos):
        for area_info in pos:
            areas = area_info.get("areas", [])
            if not areas:
                continue
            if len(areas) >= 2:
                x1 = areas[0]['x']
                y1 = areas[0]['y']
                x2 = areas[-1]['x']
                y2 = areas[-1]['y']
                rect_x1 = min(x1, x2)
                rect_y1 = min(y1, y2)
                rect_x2 = max(x1, x2)
                rect_y2 = max(y1, y2)
                if (rect_x1 <= point_x <= rect_x2) and (rect_y1 <= point_y <= rect_y2):
                    return True
        return False

    @staticmethod
    def filter_boxes_by_areas(boxes, scores, classes, pos):
        if not ImageUtilsV2.has_valid_areas(pos):
            return boxes, scores, classes
        filtered_boxes, filtered_scores, filtered_classes = [], [], []
        for box, score, cls in zip(boxes, scores, classes):
            center_x = (box[0] + box[2]) / 2
            center_y = (box[1] + box[3]) / 2
            if ImageUtilsV2.is_point_in_areas(center_x, center_y, pos):
                filtered_boxes.append(box)
                filtered_scores.append(score)
                filtered_classes.append(cls)
        return np.array(filtered_boxes), np.array(filtered_scores), np.array(filtered_classes)

    # ==================== 红外 DLT-664 温度解析 ====================
    DLT664_ATTR_MAP = [
        ('IRDataOffset', -20, 4, 1, 2, 'I', 2),
        ('IRImage', 0, 1, ['IRDataOffset'], 0, 'img', 0),
        ('fileVersion', 'offset', 2, 1, 0, 'H', 1),
        ('width', 'offset', 2, 1, 0, 'H', 1),
        ('height', 'offset', 2, 1, 0, 'H', 1),
        ('dateTime', 'offset', 1, 14, 0, 'str', 1),
        ('IRdata', 'offset', 4, ['height', 'width'], 0, 'data', 1),
        ('emiss', 'offset', 4, 1, 0, 'f', 1),
        ('ambientTemperature', 'offset', 4, 1, 0, 'f', 1),
        ('len', 'offset', 1, 1, 0, 'B', 1),
        ('distance', 'offset', 4, 1, 0, 'I', 1),
        ('relativeHumidity', 'offset', 1, 1, 0, 'B', 1),
        ('reflectiveTemperature', 'offset', 4, 1, 0, 'f', 1),
        ('productor', 'offset', 1, 32, 0, 'str', 1),
        ('type', 'offset', 1, 32, 0, 'str', 1),
        ('serialNo', 'offset', 1, 32, 0, 'str', 1),
        ('lon', 'offset', 8, 1, 0, 'd', 1),
        ('lat', 'offset', 8, 1, 0, 'd', 1),
        ('alt', 'offset', 4, 1, 0, 'i', 1),
        ('descriptionLength', 'offset', 4, 1, 0, 'I', 1),
        ('descriptionData', 'offset', 1, 'descriptionLength', 0, 'str', 1),
    ]
    # ==================== 区域解析 ====================
    @staticmethod
    def get_pos_list(args):
        """解析请求中的 pos 区域，返回三维列表 [[[x,y],...]]"""
        if args is None:
            return []
        pos = args.get("pos")
        if not pos:
            pos = []
        pos_list = []
        for position in pos:
            temp_position = []
            areas = position.get("areas")
            if areas:
                for vector in areas:
                    point_list = [vector.get("x"), vector.get("y")]
                    temp_position.append(point_list)
            pos_list.append(temp_position)
        return pos_list

    @staticmethod
    def parse_roi_area(pos_list: list):
        """
        从请求的 pos 字段解析矩形区域 (xmin, ymin, xmax, ymax)
        取第一个有效区域的前两个点作为矩形对角点
        """
        if not pos_list:
            return None
        for pos_item in pos_list:
            areas = pos_item.get("areas", [])
            if len(areas) >= 2:
                x1 = areas[0].get("x")
                y1 = areas[0].get("y")
                x2 = areas[1].get("x")
                y2 = areas[1].get("y")
                if None not in (x1, y1, x2, y2):
                    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        return None

    @staticmethod
    def is_in_area(point, area):
        """判断点是否在区域内（支持单点、矩形、多边形）"""
        x, y = point
        if len(area) == 1:
            return x == area[0][0] and y == area[0][1]
        elif len(area) == 2:
            x1, y1 = area[0]
            x2, y2 = area[1]
            return min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)
        else:
            n = len(area)
            inside = False
            p1x, p1y = area[0]
            for i in range(1, n + 1):
                p2x, p2y = area[i % n]
                if y > min(p1y, p2y):
                    if y <= max(p1y, p2y):
                        if x <= max(p1x, p2x):
                            if p1y != p2y:
                                xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                            if p1x == p2x or x <= xints:
                                inside = not inside
                p1x, p1y = p2x, p2y
            return inside

    @staticmethod
    def is_in_areas(point, areas):
        for area in areas:
            if ImageUtilsV2.is_in_area(point, area):
                return True
        return False

    # ==================== UniqueImageSet 内部类 ====================
    class UniqueImageSet:
        """图片集合管理类（原 commons 中的实现）"""
        def __init__(self):
            self.image_dir = './tmp/imgset'
            if not os.path.exists(self.image_dir):
                os.makedirs(self.image_dir)

        def load_set(self, prefix=None):
            out_data = []
            for iname in os.listdir(self.image_dir):
                if isinstance(prefix, str) and prefix:
                    if iname.startswith(prefix):
                        parts = iname.replace('.jpg', '').split('_')[-1].split('-')
                        x1, y1, x2, y2 = map(int, parts)
                        out_data.append((cv2.imread(os.path.join(self.image_dir, iname)), (x1, y1, x2, y2)))
                    else:
                        os.remove(os.path.join(self.image_dir, iname))
                else:
                    parts = iname.replace('.jpg', '').split('_')[-1].split('-')
                    x1, y1, x2, y2 = map(int, parts)
                    out_data.append((cv2.imread(os.path.join(self.image_dir, iname)), (x1, y1, x2, y2)))
            return out_data

        def add_img(self, image_data=None, prefix=None):
            if image_data is not None and prefix is not None:
                return cv2.imwrite(os.path.join(self.image_dir, prefix + '.jpg'), image_data,
                                   [cv2.IMWRITE_JPEG_QUALITY, 100])
            return

        def delete_set(self, prefix=None):
            if prefix is not None:
                for iname in os.listdir(self.image_dir):
                    if iname.startswith(prefix):
                        os.remove(os.path.join(self.image_dir, iname))

    # ==================== 帧差对比 ====================
    @staticmethod
    def image_filter(prev_img: np.ndarray, current_img: np.ndarray, threshold: int = 15) -> bool:
        """帧差法判断前后帧差异
        Args:
            prev_img: 缓存的上一张灰度图
            current_img: 当前的灰度图
            threshold: 阈值，帧差>该值时认为有差异
        Returns:
            True: 有差异（需要推理）
            False: 无差异（可跳过推理）
        """
        diff = cv2.absdiff(prev_img, current_img)
        current_diff = np.sum(diff) / (diff.shape[0] * diff.shape[1])
        return current_diff > threshold
