import cv2
import time
import numpy as np
import os

class RKNNUtils:
    """封装 RKNN 相关的图像处理工具函数"""

    @staticmethod
    def xywh2xyxy(x):
        y = np.copy(x)
        y[..., 0] = x[..., 0] - x[..., 2] / 2
        y[..., 1] = x[..., 1] - x[..., 3] / 2
        y[..., 2] = x[..., 0] + x[..., 2] / 2
        y[..., 3] = x[..., 1] + x[..., 3] / 2
        return y

    @staticmethod
    def clip_boxes(boxes, shape):
        boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, shape[1])
        boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, shape[0])

    @staticmethod
    def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
        if ratio_pad is None:
            gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
            pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
        else:
            gain = ratio_pad[0][0]
            pad = ratio_pad[1]
        boxes[..., [0, 2]] -= pad[0]
        boxes[..., [1, 3]] -= pad[1]
        boxes[..., :4] /= gain
        RKNNUtils.clip_boxes(boxes, img0_shape)
        return boxes

    @staticmethod
    def crop_mask(masks, boxes):
        n, h, w = masks.shape
        x1, y1, x2, y2 = np.split(boxes[:, :, None], 4, axis=1)
        r = np.arange(w, dtype=np.float32)[None, None, :]
        c = np.arange(h, dtype=np.float32)[None, :, None]
        return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1 + np.exp(-x))

    @staticmethod
    def process_mask(protos, masks_in, bboxes, shape):
        c, mh, mw = protos.shape
        ih, iw = shape
        masks = RKNNUtils.sigmoid(masks_in @ protos.reshape(c, -1)).reshape(-1, mh, mw)

        downsampled_bboxes = bboxes.copy()
        downsampled_bboxes[:, 0] *= mw / iw
        downsampled_bboxes[:, 2] *= mw / iw
        downsampled_bboxes[:, 3] *= mh / ih
        downsampled_bboxes[:, 1] *= mh / ih

        masks = RKNNUtils.crop_mask(masks, downsampled_bboxes)
        masks = np.transpose(masks, [1, 2, 0])
        masks = cv2.resize(masks, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)

        if masks.ndim == 3:
            masks = np.transpose(masks, [2, 0, 1])
        return np.where(masks > 0.5, masks, 0)

    @staticmethod
    def nms(bboxes, scores, threshold=0.5):
        x1 = bboxes[:, 0]
        y1 = bboxes[:, 1]
        x2 = bboxes[:, 2]
        y2 = bboxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, (xx2 - xx1))
            h = np.maximum(0.0, (yy2 - yy1))
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            ids = np.where(iou <= threshold)[0]
            order = order[ids + 1]
        return keep

    @staticmethod
    def non_max_suppression(
            prediction,
            conf_thres=0.25,
            iou_thres=0.45,
            classes=None,
            agnostic=False,
            multi_label=False,
            labels=(),
            max_det=300,
            nc=0,
    ):
        assert 0 <= conf_thres <= 1, f'Invalid Confidence threshold {conf_thres}'
        assert 0 <= iou_thres <= 1, f'Invalid IoU {iou_thres}'

        bs = prediction.shape[0]
        nc = nc or (prediction.shape[1] - 4)
        nm = prediction.shape[1] - nc - 4
        mi = 4 + nc
        xc = np.max(prediction[:, 4:mi], axis=1) > conf_thres

        max_wh = 7680
        max_nms = 30000
        time_limit = 0.5 + 0.05 * bs
        multi_label &= nc > 1

        t = time.time()
        output = [np.zeros((0, 6 + nm))] * bs

        for xi, x in enumerate(prediction):
            x = np.transpose(x, [1, 0])[xc[xi]]
            if not x.shape[0]:
                continue

            box, cls, mask = np.split(x, [4, 4 + nc], axis=1)
            box = RKNNUtils.xywh2xyxy(box)
            j = np.argmax(cls, axis=1)
            conf = cls[np.array(range(j.shape[0])), j].reshape(-1, 1)
            x = np.concatenate([box, conf, j.reshape(-1, 1), mask], axis=1)[conf.reshape(-1, ) > conf_thres]

            n = x.shape[0]
            if not n:
                continue
            x = x[np.argsort(x[:, 4])[::-1][:max_nms]]

            c = x[:, 5:6] * max_wh
            boxes, scores = x[:, :4] + c, x[:, 4]
            i = RKNNUtils.nms(boxes, scores, iou_thres)
            i = i[:max_det]
            output[xi] = x[i]

            if (time.time() - t) > time_limit:
                break
        return output

    @staticmethod
    def make_anchors(feats_shape, strides, grid_cell_offset=0.5):
        anchor_points, stride_tensor = [], []
        assert feats_shape is not None
        dtype_ = np.float
        for i, stride in enumerate(strides):
            _, _, h, w = feats_shape[i]
            sx = np.arange(w, dtype=dtype_) + grid_cell_offset
            sy = np.arange(h, dtype=dtype_) + grid_cell_offset
            sy, sx = np.meshgrid(sy, sx, indexing='ij')
            anchor_points.append(np.stack((sx, sy), -1).reshape(-1, 2))
            stride_tensor.append(np.full((h * w, 1), stride, dtype=dtype_))
        return np.concatenate(anchor_points), np.concatenate(stride_tensor)

    @staticmethod
    def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
        lt, rb = np.split(distance, 2, dim)
        x1y1 = anchor_points - lt
        x2y2 = anchor_points + rb
        if xywh:
            c_xy = (x1y1 + x2y2) / 2
            wh = x2y2 - x1y1
            return np.concatenate((c_xy, wh), dim)
        return np.concatenate((x1y1, x2y2), dim)

    @staticmethod
    def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
        shape = im.shape[:2]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:
            r = min(r, 1.0)
        ratio = r, r
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        if auto:
            dw, dh = np.mod(dw, stride), np.mod(dh, stride)
        elif scaleFill:
            dw, dh = 0.0, 0.0
            new_unpad = (new_shape[1], new_shape[0])
            ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
        dw /= 2
        dh /= 2
        if shape[::-1] != new_unpad:
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return im, ratio, (dw, dh)

    @staticmethod
    def preprocess(image, input_height, input_width):
        image_3c = image
        image_3c = cv2.cvtColor(image_3c, cv2.COLOR_BGR2RGB)
        image_3c, ratio, pad = RKNNUtils.letterbox(image_3c, new_shape=[input_height, input_width], auto=False)
        image_4c = np.array(image_3c) / 255.0
        image_4c = np.transpose(image_4c, (2, 0, 1))
        image_4c = np.expand_dims(image_4c, axis=0).astype(np.float32)
        image_4c = np.ascontiguousarray(image_4c)
        return image_4c, image_3c, ratio, pad

    @staticmethod
    def postprocess(preds, img, orig_img, OBJ_THRESH, NMS_THRESH, classes=None):
        p = RKNNUtils.non_max_suppression(preds[0],
                                          OBJ_THRESH,
                                          NMS_THRESH,
                                          agnostic=False,
                                          max_det=300,
                                          nc=classes,
                                          classes=None)

        results = []
        proto = preds[1]

        for i, pred in enumerate(p):
            shape = orig_img.shape

            if not len(pred):
                results.append([[], [], []])
                continue

            masks = RKNNUtils.process_mask(proto[i], pred[:, 6:], pred[:, :4], img.shape[2:])
            if masks.ndim == 2:
                masks = np.expand_dims(masks, axis=0)

            pred[:, :4] = RKNNUtils.scale_boxes(img.shape[2:], pred[:, :4], shape).round()
            results.append([pred[:, :6], masks, shape[:2]])
        return results

    @staticmethod
    def gen_color(class_num):
        color_list = []
        np.random.seed(1)
        while len(color_list) < class_num:
            a = list(map(int, np.random.choice(range(255), 3)))
            if np.sum(a) == 0:
                continue
            color_list.append(a)
        return color_list

    @staticmethod
    def vis_result(image_3c, results, colorlist, CLASSES, result_path):
        boxes, masks, shape = results
        image_3c = cv2.cvtColor(image_3c, cv2.COLOR_RGB2BGR)
        vis_img = image_3c.copy()
        mask_img = np.zeros_like(image_3c, dtype=np.uint8)
        cls_list = []
        center_list = []

        for box, mask in zip(boxes, masks):
            cls = int(box[-1])
            cls_list.append(cls)
            color = tuple(int(c) for c in colorlist[cls])

            mask_bool = mask > 0.5
            if mask_bool.sum() > 0:
                mask_img[mask_bool] = color

                dummy_img = np.zeros_like(image_3c)
                dummy_img[mask_bool] = color
                centroid = np.mean(np.argwhere(dummy_img), axis=0)
                if not np.isnan(centroid).all():
                    centroid_x, centroid_y = int(centroid[1]), int(centroid[0])
                    center_list.append([centroid_x, centroid_y])

        vis_img = cv2.addWeighted(vis_img, 0.5, mask_img, 0.5, 0)
        for j in range(len(center_list)):
            cv2.circle(vis_img, (center_list[j][0], center_list[j][1]), radius=5, color=(0, 0, 255), thickness=-1)

        vis_img = np.concatenate([image_3c, mask_img, vis_img], axis=1)

        for i in range(len(CLASSES)):
            num = cls_list.count(i)
            if num != 0:
                print(f">>>>>>>>>>>>>Found {num} {CLASSES[i]}<<<<<<<<<<<<<<<<")
        cv2.imwrite(f"./{result_path}/origin_image.jpg", image_3c)
        cv2.imwrite(f"./{result_path}/mask_image.jpg", mask_img)
        cv2.imwrite(f"./{result_path}/visual_image.jpg", vis_img)

        return mask_img, vis_img

    @staticmethod
    def mask_to_original(mask, pad, input_size, original_size, threshold=0.5):
        """
        将模型输出的掩码（尺寸 input_size x input_size）转换为原图尺寸的二值掩码。
        :param mask: 二维 (input_size, input_size) 或三维 (1, input_size, input_size) 掩码，值域 [0,1]
        :param pad: (dw, dh) 填充量（左右、上下各一半）
        :param input_size: 模型输入尺寸（如 640）
        :param original_size: (original_h, original_w)
        :param threshold: 二值化阈值，默认 0.5
        :return: 原图尺寸的二值掩码 (uint8, 0或255)
        """
        if mask.ndim == 3:
            mask = mask[0]  # 取第一个实例
        dw, dh = pad
        left = int(dw)
        right = int(input_size - dw)
        top = int(dh)
        bottom = int(input_size - dh)

        mask_cropped = mask[top:bottom, left:right]
        mask_resized = cv2.resize(mask_cropped, (original_size[1], original_size[0]),
                                  interpolation=cv2.INTER_LINEAR)
        return np.where(mask_resized > threshold, 255, 0).astype(np.uint8)