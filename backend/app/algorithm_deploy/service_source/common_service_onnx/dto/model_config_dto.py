import json
from typing import Optional
from dto.inferencer_config_dto import InferencerConfigDTO


class ModelConfigDTO:

    name = str
    tag = str
    path = str
    sessions = int

    relative_path = str

    inferencer_id = str
    inferencer = InferencerConfigDTO

    conf_threshold = float
    iou_threshold = float

    def __init__(self, name, tag, path, sessions, inferencer_id, conf_threshold, iou_threshold, relative_path, _onnx_base_dir=None, **extra_attrs):
        self.name = name
        self.tag = tag
        self.path = path
        self.sessions = sessions
        self.inferencer_id = inferencer_id
        self.inferencer = None
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.relative_path = relative_path
        self._onnx_base_dir = _onnx_base_dir or ("./" + relative_path.replace(".", "/"))
        for key, value in extra_attrs.items():
            setattr(self, key, value)

    @classmethod
    def from_json(cls, json_str):
        """
        从JSON字符串创建实例列表（旧版兼容格式）

        Args:
            json_str (str): JSON字符串

        Returns:
            tuple: (models_list, inferencer_configs_dict)
        """
        try:
            data = json.loads(json_str)

            if not isinstance(data, list):
                raise ValueError("JSON必须是数组格式")

            inferencer_configs = {}
            models = []

            for item in data:
                inferencer_id = item.get("inferencer_id", item["tag"] + "_inferencer")
                if inferencer_id not in inferencer_configs:
                    inferencer_configs[inferencer_id] = InferencerConfigDTO(
                        id=inferencer_id,
                        depend=item.get("depend", None),
                        inference_file=item["inference_file"],
                        inference_class=item["inference_class"],
                        response_file=item["response_file"],
                        response_class=item["response_class"]
                    )
                models.append(cls(
                    name=item["name"],
                    tag=item["tag"],
                    path=item["path"],
                    sessions=item.get("sessions", item.get("pool_size", 1)),
                    inferencer_id=inferencer_id,
                    conf_threshold=item.get("conf_threshold", 0.9),
                    iou_threshold=item.get("iou_threshold", 0.7),
                    relative_path=item.get("relative_path", ".")
                ))

            return models, inferencer_configs

        except json.JSONDecodeError as e:
            raise ValueError(f"JSON格式错误: {str(e)}")
        except KeyError as e:
            raise ValueError(f"缺少必要字段: {str(e)}")
        except Exception as e:
            raise ValueError(f"解析异常: {str(e)}")

    def __str__(self):
        inferencer_str = str(self.inferencer) if self.inferencer else self.inferencer_id
        return f"name={self.name}, tag={self.tag}, inferencer_id={self.inferencer_id}, inferencer={inferencer_str}, path={self.path}, sessions={self.sessions}, conf_threshold={self.conf_threshold}, iou_threshold={self.iou_threshold}, onnx_base_dir={self._onnx_base_dir}"

    @classmethod
    def from_pipeline_json(cls, json_str, package_path, onnx_base_dir):
        """
        从 models/<subdir>/pipeline.json 创建实例列表。

        Returns:
            tuple: (models_list, inferencer_configs_dict)
        """
        try:
            data = json.loads(json_str)

            inferencer_configs = {}
            models = []

            if isinstance(data, dict) and "inferencers" in data:
                inference_name = data.get("inference", "") or data.get("inference_pipeline", "")
                for inferencer in data["inferencers"]:
                    inferencer_id = inferencer.get("id", "")
                    inferencer_depend = inferencer.get("depend", None)
                    inferencer_config = InferencerConfigDTO(
                        id=inferencer_id,
                        depend=inferencer_depend,
                        inference_file=inferencer["inference_file"],
                        inference_class=inferencer["inference_class"],
                        response_file=inferencer["response_file"],
                        response_class=inferencer["response_class"],
                        model_tags=[m["tag"] for m in inferencer.get("models", [])]
                    )
                    inferencer_configs[inferencer_id] = inferencer_config
                    for model_item in inferencer.get("models", []):
                        models.append(cls(
                            name=model_item.get("name", inference_name),
                            tag=model_item["tag"],
                            path=model_item.get("path", ""),
                            sessions=model_item.get("sessions", model_item.get("pool_size", 1)),
                            inferencer_id=inferencer_id,
                            conf_threshold=model_item.get("conf_threshold", 0.9),
                            iou_threshold=model_item.get("iou_threshold", 0.7),
                            relative_path=package_path,
                            _onnx_base_dir=onnx_base_dir,
                            om_path=model_item.get("om_path"),
                            device_id=model_item.get("device_id"),
                            enable_frame_diff=model_item.get("enable_frame_diff", False),
                            frame_diff_threshold=model_item.get("frame_diff_threshold", 15),
                            frame_diff_small_threshold=model_item.get("frame_diff_small_threshold"),
                            areas=model_item.get("areas"),
                            threshold=model_item.get("threshold"),
                            length=model_item.get("length"),
                            ratio=model_item.get("ratio"),
                            new_shape=model_item.get("new_shape"),
                            use_ankle_detection=model_item.get("use_ankle_detection"),# 关节点开关
                            left_ankle_idx=model_item.get("left_ankle_idx"),
                            right_ankle_idx=model_item.get("right_ankle_idx"),
                            ankle_conf_threshold=model_item.get("ankle_conf_threshold"),
                            classes=model_item.get("classes"),
                            num_classes=model_item.get("num_classes"),
                            filter_size=model_item.get("filter_size"),
                            filter_iou=model_item.get("filter_iou"),
                            filter_iou_reverse=model_item.get("filter_iou_reverse"),
                            do_dedup=model_item.get("do_dedup"),
                            dedup_template_thres=model_item.get("dedup_template_thres"),
                            dedup_iou_thres=model_item.get("dedup_iou_thres"),
                            dedup_freq=model_item.get("dedup_freq"),
                            ocr_roi_expansion=model_item.get("ocr_roi_expansion"),
                            ocr_cls_path=model_item.get("ocr_cls_path"),
                            ocr_det_path=model_item.get("ocr_det_path"),
                            ocr_rec_path=model_item.get("ocr_rec_path"),
                            decimal_places=model_item.get("decimal_places", 1),
                            workwear_definition=model_item.get("workwear_definition")
                        ))
                return models, inferencer_configs

            elif isinstance(data, dict) and "models" in data:
                inference_name = data.get("inference", "")
                inferencer_configs = {}
                for item in data["models"]:
                    inferencer_id = item.get("inferencer_id", item["tag"] + "_inferencer")
                    if inferencer_id not in inferencer_configs:
                        inferencer_configs[inferencer_id] = InferencerConfigDTO(
                            id=inferencer_id,
                            depend=item.get("depend", None),
                            inference_file=item["inference_file"],
                            inference_class=item["inference_class"],
                            response_file=item["response_file"],
                            response_class=item["response_class"]
                        )
                    models.append(cls(
                        name=item.get("name", inference_name),
                        tag=item["tag"],
                        path=item.get("path", ""),
                        sessions=item.get("sessions", item.get("pool_size", 1)),
                        inferencer_id=item.get("inferencer_id", item["tag"] + "_inferencer"),
                        conf_threshold=item.get("conf_threshold", 0.9),
                        iou_threshold=item.get("iou_threshold", 0.7),
                        relative_path=package_path,
                        _onnx_base_dir=onnx_base_dir,
                        om_path=item.get("om_path"),
                        device_id=item.get("device_id"),
                        enable_frame_diff=item.get("enable_frame_diff", False),
                        frame_diff_threshold=item.get("frame_diff_threshold", 15),
                        areas=item.get("areas")
                    ))
                return models, inferencer_configs

            elif isinstance(data, list):
                inferencer_configs = {}
                for item in data:
                    inferencer_id = item.get("inferencer_id", item["tag"] + "_inferencer")
                    if inferencer_id not in inferencer_configs:
                        inferencer_configs[inferencer_id] = InferencerConfigDTO(
                            id=inferencer_id,
                            depend=item.get("depend", None),
                            inference_file=item["inference_file"],
                            inference_class=item["inference_class"],
                            response_file=item["response_file"],
                            response_class=item["response_class"]
                        )
                    models.append(cls(
                        name=item.get("name", ""),
                        tag=item["tag"],
                        path=item.get("path", ""),
                        sessions=item.get("sessions", item.get("pool_size", 1)),
                        inferencer_id=item.get("inferencer_id", item["tag"] + "_inferencer"),
                        conf_threshold=item.get("conf_threshold", 0.9),
                        iou_threshold=item.get("iou_threshold", 0.7),
                        relative_path=package_path,
                        _onnx_base_dir=onnx_base_dir,
                        om_path=item.get("om_path"),
                        device_id=item.get("device_id"),
                        enable_frame_diff=item.get("enable_frame_diff", False),
                        frame_diff_threshold=item.get("frame_diff_threshold", 15),
                        areas=item.get("areas")
                    ))
                return models, inferencer_configs

            else:
                raise ValueError("pipeline.json 必须是包含 inferencers/models 的对象，或数组格式")

        except json.JSONDecodeError as e:
            raise ValueError(f"JSON格式错误: {str(e)}")
        except KeyError as e:
            raise ValueError(f"缺少必要字段: {str(e)}")
        except Exception as e:
            raise ValueError(f"解析异常: {str(e)}")
