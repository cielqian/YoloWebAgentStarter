from typing import Callable, Optional

import json
import os
from dto.model_config_dto import ModelConfigDTO
from dto.inferencer_config_dto import InferencerConfigDTO
from core.abstract_inference import AbstractModelInferencer
from core.abstract_response import AbstractResponseBuilder
from core.inference_pool import inference_pool_manager
from utils.logger_utils import LoggerUtils

# 设置日志
logger = LoggerUtils.get_logger(__name__)

class ModelFactory:
    device_type: str
    device_cores: int

    def __init__(self):
        self.model_configs = {}
        self.inferencer_configs = {}  # inferencer_id -> InferencerConfigDTO
        self.inferencer_map = {}      # inferencer_id -> [model_tags]
        self.pipeline_map = {}        # inference_pipeline -> [model_tags]
        self.type_map = {}            # typeList code -> inference_pipeline
        self.device_type = "CPU"
        self.device_cores = 1

    def _scan_pipeline_dirs(self) -> tuple:
        """扫描 models/ 子目录中的 pipeline.json，返回 (models, inferencer_configs)"""
        models_dir = os.path.join(os.getcwd(), 'models')
        if not os.path.isdir(models_dir):
            logger.error(f"模型目录不存在: {models_dir}")
            return [], {}

        all_models = []
        all_inferencer_configs = {}
        seen_tags = set()

        for dirname in sorted(os.listdir(models_dir)):
            subdir = os.path.join(models_dir, dirname)
            if not os.path.isdir(subdir):
                continue

            pipeline_path = os.path.join(subdir, 'pipeline.json')
            if not os.path.isfile(pipeline_path):
                continue

            package_path = f"models.{dirname}"
            onnx_base_dir = os.path.join('.', 'models', dirname)

            try:
                with open(pipeline_path, 'r', encoding='utf-8') as f:
                    json_str = f.read()
                models, inferencer_configs = ModelConfigDTO.from_pipeline_json(
                    json_str,
                    package_path=package_path,
                    onnx_base_dir=onnx_base_dir
                )

                # 为纯代码 inferencer（无 ONNX 模型）创建虚拟模型条目，确保 pipeline 映射能发现它们
                for ic_id, ic in inferencer_configs.items():
                    if not ic.model_tags:
                        virtual_tag = f"_virtual_{ic_id}"
                        if not any(m.tag == virtual_tag for m in models):
                            models.append(ModelConfigDTO(
                                name=ic_id,
                                tag=virtual_tag,
                                path="",
                                sessions=1,
                                inferencer_id=ic_id,
                                conf_threshold=0.0,
                                iou_threshold=0.0,
                                relative_path=package_path,
                                _onnx_base_dir=onnx_base_dir
                            ))

                # 提取 inference_pipeline 名称，记录 pipeline_map
                pipeline_data = json.loads(json_str)
                pipeline_name = pipeline_data.get("inference_pipeline", pipeline_data.get("inference", ""))
                if pipeline_name:
                    pipeline_tags = [m.tag for m in models]
                    self.pipeline_map[pipeline_name] = pipeline_tags
                    logger.info(f"pipeline '{pipeline_name}' 包含模型: {pipeline_tags}")

                logger.info(f"从 {pipeline_path} 加载 {len(models)} 个模型, {len(inferencer_configs)} 个inferencer (包路径: {package_path})")
                for m in models:
                    if m.tag in seen_tags:
                        logger.warning(f"模型 tag '{m.tag}' 重复，后者将覆盖前者")
                    seen_tags.add(m.tag)
                all_models.extend(models)
                for ic_id, ic in inferencer_configs.items():
                    if ic_id in all_inferencer_configs:
                        logger.warning(f"inferencer '{ic_id}' 重复，后者将覆盖前者")
                    ic.source_dir = dirname
                    all_inferencer_configs[ic_id] = ic
            except Exception as e:
                logger.error(f"加载 {pipeline_path} 失败: {str(e)}")

        return all_models, all_inferencer_configs

    def _resolve_bare_module(self, ic_id: str, bare_name: str, prefer_dir: str = None) -> str:
        """当裸模块名无法通过 model relative_path 补全时，自动扫描 models/*/ 目录查找匹配的 .py 文件"""
        models_dir = os.path.join(os.getcwd(), 'models')
        if not os.path.isdir(models_dir):
            return bare_name

        found = []
        for dirname in sorted(os.listdir(models_dir)):
            subdir = os.path.join(models_dir, dirname)
            if not os.path.isdir(subdir):
                continue
            if os.path.isfile(os.path.join(subdir, f"{bare_name}.py")):
                found.append(dirname)

        if len(found) == 1:
            full_path = f"models.{found[0]}.{bare_name}"
            logger.info(f"inferencer {ic_id} 自动匹配到模块路径: {full_path}")
            return full_path
        elif len(found) > 1:
            if prefer_dir and prefer_dir in found:
                full_path = f"models.{prefer_dir}.{bare_name}"
                logger.info(f"inferencer {ic_id} 模块 {bare_name} 在多个目录下存在歧义 {found}，优先取同目录: {full_path}")
                return full_path
            logger.error(f"inferencer {ic_id} 模块 {bare_name} 在多个目录下存在歧义: {found}")
        else:
            logger.error(f"inferencer {ic_id} 模块 {bare_name} 未在 models/*/ 下找到对应 .py 文件")
        return bare_name

    def check(self) -> bool:
        """
        检查模型配置中的模块和类是否存在，并检查类是否从AbstractInferencer继承

        Returns:
            bool: 如果所有模块和类都存在且类正确继承返回 True，否则返回 False
        """
        try:
            # 两级优先级：1. MODELS 环境变量 → 2. 目录扫描（pipeline.json）
            models_source = os.environ.get('MODELS')
            if models_source:
                logger.info("使用 MODELS 环境变量覆盖模型配置")
                models, inferencer_configs = ModelConfigDTO.from_json(models_source)
            else:
                models, inferencer_configs = self._scan_pipeline_dirs()
                if not models:
                    logger.error("未找到模型配置：无 MODELS 环境变量、无 pipeline.json")
                    return False

            logger.info(f"共加载 {len(models)} 个模型配置, {len(inferencer_configs)} 个 inferencer 配置")

            # 注册 inferencer configs
            self.inferencer_configs = inferencer_configs

            # 动态导入 inferencer 的 inference 和 response 类
            for ic_id, ic in self.inferencer_configs.items():
                ic_inference_file = ic.inference_file
                if '.' not in ic_inference_file:
                    # 裸文件名，需要通过所属 model 的 relative_path 补全
                    for m in models:
                        if m.inferencer_id == ic_id:
                            ic_inference_file = m.relative_path + "." + ic_inference_file
                            break
                    if '.' not in ic_inference_file:
                        # models 数组为空或无匹配，自动扫描 models/*/ 目录查找
                        ic_inference_file = self._resolve_bare_module(ic_id, ic_inference_file, ic.source_dir)

                ic_response_file = ic.response_file
                if '.' not in ic_response_file:
                    for m in models:
                        if m.inferencer_id == ic_id:
                            ic_response_file = m.relative_path + "." + ic_response_file
                            break
                    if '.' not in ic_response_file:
                        ic_response_file = self._resolve_bare_module(ic_id, ic_response_file, ic.source_dir)

                # 导入推理类
                try:
                    module = __import__(ic_inference_file, fromlist=[ic.inference_class])
                    if not hasattr(module, ic.inference_class):
                        logger.error(f"inferencer {ic_id} 推理类不存在: {ic.inference_class}")
                        continue
                    cls = getattr(module, ic.inference_class)
                    if not issubclass(cls, AbstractModelInferencer):
                        logger.error(f"inferencer {ic_id} 推理类未继承 AbstractModelInferencer: {ic.inference_class}")
                        continue
                    ic.inference_class_type = cls
                    ic.inference_file = ic_inference_file
                except ImportError as e:
                    logger.error(f"inferencer {ic_id} 推理模块加载异常: {ic.inference_file}, 错误详情: {e}")
                    continue

                # 导入响应类
                try:
                    module = __import__(ic_response_file, fromlist=[ic.response_class])
                    if not hasattr(module, ic.response_class):
                        logger.error(f"inferencer {ic_id} 响应类不存在: {ic.response_class}")
                        continue
                    cls = getattr(module, ic.response_class)
                    if not issubclass(cls, AbstractResponseBuilder):
                        logger.error(f"inferencer {ic_id} 响应类未继承 AbstractResponseBuilder: {ic.response_class}")
                        continue
                    ic.response_class_type = cls
                    ic.response_file = ic_response_file
                except ImportError as e:
                    logger.error(f"inferencer {ic_id} 响应模块加载异常: {ic.response_file}, 错误详情: {e}")
                    continue

                logger.info(f"inferencer {ic_id} 注册成功: {ic}")

            # 检查所有模型配置，绑定 inferencer，注册到 model_configs
            for model in models:
                ic = self.inferencer_configs.get(model.inferencer_id)
                if ic:
                    model.inferencer = ic
                else:
                    logger.error(f"模型 {model.tag} 的 inferencer_id '{model.inferencer_id}' 未找到对应 inferencer 配置")

                if model.path:
                    onnx_in_inference = os.path.join(model._onnx_base_dir, model.path)
                    onnx_in_common = os.path.join('.', 'models', 'common', model.path)
                    if os.path.isfile(onnx_in_inference):
                        model.path = onnx_in_inference
                    elif os.path.isfile(onnx_in_common):
                        model.path = onnx_in_common
                    else:
                        model.path = onnx_in_inference

                om_path = getattr(model, 'om_path', None)
                if om_path:
                    om_in_inference = os.path.join(model._onnx_base_dir, om_path)
                    om_in_common = os.path.join('.', 'models', 'common', om_path)
                    if os.path.isfile(om_in_inference):
                        model.om_path = om_in_inference
                    elif os.path.isfile(om_in_common):
                        model.om_path = om_in_common
                    else:
                        model.om_path = om_in_inference

                self.model_configs[model.tag] = model
                # 记录 inferencer_id 到 model tag 的映射
                self.inferencer_map.setdefault(model.inferencer_id, []).append(model.tag)
                logger.info(f"模型 {model.tag} 注册成功, inferencer: {model.inferencer_id}")

            # 加载 type_mapping 配置
            self.load_type_mapping('./inferencer_mapping.json')

            return True

        except Exception as e:
            logger.error(f"Exception occurred during check: {str(e)}")
            return False

    def warmup(self, device_type: str, device_cores: int) -> bool:
        """预热模型"""

        self.device_type = device_type
        self.device_cores = device_cores

        inference_pool_manager.device_type = device_type
        inference_pool_manager.device_cores = device_cores
        inference_pool_manager._init_gpu_counts()

        for model_config in self.model_configs.values():
            if not model_config.path:
                # 虚拟模型（纯代码 inferencer），跳过 session 注册
                continue
            try:
                inference_pool_manager.register_model(model_config)
            except Exception as e:
                logger.error(f"Exception occurred during warmup: {str(e)}")

        # 构建 depend_map 传递给 inference_pool_manager，用于 idle monitor 依赖感知释放
        depend_map = {}
        for model_config in self.model_configs.values():
            if model_config.inferencer and model_config.inferencer.depend:
                depend_tags = self.inferencer_map.get(model_config.inferencer.depend, [])
                depend_map[model_config.tag] = depend_tags
        inference_pool_manager.set_depend_map(depend_map)
        logger.info(f"模型依赖关系映射: {depend_map}")

        return True

    def get_model(self, model_tag: str) -> Optional[ModelConfigDTO]:
        return self.model_configs.get(model_tag)

    def get_inferencer(self, inferencer_id: str) -> Optional[InferencerConfigDTO]:
        return self.inferencer_configs.get(inferencer_id)

    def get_models_by_inferencer(self, inferencer_id: str) -> list:
        """根据 inferencer_id 获取关联的所有 model tag"""
        return self.inferencer_map.get(inferencer_id, [])

    def load_type_mapping(self, path: str):
        """加载 typeList 类型码到 inference_pipeline 的映射配置"""
        if not os.path.isfile(path):
            logger.warning(f"type_mapping 配置文件不存在: {path}")
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                self.type_map = json.loads(f.read())
            logger.info(f"加载 type_mapping 配置成功，共 {len(self.type_map)} 条映射: {self.type_map}")
        except Exception as e:
            logger.error(f"加载 type_mapping 配置失败: {str(e)}")

    def get_pipeline_by_type(self, type_code: str) -> Optional[str]:
        """根据 typeList 类型码获取对应的 inference_pipeline 名称"""
        return self.type_map.get(type_code)

    def get_models_by_pipeline(self, pipeline_name: str) -> list:
        """根据 inference_pipeline 名称获取关联的所有 ModelConfigDTO（递归解析完整依赖链）"""
        tags = self.pipeline_map.get(pipeline_name, [])
        result = []
        seen_tags = set()
        visited_ic = set()

        def _collect_by_inferencer(inferencer_id):
            """递归收集 inferencer 及其所有依赖链中的模型（依赖优先）"""
            if inferencer_id in visited_ic:
                return
            visited_ic.add(inferencer_id)

            ic = self.inferencer_configs.get(inferencer_id)
            if ic and ic.depend:
                _collect_by_inferencer(ic.depend)

            for model_tag in self.inferencer_map.get(inferencer_id, []):
                if model_tag not in seen_tags:
                    seen_tags.add(model_tag)
                    model_config = self.model_configs.get(model_tag)
                    if model_config:
                        result.append(model_config)

        for tag in tags:
            config = self.model_configs.get(tag)
            if config and config.inferencer:
                _collect_by_inferencer(config.inferencer.id)
                if tag not in seen_tags:
                    seen_tags.add(tag)
                    result.append(config)

        return result