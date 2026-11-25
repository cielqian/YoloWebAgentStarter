from datetime import datetime
from dataclasses import asdict
import json
import traceback
import asyncio
import os
import platform
import sys
import threading
import time

import cv2

from utils.logger_utils import LoggerUtils
from utils.callback_client import send_callback
from utils.gc_utils import init_gc_policy

from concurrent.futures import ThreadPoolExecutor
from aiohttp import web

from core.inference_pool import inference_pool_manager
from utils.http_req_validator import HttpReqParamValidator
from utils.sgcc_req_validator import SgccReqParamValidator
from utils.ftp_client import FTPClient
from utils.device_utils import DeviceUtils
from utils.frame_diff_filter import FrameDiffFilter
from utils.db_utils import ScaleData, get_all_scale_data, get_scale_data, init_scale_db, save_or_update_data

from dto.http_req_dto import HttpReqBodyDTO
from dto.sgcc_req_dto import SgccReqBodyDTO
from dto.sgcc_res_dto import SgccResBodyDTO, SgccObjectResultDTO, SgccResultItemDTO
from dto.inference_context import InferenceContext
from core.model_factory import ModelFactory
from utils.fingerprint_utils import find_best_match, decode_fingerprint_code, FingerprintConfig

logger = LoggerUtils.get_logger(__name__)
init_scale_db()
model_factory = ModelFactory()

SERVER_PORT = int(os.environ.get('SERVER_PORT', 20012))
CONCURRENT_REQUESTS = int(os.environ.get('CONCURRENT_REQUESTS', 16))
# 各环节线程池可独立调整(未设置新变量时向后兼容 WORKER_POOL_SIZE)。
# 注意:Python 工作线程总数接近/超过 CPU 核数时,线程间 GIL 竞争会显著拖慢
# asyncio 主线程(收请求/回 ack 都在主线程上),现场调优时优先保证
# 线程总数 <= CPU 核数,而不是一味调大
PREPROCESS_POOL_SIZE = int(os.environ.get('PREPROCESS_POOL_SIZE') or os.environ.get('WORKER_POOL_SIZE', 16))
POSTPROCESS_POOL_SIZE = int(os.environ.get('POSTPROCESS_POOL_SIZE') or os.environ.get('WORKER_POOL_SIZE', 16))
# OpenCV 默认按 CPU 核数开内部线程池,几十路并发图片处理时进程线程数和
# 上下文切换暴涨(现场实测约 270 线程)。=1 时每个 cv2 调用在调用线程内
# 串行执行,并行度由工作线程池提供;设 0 可恢复 OpenCV 默认行为
CV_NUM_THREADS = int(os.environ.get('CV_NUM_THREADS', 1))
# 回调 HTTP 超时(连接/读取,秒),防止 IPP 无响应时长期占用工作线程
CALLBACK_TIMEOUT_SECONDS = int(os.environ.get('CALLBACK_TIMEOUT_SECONDS', 10))
# 循环引用后台回收间隔(秒),<=0 时保持 Python 默认 GC 行为
GC_INTERVAL_SECONDS = int(os.environ.get('GC_INTERVAL_SECONDS', 60))
FTP_MAX_CONNECTIONS = int(os.environ.get('FTP_MAX_CONNECTIONS', 24))
FTP_MIN_CONNECTIONS = int(os.environ.get('FTP_MIN_CONNECTIONS', 4))

HTTP_REQUEST_THREAD_POOL = ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS)
BATCH_PREPROCESS_THREAD_POOL = ThreadPoolExecutor(max_workers=PREPROCESS_POOL_SIZE)
BATCH_POSTPROCESS_THREAD_POOL = ThreadPoolExecutor(max_workers=POSTPROCESS_POOL_SIZE)
INFERENCE_SERVICE_THREAD_POOL = inference_pool_manager

ftp_client = FTPClient(max_connections=FTP_MAX_CONNECTIONS, min_connections=FTP_MIN_CONNECTIONS, use_ftps=False)

# /debug 接口用: 进程启动时间与启动时探测的设备信息
_PROCESS_START = time.time()
RUNTIME_DEVICE_INFO = {}

def json_response(status=200, message=None, data=[], request_id=None):
    body = {
        "code": status,
        "message": message,
        "data": data,
        "time": int(datetime.now().timestamp())
    }
    if request_id is not None:
        body["request_id"] = request_id
        body["requestId"] = request_id
    return web.json_response(body, status=status)


def _release_ctx_image_data(ctxs):
    """清空推理上下文中的图片字节/解码数组引用,让大块内存立即回到可用状态。

    图片 bytes/numpy 数组没有循环引用,引用计数在置 None 后立即释放;
    这里刻意不调用 gc.collect()——数 GB 堆上的一次全量 GC 会独占 GIL
    数百毫秒,是事件循环延迟的主要来源之一。循环引用由 utils.gc_utils
    的低频后台 GC 兜底回收。"""
    for ctx in ctxs:
        ctx.base64_image = None
        ctx.bytes_image = None
        ctx.base_image_bytes = None
        for store in (ctx.pre_procceed_data, ctx.core_procceed_data, ctx.post_procceed_data):
            for key in list(store.keys()):
                store[key] = None


def _active_ctxs(ctxs, model_tag: str = None):
    if model_tag is None:
        return [ctx for ctx in ctxs if not getattr(ctx, "skip_inference", False)]
    return [ctx for ctx in ctxs if not getattr(ctx, f"skip_inference_{model_tag}", False)]


def _run_frame_diff_filter(ctxs, model_tag: str, model_config, req_config):
    """统一帧差过滤入口。若当前帧与同 object_id 上一帧变化不明显，则标记跳过推理。"""
    if not getattr(model_config, "enable_frame_diff", False):
        for ctx in ctxs:
            setattr(ctx, f"skip_inference_{model_tag}", False)
            ctx.skip_inference = False
        return

    threshold = getattr(model_config, "frame_diff_threshold", 15)
    # small_threshold = getattr(model_config, "frame_diff_small_threshold", threshold)
    # if req_config and getattr(req_config, "extra", None):
    #     threshold = req_config.extra.get("diff_threshold", threshold)
    if threshold is None:
        threshold = 15
    small_threshold = getattr(model_config, "frame_diff_small_threshold", None)
    if small_threshold is None:
        small_threshold = 4
    if req_config and getattr(req_config, "extra", None):
        req_threshold = req_config.extra.get("diff_threshold", None)
        if req_threshold is not None:
            threshold = req_threshold
            small_threshold = req_threshold

    for ctx in ctxs:
        object_id = getattr(ctx, "object_id", None)
        if not object_id:
            setattr(ctx, f"skip_inference_{model_tag}", False)
            ctx.skip_inference = False
            continue

        img_bgr = ctx.pre_procceed_data.get(f"{model_tag}_img")
        if img_bgr is None:
            setattr(ctx, f"skip_inference_{model_tag}", False)
            ctx.skip_inference = False
            continue

        img_h, img_w = img_bgr.shape[:2]
        actual_threshold = small_threshold if max(img_h, img_w) > 1920 else threshold
        logger.debug(
            f"帧差过滤阈值: model_tag={model_tag}, object_id={object_id}, "
            f"image_shape=({img_h}, {img_w}), threshold={actual_threshold}"
        )

        should_skip = FrameDiffFilter.check_and_update(
            object_id=object_id,
            img_bgr=img_bgr,
            threshold=actual_threshold,
        )
        setattr(ctx, f"skip_inference_{model_tag}", should_skip)
        ctx.skip_inference = should_skip
        if should_skip:
            ctx.core_procceed_data.pop(f"{model_tag}_raw_output", None)


def validate_and_decode_base64(image_base64: str) -> str:
    if not image_base64:
        raise ValueError("Base64 数据不能为空")
    image_base64 = image_base64.replace('-', '+').replace('_', '/')
    padding_needed = 4 - len(image_base64) % 4
    if padding_needed and padding_needed < 4:
        image_base64 += '=' * padding_needed
    import re
    base64_pattern = re.compile(r'^[A-Za-z0-9+/]+={0,2}$')
    if not base64_pattern.match(image_base64):
        raise ValueError("无效的 base64 编码格式")
    return image_base64


def _build_inferencers_to_run(model_configs_list, extra_args=None):
    """从 model configs 列表构建按 inferencer 分组的执行计划"""
    inferencers_to_run = {}  # inferencer_id -> {inferencer_config, inference_handler, model_configs}
    for model_config in model_configs_list:
        ic = model_config.inferencer
        if ic.id not in inferencers_to_run:
            inferencers_to_run[ic.id] = {
                "inferencer_config": ic,
                "inference_handler": ic.inference_class_type(),
                "model_configs": {},
                "params": {}
            }
        inferencers_to_run[ic.id]["model_configs"][model_config.tag] = model_config
        # 查找参数
        if extra_args:
            for ea in extra_args:
                if ea.model == model_config.tag:
                    inferencers_to_run[ic.id]["params"][model_config.tag] = ea.param
                    break
    return inferencers_to_run


def _order_inferencers(inferencers_to_run, model_factory):
    """按 depend 排序 inferencer，依赖优先"""
    ordered_ic_ids = []
    for ic_id, item in inferencers_to_run.items():
        ic = item["inferencer_config"]
        if ic.depend:
            # depend 是另一个 inferencer_id，查找其关联的 model tags
            depend_ic_id = ic.depend
            if depend_ic_id in inferencers_to_run and depend_ic_id not in ordered_ic_ids:
                ordered_ic_ids.append(depend_ic_id)
        ordered_ic_ids.append(ic_id)
    # 去重保留顺序
    seen = set()
    ordered_ic_ids = [ic_id for ic_id in ordered_ic_ids if not (ic_id in seen or seen.add(ic_id))]
    return ordered_ic_ids


def _run_inferencers(ordered_ic_ids, inferencers_to_run, inference_ctxs, extra_args=None):
    """依次执行每个 inferencer 的 preprocess/coreprocess/postprocess，返回各环节耗时明细"""
    timings = {}

    for ic_id in ordered_ic_ids:
        item = inferencers_to_run[ic_id]
        inference_handler = item["inference_handler"]
        model_configs = item["model_configs"]
        params = item.get("params", {})

        # 构建 req_configs dict
        req_configs = {}
        for tag, mc in model_configs.items():
            req_configs[tag] = inference_handler.getconfig(mc, params.get(tag))

        # 预处理
        t_pre = time.time()
        try:
            list(BATCH_PREPROCESS_THREAD_POOL.map(
                lambda ctx: inference_handler.preprocess(ctx, model_configs, req_configs),
                inference_ctxs
            ))
        except Exception as e:
            logger.error(f"inferencer {ic_id} 预处理异常: {str(e)}")
            traceback.print_exc()
            continue
        timings[f"{ic_id}_preprocess"] = time.time() - t_pre

        # 推理（共享线程池执行，session 通过 session_context 获取）
        t_infer = time.time()
        try:
            for model_tag, model_config in model_configs.items():
                _run_frame_diff_filter(inference_ctxs, model_tag, model_config, req_configs.get(model_tag))

            primary_tag = list(model_configs.keys())[0]
            active_ctxs = _active_ctxs(inference_ctxs, primary_tag)
            if active_ctxs:
                if hasattr(inference_handler, "batch_coreprocess"):
                    inference_handler.batch_coreprocess(active_ctxs, model_configs, req_configs)
                else:
                    INFERENCE_SERVICE_THREAD_POOL.submit_batch(
                        lambda ctx: inference_handler.coreprocess(ctx, model_configs, req_configs),
                        active_ctxs
                    )
            else:
                logger.info(f"inferencer {ic_id} 所有图片被帧差过滤跳过推理")
        except Exception as e:
            logger.error(f"inferencer {ic_id} 推理异常: {str(e)}")
            logger.error(traceback.format_exc())
            continue
        timings[f"{ic_id}_coreprocess"] = time.time() - t_infer

        # 后处理
        t_post = time.time()
        try:
            if hasattr(inference_handler, "batch_postprocess"):
                inference_handler.batch_postprocess(inference_ctxs, model_configs, req_configs)
            else:
                list(BATCH_POSTPROCESS_THREAD_POOL.map(
                    lambda ctx: inference_handler.postprocess(ctx, model_configs, req_configs),
                    inference_ctxs
                ))
        except Exception as e:
            logger.error(f"inferencer {ic_id} 后处理异常: {str(e)}")
            logger.error(traceback.format_exc())
            continue
        timings[f"{ic_id}_postprocess"] = time.time() - t_post

    return timings


def _log_timings(request_id, download_cost, route_cost, timings, download_wait=0.0):
    """汇总记录一条耗时日志，含各环节耗时和占比"""
    total = download_wait + download_cost + route_cost + sum(timings.values())
    if total == 0:
        return
    parts = [
        f"下载等待 {download_wait:.3f}s({download_wait/total*100:.1f}%)",
        f"下载 {download_cost:.3f}s({download_cost/total*100:.1f}%)",
        f"路由 {route_cost:.3f}s({route_cost/total*100:.1f}%)",
    ]
    for key, cost in timings.items():
        parts.append(f"{key} {cost:.3f}s({cost/total*100:.1f}%)")
    logger.info(f"request_id {request_id}, 总耗时 {total:.3f}s | " + " | ".join(parts))


async def std_analyze_accepter(request):
    received_at = time.time()
    try:
        try:
            req_body = await request.json()
        except json.JSONDecodeError:
            return json_response(400, "无效的 json 数据")
        try:
            req_body_dto = HttpReqParamValidator().validate(req_body)
            logger.info(
                f"request_id: {req_body_dto.request_id}, remote client ip: {request.remote}, 请求参数 task_tag: {req_body_dto.task_tag}, extra_args: {req_body_dto.extra_args}")
        except ValueError as e:
            logger.error(f"请求数据验证失败：{str(e)}")
            return json_response(400, str(e))

        loop = asyncio.get_running_loop()
        result, request_id = await loop.run_in_executor(
            HTTP_REQUEST_THREAD_POOL,
            std_analyze_handler,
            req_body_dto,
            received_at
        )
        return json_response(200, "成功", result, request_id=request_id)
    except ValueError as e:
        logger.error(f"请求处理失败：{str(e)}")
        return json_response(500, str(e))
    except Exception as e:
        logger.error(f"处理请求时发生错误：{str(e)}")
        logger.error(traceback.format_exc())
        return json_response(500, f"{str(e)}")


def std_analyze_handler(req_body_dto: HttpReqBodyDTO, received_at: float = None):
    request_id = req_body_dto.request_id

    # 1. 为每张图片创建推理上下文
    log_download_time_start = time.time()
    download_wait = (log_download_time_start - received_at) if received_at is not None else 0.0
    inference_ctxs = []
    image_type = req_body_dto.image_type
    for idx, image_data in enumerate(req_body_dto.images, start=1):
        ctx = InferenceContext()
        ctx.image_id = f"img{idx}"
        if image_type == "base64":
            ctx.base64_image = image_data
        elif image_type == "path":
            with ftp_client.connection_context() as ftp_conn:
                img_bytes = ftp_conn.download(image_data)
                ctx.bytes_image = img_bytes
        else:
            raise ValueError(f"不支持的 image_type: {image_type}")
        inference_ctxs.append(ctx)
    log_download_time_cost = time.time() - log_download_time_start
    logger.info(f"request_id {request_id}, 图片数量 {len(req_body_dto.images)}，下载等待: {download_wait:.4f}s, 下载耗时: {log_download_time_cost:.4f}s")

    # 2. 从 task_tag 映射到 pipeline，获取所有模型配置，按 inferencer 分组
    log_model_order_time_start = time.time()
    pipeline_name = model_factory.get_pipeline_by_type(req_body_dto.task_tag)
    if not pipeline_name:
        logger.warning(f"request_id {request_id}, task_tag '{req_body_dto.task_tag}' 未找到对应的 inference_pipeline 映射")
        raise ValueError(f"调用的算法不存在: task_tag '{req_body_dto.task_tag}'")
    logger.info(f"request_id {request_id}, task_tag '{req_body_dto.task_tag}' 映射到 pipeline '{pipeline_name}'")

    inferencers_to_run = _build_inferencers_to_run(
        model_factory.get_models_by_pipeline(pipeline_name),
        req_body_dto.extra_args
    )
    if not inferencers_to_run:
        raise ValueError(f"调用的算法不存在: task_tag '{req_body_dto.task_tag}'")

    ordered_ic_ids = _order_inferencers(inferencers_to_run, model_factory)
    log_model_order_time_cost = time.time() - log_model_order_time_start
    logger.info(f"request_id {request_id}, inferencer 执行顺序 {ordered_ic_ids}, 耗时: {log_model_order_time_cost:.4f}s")

    # 3. 依次执行每个 inferencer
    timings = _run_inferencers(ordered_ic_ids, inferencers_to_run, inference_ctxs, req_body_dto.extra_args)
    _log_timings(request_id, log_download_time_cost, log_model_order_time_cost, timings, download_wait=download_wait)

    # 4. 组装返回数据（使用最后一个 inferencer 的 response builder）
    last_ic = inferencers_to_run[ordered_ic_ids[-1]]["inferencer_config"] if ordered_ic_ids else None
    result_data = last_ic.response_class_type().sync_response(inference_ctxs) if (last_ic and last_ic.response_class_type) else []

    # 5. 清理本请求持有的图片字节/解码数组引用，及时释放大块内存
    _release_ctx_image_data(inference_ctxs)

    return result_data, request_id


async def sgcc_analyze_accepter(request):
    t_start = time.time()
    try:
        try:
            req_body = await request.json()
        except json.JSONDecodeError:
            return json_response(400, "无效的 json 数据")
        t_body = time.time()
        try:
            req_body_dto = SgccReqParamValidator().validate(req_body)
            logger.info(
                f"request_id: {req_body_dto.requestId}, remote client ip: {request.remote}, 请求参数: objectList: {req_body_dto.objectList}, "
                f"body读取耗时: {t_body - t_start:.3f}s")
        except ValueError as e:
            logger.error(f"请求数据验证失败：{str(e)}")
            return json_response(400, str(e))
        t_validate = time.time()

        asyncio.create_task(sgcc_analyze_handler(req_body_dto, t_start))

        logger.info(
            f"request_id: {req_body_dto.requestId}, accepter ack 总耗时: {time.time() - t_start:.3f}s, 校验耗时: {t_validate - t_body:.3f}s")
        return json_response(200, "成功", "", req_body_dto.requestId)
    except Exception as e:
        logger.error(f"处理请求时发生错误：{str(e)}")
        logger.error(traceback.format_exc())
        return json_response(500, f"{str(e)}")


async def sgcc_analyze_handler(req_body_dto: SgccReqBodyDTO, received_at: float = None):
    loop = asyncio.get_running_loop()
    # 下载/推理/组装/回调全部在 HTTP 工作线程内完成。回调不再走事件循环:
    # 几十个工作线程竞争 GIL 时,主线程上的回调协程曾被拖到秒级排队
    # (现场实测事件循环延迟 7.7s)。现在事件循环只负责收请求和回 ack。
    await loop.run_in_executor(
        HTTP_REQUEST_THREAD_POOL,
        _sgcc_analyze_and_callback_sync,
        req_body_dto,
        received_at
    )


def _sgcc_analyze_and_callback_sync(req_body_dto: SgccReqBodyDTO, received_at: float = None):
    """工作线程内的完整 SGCC 处理:推理 → 组装回调数据 → 同步发送回调。"""
    try:
        callback_data = _sgcc_analyze_handler_sync(req_body_dto, received_at)
    except Exception as e:
        logger.error(f"request_id {req_body_dto.requestId}, SGCC 处理异常: {str(e)}")
        logger.error(traceback.format_exc())
        callback_data = _build_error_callback_data(req_body_dto, str(e))

    if callback_data is None:
        logger.error(f"request_id {req_body_dto.requestId}, SGCC 处理返回空，构建错误回调")
        callback_data = _build_error_callback_data(req_body_dto, "处理结果为空，无可用的推理管道")

    callback_url, callback_body = callback_data
    logger.info(f"request_id {req_body_dto.requestId}, 回调数据: {str(callback_body)[:1000]}")
    send_callback(callback_url, callback_body,
                  request_id=req_body_dto.requestId,
                  timeout_seconds=CALLBACK_TIMEOUT_SECONDS)


def _build_error_callback_data(req_body_dto: SgccReqBodyDTO, error_msg: str) -> tuple:
    """构建错误回调数据，确保异常情况下也能通知调用方"""
    error_result = SgccResultItemDTO(
        type="system_error",
        value="-1",
        code="500",
        desc=f"系统错误: {error_msg}",
        conf=0.0,
    )
    object_results = [
        SgccObjectResultDTO(
            objectId=obj.objectId or "",
            results=[error_result],
        )
        for obj in req_body_dto.objectList
    ]
    res_body = SgccResBodyDTO(
        requestId=req_body_dto.requestId,
        resultsList=object_results,
    )
    callback_url = f"http://{req_body_dto.requestHostIp}:{req_body_dto.requestHostPort}/picAnalyseRetNotify"
    return (callback_url, asdict(res_body))


def _build_ftp_error_callback_data(req_body_dto: SgccReqBodyDTO) -> tuple:
    """FTP 下载失败时构建回调数据：value 为空，状态码 2001，desc 为 '未找到图片'"""
    object_results = []
    for obj in req_body_dto.objectList:
        result_items = [
            SgccResultItemDTO(
                type=type_code,
                value="",
                code="2001",
                desc="未找到图片",
                conf=0.0,
            )
            for type_code in (obj.typeList or [])
        ]
        object_results.append(
            SgccObjectResultDTO(
                objectId=obj.objectId or "",
                results=result_items,
            )
        )
    res_body = SgccResBodyDTO(
        requestId=req_body_dto.requestId,
        resultsList=object_results,
    )
    callback_url = f"http://{req_body_dto.requestHostIp}:{req_body_dto.requestHostPort}/picAnalyseRetNotify"
    return (callback_url, asdict(res_body))


def _sgcc_analyze_handler_sync(req_body_dto: SgccReqBodyDTO, received_at: float = None):
    log_download_time_start = time.time()
    download_wait = (log_download_time_start - received_at) if received_at is not None else 0.0
    inference_ctxs = []
    try:
        with ftp_client.connection_context() as ftp_conn:
            for object_item in req_body_dto.objectList:
                object_id = object_item.objectId
                scale_data = object_item.scaleData
                base_image_bytes = None
                if object_item.imageNormalUrlPath:
                    base_image_bytes = ftp_conn.download(object_item.imageNormalUrlPath)
                pos = object_item.pos or []
                for idx, image_url in enumerate(object_item.imageUrlList, start=1):
                    bytes_image = ftp_conn.download(image_url)
                    ctx = InferenceContext()
                    ctx.image_id = f"{object_id or 'obj'}_img{idx}"
                    ctx.object_id = object_id
                    ctx.scale_data = scale_data
                    ctx.base_image_bytes = base_image_bytes
                    ctx.pos = pos
                    ctx.bytes_image = bytes_image
                    ctx.image_url = image_url
                    inference_ctxs.append(ctx)
    except Exception as e:
        logger.error(f"request_id {req_body_dto.requestId}, FTP 下载异常: {str(e)}")
        logger.error(traceback.format_exc())
        logger.warning(f"request_id {req_body_dto.requestId}, FTP 下载失败，返回未找到图片 (code=2001)")
        return _build_ftp_error_callback_data(req_body_dto)
    log_download_time_cost = time.time() - log_download_time_start
    logger.info(f"request_id {req_body_dto.requestId}, 下载等待: {download_wait:.4f}s, 下载文件耗时: {log_download_time_cost:.4f}s")

    # 2. 从 typeList 映射到 pipeline，获取所有模型配置，按 inferencer 分组
    log_model_order_time_start = time.time()
    types_collected = set()
    for obj in req_body_dto.objectList:
        types_collected.update(obj.typeList)

    pipelines_to_run = set()
    for type_code in types_collected:
        pipeline_name = model_factory.get_pipeline_by_type(type_code)
        if pipeline_name:
            pipelines_to_run.add(pipeline_name)
            logger.info(f"request_id {req_body_dto.requestId}, type '{type_code}' 映射到 pipeline '{pipeline_name}'")
        else:
            logger.warning(f"request_id {req_body_dto.requestId}, type '{type_code}' 未找到对应的 inference_pipeline 映射")

    model_configs_list = []
    for pipeline_name in pipelines_to_run:
        model_configs_list.extend(model_factory.get_models_by_pipeline(pipeline_name))

    inferencers_to_run = _build_inferencers_to_run(model_configs_list)
    ordered_ic_ids = _order_inferencers(inferencers_to_run, model_factory)

    log_model_order_time_cost = time.time() - log_model_order_time_start
    logger.info(f"request_id {req_body_dto.requestId}, inferencer 执行顺序 {ordered_ic_ids}, 耗时: {log_model_order_time_cost:.4f}s")

    # 3. 依次执行每个 inferencer
    timings = _run_inferencers(ordered_ic_ids, inferencers_to_run, inference_ctxs)
    _log_timings(req_body_dto.requestId, log_download_time_cost, log_model_order_time_cost, timings, download_wait=download_wait)

    # 4. 按 objectId 分组，为每个 object 的每个 type 调用 response builder 组装结果
    last_ic = inferencers_to_run[ordered_ic_ids[-1]]["inferencer_config"] if ordered_ic_ids else None
    response_builder = last_ic.response_class_type if last_ic and last_ic.response_class_type else None

    object_model_map = {}
    for object_item in req_body_dto.objectList:
        obj_id = object_item.objectId or ""
        object_model_map[obj_id] = list(object_item.typeList or [])

    object_ctxs_map = {}
    for ctx in inference_ctxs:
        obj_id = getattr(ctx, "object_id", "") or ""
        object_ctxs_map.setdefault(obj_id, []).append(ctx)

    results_list = []
    for object_item in req_body_dto.objectList:
        obj_id = object_item.objectId or ""
        obj_ctxs = object_ctxs_map.get(obj_id, [])
        object_result_items = []

        for type_code in object_model_map.get(obj_id, []):
            pipeline_name = model_factory.get_pipeline_by_type(type_code)
            if not pipeline_name or not response_builder:
                object_result_items.append(SgccResultItemDTO(
                    type=type_code, value="-1", code="500",
                    desc=f"调用的算法不存在: {type_code}", conf=0.0,
                ))
                continue

            try:
                async_result = response_builder().async_response(obj_ctxs)
                async_result.type = type_code
                object_result_items.append(async_result)
            except Exception as e:
                logger.error(f"request_id {req_body_dto.requestId}, 响应组装异常, type={type_code}: {str(e)}")
                logger.error(traceback.format_exc())
                object_result_items.append(SgccResultItemDTO(
                    type=type_code, value="-1", code="500",
                    desc=f"结果组装异常: {str(e)}", conf=0.0,
                ))

        results_list.append(
            SgccObjectResultDTO(
                objectId=obj_id,
                results=object_result_items,
            )
        )

    res_body_dto = SgccResBodyDTO(
        requestId=req_body_dto.requestId,
        resultsList=results_list,
    )

    # 5. 清理本请求持有的图片字节/解码数组引用，及时释放大块内存
    _release_ctx_image_data(inference_ctxs)

    callback_url = f"http://{req_body_dto.requestHostIp}:{req_body_dto.requestHostPort}/picAnalyseRetNotify"
    return (callback_url, asdict(res_body_dto))

async def save_scale_data_endpoint(request):
    try:
        payload = await request.json()
        data = ScaleData(**payload)
        logger.info(f"接收仪表数据，data: {data.model_dump_json(by_alias=True)}")
        result = save_or_update_data(data)
        logger.info(f"仪表数据成功保存到数据库，result: {result}")
        return web.json_response(result)
    except Exception as e:
        logger.error(f"保存仪表数据失败: {e}")
        return web.json_response({"code": 500, "status": "failure", "message": f"数据操作失败: {e}"}, status=500)


async def query_scale_data_endpoint(request):
    object_id = request.query.get("objectId", "")
    if not object_id:
        return web.json_response({"code": 400, "status": "failure", "message": "缺少objectId参数", "data": []}, status=400)

    query_result = get_scale_data(object_id)
    return web.json_response({
        "code": 200,
        "status": "success",
        "data": [query_result] if query_result else []
    })


async def query_all_scale_data_endpoint(request):
    return web.json_response({
        "code": 200,
        "status": "success",
        "data": get_all_scale_data()
    })


async def fingerprint_compare_accepter(request):
    try:
        try:
            req_body = await request.json()
        except json.JSONDecodeError:
            return json_response(400, "无效的 json 数据")

        target_code = req_body.get("target_code")
        candidate_codes = req_body.get("candidate_codes")
        if not target_code or not isinstance(candidate_codes, list) or not candidate_codes:
            return json_response(400, "缺少 target_code 或 candidate_codes 参数")

        target_fp = decode_fingerprint_code(target_code)
        candidate_fps = [decode_fingerprint_code(c) for c in candidate_codes]

        config = FingerprintConfig()
        config_override = req_body.get("config")
        if config_override:
            for k, v in config_override.items():
                if hasattr(config, k):
                    setattr(config, k, v)

        # [第5项] 可选时间间隔(天) → 分档匹配阈值(隔天宽/隔月紧), 返回给调用方判定
        time_gap_days = req_body.get("time_gap_days")
        effective_threshold = (config.threshold_for_gap(time_gap_days)
                               if time_gap_days is not None else config.match_threshold)

        result = find_best_match(target_fp, candidate_fps, config)
        if result is None:
            return json_response(200, "未找到匹配", data=None)

        best_idx, best_dist, best_fp = result
        return json_response(200, "成功", data={
            "index": best_idx,
            "distance": round(best_dist, 6),
            "effective_threshold": round(effective_threshold, 6),
            "matched": best_dist < effective_threshold,
            "fingerprint_code": candidate_codes[best_idx],
            "fingerprint": {
                "along_axis": best_fp.along_axis,
                "le_te_ratio": best_fp.le_te_ratio,
                "angle_with_blade": best_fp.angle_with_blade,
                "arrow_along": best_fp.arrow_along,
                "arrow_cross": best_fp.arrow_cross,
                "crack_ratio": getattr(best_fp, "crack_ratio", None),
            }
        })
    except Exception as e:
        logger.error(f"指纹比较接口异常：{str(e)}")
        logger.error(traceback.format_exc())
        return json_response(500, f"{str(e)}")


# ==================== /debug 运行时观测接口 ====================

_SENSITIVE_ENV_KEYS = ("PASSWORD", "PASSWD", "PWD", "SECRET", "TOKEN", "KEY")


def _masked_env() -> dict:
    """全部环境变量, 敏感值(密码/密钥类)脱敏"""
    out = {}
    for k, v in sorted(os.environ.items()):
        out[k] = "***" if any(s in k.upper() for s in _SENSITIVE_ENV_KEYS) else v
    return out


def _executor_stats(executor) -> dict:
    """ThreadPoolExecutor 只读快照: 线程数/积压队列长度(下载等待问题的核心观测项)"""
    try:
        return {
            "max_workers": getattr(executor, "_max_workers", None),
            "threads_alive": len(getattr(executor, "_threads", [])),
            "queue_backlog": executor._work_queue.qsize() if hasattr(executor, "_work_queue") else None,
        }
    except Exception as e:
        return {"error": str(e)}


async def debug_runtime_endpoint(request):
    """GET /debug/runtime: 环境变量 + 运行参数 + 各线程池/推理池/FTP池负载"""
    try:
        from core.abstract_inference import _timeout_executor
        device_info = dict(RUNTIME_DEVICE_INFO)
        if not device_info:
            # 服务未完成 on_startup(或老进程兼容): 现场探测一次
            dt, dc, det = DeviceUtils.count_accelerators()
            device_info = {"device_type": dt, "device_cores": dc, "details": det,
                           "detected_at": "on_demand"}

        import onnxruntime as _ort
        ort_providers = list(_ort.get_available_providers())
        from core.abstract_inference import _INFER_TIMING as _timing
        infer_timing = _timing.snapshot()
    except Exception as e:
        device_info = {"error": str(e)}
        ort_providers = None
        infer_timing = None

    data = {
        "worker_id": os.environ.get('WORKER_ID', '0'),
        "worker_total": os.environ.get('WORKER_TOTAL', '1'),
        "process": {
            "pid": os.getpid(),
            "python": platform.python_version(),
            "started_at": datetime.fromtimestamp(_PROCESS_START).strftime("%Y-%m-%d %H:%M:%S"),
            "uptime_seconds": round(time.time() - _PROCESS_START, 1),
            "cpu_count": os.cpu_count(),
            "process_threads_alive": threading.active_count(),
            "opencv_threads": cv2.getNumThreads(),
            "main_file": os.path.abspath(sys.argv[0]) if sys.argv else None,
        },
        "device": device_info,
        "onnxruntime_providers": ort_providers,
        "config": {
            "SERVER_PORT": SERVER_PORT,
            "CONCURRENT_REQUESTS": CONCURRENT_REQUESTS,
            "PREPROCESS_POOL_SIZE": PREPROCESS_POOL_SIZE,
            "POSTPROCESS_POOL_SIZE": POSTPROCESS_POOL_SIZE,
            "CV_NUM_THREADS": CV_NUM_THREADS,
            "CALLBACK_TIMEOUT_SECONDS": CALLBACK_TIMEOUT_SECONDS,
            "GC_INTERVAL_SECONDS": GC_INTERVAL_SECONDS,
            "FTP_MAX_CONNECTIONS": FTP_MAX_CONNECTIONS,
            "FTP_MIN_CONNECTIONS": FTP_MIN_CONNECTIONS,
        },
        "thread_pools": {
            "http_request(HTTP处理,排队即'下载等待')": _executor_stats(HTTP_REQUEST_THREAD_POOL),
            "batch_preprocess": _executor_stats(BATCH_PREPROCESS_THREAD_POOL),
            "batch_postprocess": _executor_stats(BATCH_POSTPROCESS_THREAD_POOL),
            "inference_shared": _executor_stats(inference_pool_manager.thread_pool),
            "inference_timeout_guard": _executor_stats(_timeout_executor),
        },
        "inference_pool": inference_pool_manager.runtime_stats(),
        "inference_call_timing": infer_timing,
        "ftp_pool": ftp_client.pool_stats(),
        "environment": _masked_env(),
    }
    return json_response(200, "成功", data)


async def debug_model_endpoint(request):
    """GET /debug/model?model=<模型tag>: 该算法的配置参数 + 推理设备与 session 状态"""
    model_tag = (request.query.get("model") or request.query.get("tag") or "").strip()
    if not model_tag:
        return json_response(400, "缺少 model 参数(模型 tag, 如 crack/hzyw/blade)")

    mc = model_factory.get_model(model_tag)
    if mc is None:
        available = sorted(model_factory.model_configs.keys()) if hasattr(model_factory, "model_configs") else []
        return json_response(404, f"未找到模型 {model_tag}", {"available_models": available[:100]})

    entry = inference_pool_manager.model_sessions.get(model_tag)
    data = {
        "config": {
            "name": mc.name,
            "tag": mc.tag,
            "path": mc.path,
            "relative_path": mc.relative_path,
            "sessions": mc.sessions,
            "conf_threshold": mc.conf_threshold,
            "iou_threshold": mc.iou_threshold,
            "inferencer_id": mc.inferencer_id,
        },
        "device": {
            "device_type": inference_pool_manager.device_type,
            "device_cores": inference_pool_manager.device_cores,
        },
        "session_status": entry.status() if entry else None,
    }
    return json_response(200, "成功", data)


async def handle_404(request):
    return json_response(404, "接口不存在")


def create_app():
    max_request_size = 200 * 1024 * 1024
    app = web.Application(client_max_size=max_request_size)
    app.router.add_post('/api/v1/imageAnalyse', std_analyze_accepter)
    app.router.add_post('/picAnalyse', sgcc_analyze_accepter)
    app.router.add_post('/saveData', save_scale_data_endpoint)
    app.router.add_get('/query', query_scale_data_endpoint)
    app.router.add_get('/query/all', query_all_scale_data_endpoint)
    app.router.add_post('/fingerprint/compare', fingerprint_compare_accepter)
    app.router.add_get('/debug/runtime', debug_runtime_endpoint)
    app.router.add_get('/debug/model', debug_model_endpoint)
    app.router.add_route('*', '/{tail:.*}', handle_404)
    return app


def _warmup_all_sessions_bg():
    """后台预建全部 session, 进度与结果落日志; /debug/runtime 的 created_sessions 可实时观察"""
    try:
        stats = inference_pool_manager.warmup_all_sessions()
        logger.info(
            f"session 预热完成: {stats['created_slots']} 槽位 / {stats['models']} 模型, "
            f"失败模型 {len(stats['failed_models'])} 个 {stats['failed_models'] if stats['failed_models'] else ''}, "
            f"耗时 {stats['elapsed']}s")
    except Exception as e:
        logger.error(f"session 预热异常: {e}")
        logger.error(traceback.format_exc())


async def on_startup(app):
    logger.info("Web 服务启动中...")

    device_type, device_cores, devices = DeviceUtils.count_accelerators();
    logger.info(f"Device type: {device_type}")
    logger.info(f"Number of devices: {device_cores}")
    RUNTIME_DEVICE_INFO.clear()
    RUNTIME_DEVICE_INFO.update({
        "device_type": device_type, "device_cores": device_cores, "details": devices,
        "detected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    check_result = model_factory.check()
    if not check_result:
        logger.warning("模型配置检查未通过")
    else:
        logger.info("模型配置完成")
        model_factory.warmup(device_type, device_cores)

        # [session 预热] 后台线程预建全部模型 session(不阻塞对外服务):
        # [2026-11-13] 默认改为不预热(WARMUP_ALL_SESSIONS=0): 48模型×N session
        # 全量预建会耗尽 GPU 显存(CUBLAS_STATUS_ALLOC_FAILED 回退 CPU)。
        # 仅安防高频模型需要高 session, 巡检类 idle 回收后不重建更省显存。
        # 如需启用: 环境变量 WARMUP_ALL_SESSIONS=1
        if os.environ.get('WARMUP_ALL_SESSIONS', '0') == '1':
            threading.Thread(target=_warmup_all_sessions_bg, name='session-warmup', daemon=True).start()

    # 常驻对象加载完成后切换 GC 策略:请求路径不再触发全量 GC
    # (原实现每请求 gc.collect 一次,大堆上独占 GIL 数百毫秒),
    # 循环引用由低频后台线程回收,详见 utils/gc_utils.py
    init_gc_policy(GC_INTERVAL_SECONDS)


async def on_shutdown(app):
    logger.info("Web 服务关闭中...")
    inference_pool_manager.shutdown_all(wait=False)
    HTTP_REQUEST_THREAD_POOL.shutdown(wait=False)
    BATCH_PREPROCESS_THREAD_POOL.shutdown(wait=False)
    BATCH_POSTPROCESS_THREAD_POOL.shutdown(wait=False)
    from core.abstract_inference import _timeout_executor
    _timeout_executor.shutdown(wait=False)
    ftp_client.close()


def main():
    host = '0.0.0.0'
    port = SERVER_PORT
    # 多进程模式下的 Worker 标识(launcher.py 设置; 单进程时为 'single')
    worker_tag = os.environ.get('WORKER_TAG', 'single')
    # OpenCV 内部线程池默认等于 CPU 核数,是进程线程数暴涨(现场约 270 线程)
    # 的主要来源之一;并行度改由工作线程池提供
    cv2.setNumThreads(CV_NUM_THREADS)
    logger.info(f"[{worker_tag}] OpenCV 并行线程数设置为 {cv2.getNumThreads()}")
    app = create_app()
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    logger.info(f"[{worker_tag}] 启动 Web 服务，监听地址：{host}:{port}")
    # reuse_port: 多进程共绑同一端口(Linux SO_REUSEPORT), 内核按连接哈希分发;
    # Windows 不支持 SO_REUSEPORT, 开发环境下跳过
    import sys as _sys
    _reuse_port = _sys.platform.startswith('linux')
    web.run_app(app, host=host, port=port, reuse_port=_reuse_port)


if __name__ == '__main__':
    main()