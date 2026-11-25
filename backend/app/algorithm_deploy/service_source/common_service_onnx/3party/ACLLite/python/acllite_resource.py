"""
Copyright (R) @huawei.com, all rights reserved
-*- coding:utf-8 -*-
CREATED:  2021-01-20 20:12:13
MODIFIED: 2021-02-03 14:04:45
"""
import threading
import acl
from acllite_logger import log_info
import acllite_utils as utils

REGISTER = 0
UNREGISTER = 1

_live_resources = 0
_live_by_device = {}
_resources_lock = threading.Lock()


def _acquire_resource(device_id):
    """登记一个已初始化成功的 ACL 资源，用于最后一个资源销毁时才 finalize"""
    global _live_resources
    with _resources_lock:
        _live_resources += 1
        _live_by_device[device_id] = _live_by_device.get(device_id, 0) + 1


def _release_resource(device_id):
    """资源销毁登记，返回 (last_on_device, last_overall)；
    仅当是本设备最后一个、且进程最后一个 ACL 资源时才 reset_device / finalize"""
    global _live_resources
    with _resources_lock:
        _live_resources = max(0, _live_resources - 1)
        device_count = _live_by_device.get(device_id, 1) - 1
        if device_count <= 0:
            _live_by_device.pop(device_id, None)
            last_on_device = True
        else:
            _live_by_device[device_id] = device_count
            last_on_device = False
        return last_on_device, _live_resources <= 0

class _ResourceList(object):
    """Acl resources of current application
    This class provide register inferace of acl resource, when application
    exit, all register resource will release befor acl.rt.reset_device to
    avoid program abnormal 
    """
    _instance_lock = threading.Lock()

    def __init__(self):
        self.resources = []

    def __new__(cls, *args, **kwargs):
        if not hasattr(_ResourceList, "_instance"):
            with _ResourceList._instance_lock:
                if not hasattr(_ResourceList, "_instance"):
                    _ResourceList._instance = object.__new__(
                        cls, *args, **kwargs)
        return _ResourceList._instance

    def register(self, resource):
        """Resource register interface
        Args:
            resource: object with acl resource, the object must be has
                      method destroy()
        """
        item = {"resource": resource, "status": REGISTER}
        self.resources.append(item)

    def unregister(self, resource):
        """Resource unregister interface
        If registered resource release by self and no need _ResourceList
        release, the resource object should unregister self
        Args:
            resource: registered resource
        """
        # 必须真正移除引用，否则单例永久强引用导致 AclLiteModel 永不回收、显存不释放
        for item in list(self.resources):
            if resource == item["resource"]:
                self.resources.remove(item)
                return

    def destroy(self):
        """Destroy all register resource"""
        for item in list(self.resources):
            if item["status"] == REGISTER:
                item["resource"].destroy()

resource_list = _ResourceList()

class AclLiteResource(object):
    """
    AclLiteResource
    """

    def __init__(self, device_id=0):
        self.device_id = device_id
        self.context = None
        self.stream = None
        self.run_mode = None
        self._initialized = False

    def init(self):
        """
        init resource
        """
        log_info("init resource stage:")
        ret = acl.init()
        # 100002 = ACL_ERROR_REPEAT_INITIALIZE，多线程下第一次之后均会返回此值，忽略即可
        if ret not in (0, 100002):
            utils.check_ret("acl.init", ret)

        ret = acl.rt.set_device(self.device_id)
        utils.check_ret("acl.rt.set_device", ret)

        self.context, ret = acl.rt.create_context(self.device_id)
        utils.check_ret("acl.rt.create_context", ret)

        # 创建 context 后必须显式 set_context，否则当前线程无有效上下文，
        # 后续在 worker 线程上加载模型/推理时 ACL 调用可能落在错误默认上下文，
        # 偶发读到 0 个输入（空 input buffer → IndexError）
        ret = acl.rt.set_context(self.context)
        utils.check_ret("acl.rt.set_context", ret)

        self.stream, ret = acl.rt.create_stream()
        utils.check_ret("acl.rt.create_stream", ret)

        self.run_mode, ret = acl.rt.get_run_mode()
        utils.check_ret("acl.rt.get_run_mode", ret)

        self._initialized = True
        _acquire_resource(self.device_id)

        log_info("Init resource success")

    def __del__(self):
        # acl.finalize() 是进程全局的，任意一个资源销毁就调用会破坏其他还在使用的模型，
        # 因此只有在本设备最后一个、且进程最后一个 ACL 资源时才 reset_device / finalize
        try:
            log_info("acl resource release all resource")
            resource_list.destroy()
            if self.stream:
                log_info("acl resource release stream")
                acl.rt.destroy_stream(self.stream)

            if self.context:
                log_info("acl resource release context")
                acl.rt.destroy_context(self.context)

            if getattr(self, "_initialized", False):
                last_on_device, last_overall = _release_resource(self.device_id)
                log_info("Reset acl device ", self.device_id)
                if last_on_device:
                    acl.rt.reset_device(self.device_id)
                if last_overall:
                    acl.finalize()
        except Exception as e:
            log_info("AclLiteResource __del__ exception: ", str(e))
        log_info("Release acl resource success")
