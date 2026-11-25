import os
import shutil
import subprocess
import sys

from utils.logger_utils import LoggerUtils

logger = LoggerUtils.get_logger(__name__)


class DeviceUtils:

    @staticmethod
    def count_accelerators():
        """
        返回当前可用的主要计算设备信息。
        优先返回 GPU/NPU，如果没有则返回 CPU。
        返回格式: (device_type, count, details)

        [2026-11 重写] 背景: 现场容器 torch 未安装 → 旧逻辑静默降级 CPU,
        3 张 T4 全程闲置(启动日志 Device type: CPU 但 nvidia-smi 正常)。
        新判定链(每步失败均落日志, 现场"有卡却跑CPU"可直接从日志定位):
          0. FORCE_DEVICE_TYPE 环境变量强制指定(CPU/GPU/NPU), 运维开关
          1. GPU = N 卡可见(pynvml/nvidia-smi) 且 onnxruntime 带
             CUDAExecutionProvider —— 双条件缺一即降级 CPU 并 warning
          2. torch 异构(XPU/NPU, 装了 torch 才走)
          3. npu-smi / rocm-smi / rknpu(保留原有探测)
          4. CPU(核数探测, 保留原有逻辑)

        注意: ORT get_available_providers 只反映编译期支持, CUDA 运行库损坏时
        会在 session 创建时报错(inference_pool 创建失败即抛异常, 不再静默回退)。
        """
        # 0. 运维强制开关
        forced = os.environ.get('FORCE_DEVICE_TYPE', '').strip().upper()
        if forced:
            count = 1
            if forced == 'GPU':
                count = DeviceUtils._nvidia_gpu_count() or 1
            logger.warning(f"FORCE_DEVICE_TYPE={forced} 强制指定设备类型 (count={count})")
            return (forced, count, {"forced": True})

        # 1. N 卡 GPU: 数卡 + onnxruntime CUDA 支持双确认
        n_gpu = DeviceUtils._nvidia_gpu_count()
        if n_gpu > 0:
            if DeviceUtils._ort_has_cuda():
                logger.info(f"检测到 {n_gpu} 张 NVIDIA GPU 且 onnxruntime 支持 CUDA")
                return ("GPU", n_gpu, [f"NVIDIA_GPU:{i}" for i in range(n_gpu)])
            logger.warning(
                f"检测到 {n_gpu} 张 NVIDIA GPU, 但 onnxruntime 无 CUDAExecutionProvider, "
                f"降级 CPU —— 启用 GPU 推理需安装 onnxruntime-gpu 并卸载 CPU 版 onnxruntime")

        # 2. torch 异构后端(装了 torch 才走; GPU 场景已被上面第 1 步覆盖)
        try:
            import torch
            if torch.cuda.is_available():
                count = torch.cuda.device_count()
                if DeviceUtils._ort_has_cuda():
                    return ("GPU", count, [f"CUDA:{i}" for i in range(count)])
                logger.warning("torch 可见 CUDA 但 onnxruntime 无 CUDA 支持, 仍降级 CPU")
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                count = torch.xpu.device_count()
                return ("XPU", count, [f"XPU:{i}" for i in range(count)])
            if hasattr(torch, 'npu') and torch.npu.is_available():
                count = torch.npu.device_count()
                return ("NPU", count, [f"NPU:{i}" for i in range(count)])
        except ImportError:
            pass

        # 3. 尝试 npu-smi (华为)
        if shutil.which('npu-smi'):
            try:
                result = subprocess.run(['npu-smi', 'info', '-l'], capture_output=True, text=True, timeout=5)
                # 简单匹配 NPU 数量（示例，实际可能需要更精准解析）
                count = result.stdout.count("NPU")
                if count > 0:
                    return ("NPU", count, [f"HUAWEI_NPU:{i}" for i in range(count)])
            except:
                pass

        # 4. 尝试 rocm-smi (AMD)
        if shutil.which('rocm-smi'):
            try:
                result = subprocess.run(['rocm-smi', '--showallinfo'], capture_output=True, text=True, timeout=5)
                count = result.stdout.count("GPU[")
                if count > 0:
                    return ("GPU", count, [f"AMD_GPU:{i}" for i in range(count)])
            except:
                pass

        # 5. 尝试 rknpu (Rockchip NPU)
        if os.path.exists('/usr/lib/librknnrt.so') or os.path.exists('/usr/lib/aarch64-linux-gnu/librknnrt.so'):
            return ("RKNPU", 3, ["RKNPU:0", "RKNPU:1", "RKNPU:2"])

        # 6. 没有加速器，返回 CPU 信息
        # 1. 获取逻辑核心数
        logical_cores = os.cpu_count()
        if logical_cores is None:
            logical_cores = 1

        physical_cores = logical_cores  # 默认值

        # 2. 针对不同操作系统，尝试获取更精确的物理核心数
        if sys.platform == "linux":
            # 尝试解析 /proc/cpuinfo
            try:
                physical_ids = set()
                core_ids = set()
                with open('/proc/cpuinfo', 'r') as f:
                    for line in f:
                        if line.startswith('physical id'):
                            physical_ids.add(line.strip().split(':')[1].strip())
                        elif line.startswith('core id'):
                            core_ids.add(line.strip().split(':')[1].strip())
                if physical_ids:
                    # 物理核心数 = 唯一(socket, core) 的组合数
                    physical_cores = len(physical_ids) * (len(core_ids) // len(physical_ids) if physical_ids else 1)
                else:
                    # 如果没有 physical id 字段（如某些ARM设备），则使用 'processor' 数量
                    with open('/proc/cpuinfo', 'r') as f:
                        physical_cores = sum(1 for line in f if line.startswith('processor'))
            except Exception:
                pass  # 回退到默认值

        elif sys.platform == "darwin":  # macOS
            # 使用 sysctl 命令
            try:
                result = subprocess.run(['sysctl', '-n', 'hw.perflevel0.physicalcpu'],
                                        capture_output=True, text=True, timeout=1)
                if result.returncode == 0 and result.stdout.strip():
                    physical_cores = int(result.stdout.strip())
                else:
                    # 备用命令
                    result = subprocess.run(['sysctl', '-n', 'hw.physicalcpu'],
                                            capture_output=True, text=True, timeout=1)
                    if result.returncode == 0 and result.stdout.strip():
                        physical_cores = int(result.stdout.strip())
            except Exception:
                pass

        elif sys.platform == "win32":
            # 使用环境变量
            try:
                physical_cores = int(os.environ.get('NUMBER_OF_PROCESSORS', logical_cores))
            except Exception:
                pass

        # 确保物理核心数至少为1且不大于逻辑核心数
        physical_cores = max(1, min(physical_cores, logical_cores))
        return ("CPU", logical_cores, {"logical_cores": logical_cores, "physical_cores": physical_cores})

    @staticmethod
    def _nvidia_gpu_count():
        """数 NVIDIA GPU: /proc 枚举 > pynvml > nvidia-smi -L; 返回 0 表示无/不可用

        [2026-11-10 现场教训] 容器重启瞬间, 旧实例的 CUDA 上下文仍被驱动释放,
        NVML 查询(nvidia-smi/pynvml)会被驱动锁阻塞导致 5s 超时 → GPU 探测
        间歇性失败、服务随缘跑 CPU/GPU。/proc/driver/nvidia/gpus 是文件系统
        枚举, 不走 NVML 无锁, 不受该竞争影响, 故列为首选。
        """
        try:
            import glob
            gpus = glob.glob('/proc/driver/nvidia/gpus/*')
            if gpus:
                return len(gpus)
            logger.debug("/proc/driver/nvidia/gpus 为空或不存在")
        except Exception as e:
            logger.debug(f"/proc/driver/nvidia/gpus 枚举异常: {e}")
        try:
            import pynvml
            pynvml.nvmlInit()
            try:
                return int(pynvml.nvmlDeviceGetCount())
            finally:
                pynvml.nvmlShutdown()
        except Exception as e:
            logger.debug(f"pynvml 不可用: {e}")
        if shutil.which('nvidia-smi'):
            try:
                result = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=15)
                if result.returncode == 0:
                    return len([line for line in result.stdout.split('\n') if line.strip()])
                logger.debug(f"nvidia-smi -L returncode={result.returncode} stderr={result.stderr[:120]}")
            except Exception as e:
                logger.debug(f"nvidia-smi -L 异常(重启竞争或驱动繁忙): {e}")
        else:
            logger.debug("PATH 中无 nvidia-smi")
        return 0

    @staticmethod
    def _ort_has_cuda():
        """onnxruntime 是否带 CUDAExecutionProvider(编译期支持)"""
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            ok = 'CUDAExecutionProvider' in providers
            if not ok:
                logger.debug(f"onnxruntime providers={providers} 无 CUDA")
            return ok
        except Exception as e:
            logger.debug(f"onnxruntime 探测异常: {e}")
            return False
