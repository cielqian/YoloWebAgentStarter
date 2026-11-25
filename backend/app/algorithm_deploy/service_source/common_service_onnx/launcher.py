#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多进程启动器: SO_REUSEPORT 多 Worker 共绑单端口, 各自独立 GIL。

用法:
    python3 launcher.py                    # 按 WORKER_COUNT 环境变量启动
    WORKER_COUNT=1 python3 launcher.py    # 退化为单进程

Worker 内部:
    每个 Worker 是一个完整的 main.py 进程(独立 GIL/线程池/session池/FTP池),
    通过 web.run_app(reuse_port=True) 共绑 SERVER_PORT。
    Linux 内核 SO_REUSEPORT 按连接四元组哈希分发 TCP 连接到各 Worker。
"""
import os
import signal
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WORKER_COUNT = int(os.environ.get('WORKER_COUNT', '3'))
MAX_RESTARTS = int(os.environ.get('WORKER_MAX_RESTARTS', '10'))
MONITOR_INTERVAL = int(os.environ.get('WORKER_MONITOR_INTERVAL', '5'))
SPAWN_DELAY = float(os.environ.get('WORKER_SPAWN_DELAY', '0.5'))

# 进程列表: [{'id': int, 'proc': Popen, 'restarts': int}]
workers = []
shutdown_requested = False


def get_gpu_count():
    """数 NVIDIA GPU(与 DeviceUtils._nvidia_gpu_count 同源但独立, 避免 import 链)"""
    import glob
    gpus = glob.glob('/proc/driver/nvidia/gpus/*')
    return len(gpus) if gpus else 0


def spawn_worker(worker_id, worker_total):
    """启动一个 Worker 子进程, 设置 WORKER_ID/WORKER_TOTAL 环境变量"""
    env = os.environ.copy()
    env['WORKER_ID'] = str(worker_id)
    env['WORKER_TOTAL'] = str(worker_total)
    env['WORKER_TAG'] = f'W{worker_id}'

    proc = subprocess.Popen(
        [sys.executable, os.path.join(BASE_DIR, 'main.py')],
        env=env,
        cwd=BASE_DIR,
    )
    return proc


def handle_signal(signum, frame):
    """收到 SIGTERM/SIGINT 时通知所有 Worker 退出"""
    global shutdown_requested
    shutdown_requested = True
    print(f"[launcher] 收到信号 {signum}, 通知所有 Worker 退出", flush=True)
    for w in workers:
        if w['proc'].poll() is None:
            w['proc'].terminate()


def main():
    global shutdown_requested

    gpu_count = get_gpu_count()
    if WORKER_COUNT <= 1:
        worker_total = 1
        print(f"[launcher] WORKER_COUNT={WORKER_COUNT}, 单进程模式", flush=True)
    elif gpu_count == 0:
        worker_total = 1
        print(f"[launcher] 无 GPU, 强制单进程模式(多进程主要解决 GPU 推理服务的 GIL 瓶颈)", flush=True)
    else:
        worker_total = WORKER_COUNT

    print(f"[launcher] 启动 {worker_total} 个 Worker", flush=True)

    # 并行启动(短错峰避免磁盘 IO 竞争, 但不串行等待预热)
    for i in range(worker_total):
        proc = spawn_worker(i, worker_total)
        workers.append({'id': i, 'proc': proc, 'restarts': 0})
        print(f"[launcher] Worker {i} 启动, PID={proc.pid}", flush=True)
        if i < worker_total - 1:
            time.sleep(SPAWN_DELAY)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    # ---- 主循环: 监控存活 + 自动重启 ----
    while not shutdown_requested:
        time.sleep(MONITOR_INTERVAL)
        for w in workers[:]:
            ret = w['proc'].poll()
            if ret is not None:
                w['restarts'] += 1
                if w['restarts'] > MAX_RESTARTS:
                    print(f"[launcher] Worker {w['id']} 已重启 {w['restarts']} 次, 放弃", flush=True)
                    workers.remove(w)
                    continue
                print(f"[launcher] Worker {w['id']} 退出(code={ret}), "
                      f"3秒后重启(第{w['restarts']}次)", flush=True)
                time.sleep(3)
                w['proc'] = spawn_worker(w['id'], worker_total)
                print(f"[launcher] Worker {w['id']} 重启成功, PID={w['proc'].pid}", flush=True)

        if not workers:
            print("[launcher] 所有 Worker 均退出, 启动器退出", flush=True)
            break

    # ---- 优雅退出: 等待所有子进程 ----
    print("[launcher] 等待所有 Worker 退出...", flush=True)
    for w in workers:
        try:
            w['proc'].wait(timeout=15)
        except subprocess.TimeoutExpired:
            print(f"[launcher] Worker {w['id']} 超时未退出, 强制 kill", flush=True)
            w['proc'].kill()
    print("[launcher] 全部退出", flush=True)


if __name__ == '__main__':
    main()
