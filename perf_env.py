"""Compact hardware metadata and best-effort, system-wide telemetry. No serial numbers."""

import os
import json
import time
import sys
import threading
import subprocess
from pathlib import Path
import platform
import hashlib
import plistlib
from datetime import datetime, timezone

import numpy as np
import psutil


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def cmd(*args):
    try:
        return subprocess.check_output(
            args, timeout=8, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def file_id(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hardware(torch):
    static = dict(
        platform=sys.platform,
        system=platform.release(),
        arch=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        pytorch=str(torch.__version__),
        psutil=psutil.__version__,
        logical_cpus=psutil.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        ram_bytes=psutil.virtual_memory().total,
        cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        float32_matmul=torch.get_float32_matmul_precision(),
        cpu_affinity_count=len(psutil.Process().cpu_affinity())
        if hasattr(psutil.Process(), "cpu_affinity")
        else None,
        fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "not set"),
        blas_env={
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    )
    if sys.platform == "darwin":
        report = json.loads(
            cmd("system_profiler", "SPDisplaysDataType", "-json") or "{}"
        )
        gpu = report.get("SPDisplaysDataType", [{}])[0]
        static.update(
            os=platform.mac_ver()[0],
            processor=cmd("sysctl", "-n", "machdep.cpu.brand_string"),
            gpu=gpu.get("sppci_model"),
            gpu_cores=gpu.get("sppci_cores"),
            metal=next(
                (
                    v.strip()
                    for v in (
                        cmd("system_profiler", "SPDisplaysDataType") or ""
                    ).splitlines()
                    if "Metal" in v
                ),
                None,
            ),
            performance_cores=cmd("sysctl", "-n", "hw.perflevel0.physicalcpu"),
            efficiency_cores=cmd("sysctl", "-n", "hw.perflevel1.physicalcpu"),
            mac_model=cmd("sysctl", "-n", "hw.model"),
            mps=torch.backends.mps.is_available(),
            power=(cmd("pmset", "-g", "batt") or "").splitlines()[:1],
            thermal=cmd("pmset", "-g", "therm"),
        )
    else:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        static.update(
            os=platform.freedesktop_os_release().get("PRETTY_NAME"),
            processor=next(
                (
                    line.split(":", 1)[-1].strip()
                    for line in cpuinfo.splitlines()
                    if line.startswith("model name")
                ),
                None,
            ),
            gpu=cmd("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
            driver=cmd(
                "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
            ),
            gpu_info=cmd(
                "nvidia-smi",
                "--query-gpu=compute_cap,power.limit,memory.total",
                "--format=csv",
            ),
            cuda=torch.version.cuda,
            cuda_available=torch.cuda.is_available(),
            gpu_processes_at_start=len(
                (
                    cmd(
                        "nvidia-smi",
                        "--query-compute-apps=pid",
                        "--format=csv,noheader",
                    )
                    or ""
                ).splitlines()
            ),
        )
    return static


def gpu_info():
    if sys.platform == "darwin":
        raw = subprocess.check_output(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-a"], timeout=3
        )
        perf = plistlib.loads(raw)[0].get("PerformanceStatistics", {})
        return {
            "gpu_util_pct": perf.get("Device Utilization %"),
            "renderer_pct": perf.get("Renderer Utilization %"),
            "tiler_pct": perf.get("Tiler Utilization %"),
        }
    out = cmd(
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm",
        "--format=csv,noheader,nounits",
    )
    if not out:
        return {}
    vals = out.splitlines()[0].split(",")
    rv = {}
    for k, v in zip(
        (
            "gpu_util_pct",
            "memory_busy_pct",
            "vram_used_mib",
            "gpu_watts",
            "gpu_celsius",
            "gpu_sm_mhz",
        ),
        vals,
    ):
        try:
            rv[k] = float(v)
        except ValueError:
            rv[k] = None
    return rv


class Telemetry:
    def __init__(self, path, interval=1.0):
        self.path = path
        self.interval = interval
        self.done = threading.Event()
        self.label = "setup"

    def __enter__(self):
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join(timeout=10)

    def monitor(self):
        psutil.cpu_percent()
        with self.path.open("w") as f:
            while not self.done.is_set():
                start = time.monotonic()
                data = dict(
                    utc=utc(),
                    monotonic_ns=time.monotonic_ns(),
                    label=self.label,
                    cpu_util_pct=psutil.cpu_percent(),
                    ram_available_bytes=psutil.virtual_memory().available,
                    load_1m=os.getloadavg()[0],
                    swap_used_bytes=psutil.swap_memory().used,
                )
                try:
                    data.update(gpu_info())
                except Exception as exc:
                    data["sensor_error"] = type(exc).__name__
                print(json.dumps(data), file=f, flush=True)
                self.done.wait(max(0.01, self.interval - (time.monotonic() - start)))
