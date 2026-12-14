"""Serie temporal NVML. La atribución por sesión usa PIDs del grupo del motor."""
from __future__ import annotations

import csv
import os
import threading
import time
from pathlib import Path


def gpu_value(value, total):
    # Algunos drivers/devices reportan NVML_VALUE_NOT_AVAILABLE.
    return value if type(value) is int and 0 <= value <= total else None


class NvmlSampler:
    def __init__(self, index: int, interval_ms: int, path: Path, clock):
        import pynvml as nv
        self.nv = nv
        self.interval = interval_ms / 1000
        self.path, self.clock = path, clock
        self.stop = threading.Event()
        self.process_group = None
        self.phase = "baseline"
        self.error = None
        self.nv.nvmlInit()
        try:
            self.handle = nv.nvmlDeviceGetHandleByIndex(index)
            self.device = {"index": index, "uuid": nv.nvmlDeviceGetUUID(self.handle),
                           "name": nv.nvmlDeviceGetName(self.handle), "driver": nv.nvmlSystemGetDriverVersion(),
                           "nvml": nv.nvmlSystemGetNVMLVersion(),
                           "cuda_driver_version": nv.nvmlSystemGetCudaDriverVersion_v2(),
                           "total_bytes": nv.nvmlDeviceGetMemoryInfo(self.handle).total}
        except BaseException:
            nv.nvmlShutdown()
            raise
        self.worker = threading.Thread(target=self._sample, name="nvml-sampler", daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()
        self.nv.nvmlShutdown()

    def _sample(self):
        nv = self.nv
        try:
            with self.path.open("x", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                writer.writerow(["elapsed_s", "phase", "device_used_bytes", "session_compute_bytes", "session_pids"])
                while not self.stop.is_set():
                    timestamp, phase, group = self.clock(), self.phase, self.process_group
                    mem = nv.nvmlDeviceGetMemoryInfo(self.handle)
                    used, pids = 0, []
                    try:
                        for p in nv.nvmlDeviceGetComputeRunningProcesses(self.handle):
                            try:
                                relevant = group is not None and os.getpgid(p.pid) == group
                            except ProcessLookupError:
                                relevant = False
                            if relevant:
                                pids.append(p.pid)
                                value = gpu_value(p.usedGpuMemory, mem.total)
                                used = used + value if used is not None and value is not None else None
                    except nv.NVMLError:
                        used = None
                    writer.writerow([f"{timestamp:.9f}", phase, mem.used, used if used is not None else "", " ".join(map(str,pids))])
                    out.flush()
                    self.stop.wait(self.interval)
        except Exception as error:
            self.error = type(error).__name__
