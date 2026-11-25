"""Real infrastructure measurements for Settings > System & AI Infrastructure.

* Host CPU / memory / uptime are read from ``/proc`` (Linux; the API and workers run on the same host).
* GPU metrics come from NVML. In the Docker deployment only the vision worker has the GPU attached, so every
  worker publishes a heartbeat (with NVML data when it can read the GPU) to Redis every few seconds and the API
  reads the freshest one. Nothing is estimated: a value that cannot be measured is reported as unavailable.
* Language-model latency is recorded per completed generation (client.chat) in a short Redis list.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time

log = logging.getLogger("medvision.telemetry")
HEARTBEAT_S = 5
HEARTBEAT_TTL_S = 30
LATENCY_KEEP = 200
PROCESS_STARTED = time.time()

# --------------------------------------------------------------------------- host (/proc)


def _cpu_times() -> tuple[int, int] | None:
    try:
        with open("/proc/stat") as f:
            vals = [int(v) for v in f.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle + iowait
    return idle, sum(vals)


def cpu_percent(interval: float = 0.25) -> float | None:
    a = _cpu_times()
    if a is None:
        return None
    time.sleep(interval)
    b = _cpu_times()
    busy, total = (b[1] - a[1]) - (b[0] - a[0]), b[1] - a[1]
    return round(100.0 * busy / total, 1) if total > 0 else None


def host_metrics() -> dict:
    out: dict = {"available": False}
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.split()[0]) * 1024
        with open("/proc/uptime") as f:
            uptime = float(f.read().split()[0])
        out = {
            "available": True,
            "cpu_percent": cpu_percent(),
            "cpu_count": os.cpu_count(),
            "load_average": [round(x, 2) for x in os.getloadavg()],
            "memory_total_mb": round(mem["MemTotal"] / 2**20),
            "memory_used_mb": round(
                (mem["MemTotal"] - mem.get("MemAvailable", mem.get("MemFree", 0))) / 2**20
            ),
            "host_uptime_s": round(uptime),
        }
    except (OSError, KeyError, ValueError) as exc:
        out["reason"] = f"host metrics unavailable: {exc.__class__.__name__}"
    return out


# --------------------------------------------------------------------------- GPU (NVML)


def gpu_status() -> dict:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            name = pynvml.nvmlDeviceGetName(h)
            procs = []
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                try:
                    pname = pynvml.nvmlSystemGetProcessName(p.pid)
                    pname = pname.decode() if isinstance(pname, bytes) else pname
                except pynvml.NVMLError:
                    pname = "?"
                procs.append(
                    {
                        "pid": p.pid,
                        "name": pname.split("/")[-1],
                        "used_mb": round((p.usedGpuMemory or 0) / 2**20),
                    }
                )
            try:
                power = round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000, 1)
            except pynvml.NVMLError:
                power = None
            return {
                "available": True,
                "name": name.decode() if isinstance(name, bytes) else name,
                "memory_total_mb": round(mem.total / 2**20),
                "memory_used_mb": round(mem.used / 2**20),
                "utilization_pct": util.gpu,
                "temperature_c": pynvml.nvmlDeviceGetTemperature(h, 0),
                "power_w": power,
                "driver": _str(pynvml.nvmlSystemGetDriverVersion()),
                "processes": procs,
                "measured_at": time.time(),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:  # no NVIDIA driver/library in this process (e.g. the API container)
        return {"available": False, "reason": f"{exc.__class__.__name__}: {exc}"[:200]}


def _str(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


# --------------------------------------------------------------------------- worker heartbeats


def _redis():
    from app.services import jobs

    return jobs.redis_conn()


def worker_device() -> dict:
    """The GPU this worker can use, read through NVML only.

    The vision worker (RQ ``Worker``) forks a work-horse process per job; CUDA cannot be used in a forked child once
    the parent has initialised it ("Cannot re-initialize CUDA in forked subprocess"). So the long-lived parent must
    never call ``torch.cuda`` (not even ``is_available``/``get_device_name``): NVML queries the driver without creating
    a CUDA context and is safe across fork."""
    gpu = gpu_status()
    if gpu.get("available"):
        return {"cuda": True, "device": gpu["name"]}
    return {"cuda": False, "device": "CPU (no NVIDIA GPU visible)"}


def start_heartbeat(queue: str) -> None:
    """Publish this worker's liveness (and the GPU it can see) every few seconds."""
    device = worker_device() if queue == "vision" else None
    started = time.time()

    def loop() -> None:
        while True:
            beat = {
                "queue": queue,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started_at": started,
                "ts": time.time(),
                "device": device,
                "gpu": gpu_status() if queue == "vision" else None,
            }
            try:
                _redis().set(f"mv:hb:{queue}", json.dumps(beat), ex=HEARTBEAT_TTL_S)
            except Exception:  # noqa: BLE001 - Redis down: health checks report it
                log.debug("heartbeat failed", exc_info=True)
            time.sleep(HEARTBEAT_S)

    threading.Thread(target=loop, daemon=True, name=f"heartbeat-{queue}").start()


def heartbeats() -> dict[str, dict | None]:
    out: dict[str, dict | None] = {}
    for q in ("vision", "llm"):
        try:
            raw = _redis().get(f"mv:hb:{q}")
            out[q] = json.loads(raw) if raw else None
        except Exception:  # noqa: BLE001
            out[q] = None
    return out


def gpu_snapshot() -> dict:
    """NVML in this process when possible, else the vision worker's latest measurement (marked with its age)."""
    local = gpu_status()
    if local.get("available"):
        return {**local, "source": "api process"}
    hb = heartbeats().get("vision") or {}
    gpu = hb.get("gpu") or {}
    if gpu.get("available"):
        return {
            **gpu,
            "source": "vision worker",
            "age_s": round(time.time() - gpu.get("measured_at", time.time()), 1),
        }
    return {
        "available": False,
        "reason": gpu.get("reason") or local.get("reason") or "no GPU measurement available",
    }


# --------------------------------------------------------------------------- latency


def record_latency(kind: str, runtime_ms: float, tokens: int = 0) -> None:
    from app.core.config import get_settings

    if get_settings().is_test:
        return
    try:
        r = _redis()
        r.lpush(
            f"mv:lat:{kind}", json.dumps({"ms": round(runtime_ms, 1), "tokens": tokens, "ts": time.time()})
        )
        r.ltrim(f"mv:lat:{kind}", 0, LATENCY_KEEP - 1)
    except Exception:  # noqa: BLE001 - telemetry must never break inference
        log.debug("latency record failed", exc_info=True)


def latency(kind: str) -> dict | None:
    try:
        rows = [json.loads(x) for x in _redis().lrange(f"mv:lat:{kind}", 0, LATENCY_KEEP - 1)]
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    ms = sorted(r["ms"] for r in rows)
    tok = [r for r in rows if r.get("tokens")]
    return {
        "n": len(ms),
        "median_ms": ms[len(ms) // 2],
        "p90_ms": ms[min(len(ms) - 1, int(len(ms) * 0.9))],
        "last_ms": rows[0]["ms"],
        "last_at": rows[0]["ts"],
        "tokens_per_s": round(sum(r["tokens"] for r in tok) / (sum(r["ms"] for r in tok) / 1000), 1)
        if tok
        else None,
    }
