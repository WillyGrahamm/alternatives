"""Hardware detection for active GPUs (matching Task Manager), CPU, and System RAM."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

GB = 1024 ** 3


@dataclass
class GpuDevice:
    name: str
    vendor: str
    vram_total_gb: float
    vram_free_gb: float | None = None
    backend: str = "system"
    device_id: str = ""
    is_integrated: bool = False
    source: str = "devicemap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareSnapshot:
    cpu_name: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_gb: float
    ram_available_gb: float
    ram_used_gb: float
    gpus: list[GpuDevice] = field(default_factory=list)
    primary_gpu: GpuDevice | None = None
    recommended_backend: str = "cpu"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_name": self.cpu_name,
            "cpu_cores_physical": self.cpu_cores_physical,
            "cpu_cores_logical": self.cpu_cores_logical,
            "ram_total_gb": round(self.ram_total_gb, 2),
            "ram_available_gb": round(self.ram_available_gb, 2),
            "ram_used_gb": round(self.ram_used_gb, 2),
            "gpus": [g.to_dict() for g in self.gpus],
            "primary_gpu": self.primary_gpu.to_dict() if self.primary_gpu else None,
            "recommended_backend": self.recommended_backend,
            "notes": self.notes,
        }


def _infer_vendor(name: str) -> str:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low or "quadro" in low:
        return "NVIDIA"
    if "amd" in low or "radeon" in low or "ati " in low:
        return "AMD"
    if "intel" in low or "arc" in low or "uhd" in low or "iris" in low:
        return "Intel"
    if any(tok in low for tok in ("microsoft basic", "virtual", "vmware", "parallels", "basicdisplay", "tsddd")):
        return "Virtual"
    return "Unknown"


def _is_likely_igpu(name: str, vram_gb: float) -> bool:
    low = name.lower()
    if any(tok in low for tok in ("microsoft basic", "virtual", "vmware", "remote")):
        return True
    if "uhd graphics" in low or "iris" in low or "radeon(tm) graphics" in low:
        return True
    if "radeon" in low and vram_gb <= 2.1 and "rx " not in low:
        return True
    return False


def _read_windows_cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    return " ".join(val.split())
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _probe_nvidia_smi() -> list[GpuDevice]:
    devices: list[GpuDevice] = []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return devices
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx, name, total_mb, free_mb = parts[:4]
            try:
                total_gb = round(float(total_mb) / 1024.0, 2)
                free_gb = round(float(free_mb) / 1024.0, 2)
            except ValueError:
                continue
            devices.append(
                GpuDevice(
                    name=name,
                    vendor="NVIDIA",
                    vram_total_gb=total_gb,
                    vram_free_gb=free_gb,
                    backend="cuda",
                    device_id=f"cuda:{idx}",
                    is_integrated=False,
                    source="nvidia-smi",
                )
            )
    except (OSError, subprocess.SubprocessError):
        pass
    return devices


def _probe_llama_server_devices(llama_server_path: str | None) -> list[GpuDevice]:
    if not llama_server_path:
        return []
    exe = Path(llama_server_path)
    if not exe.exists():
        return []
    devices: list[GpuDevice] = []
    try:
        proc = subprocess.run(
            [str(exe), "--list-devices"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=6,
            cwd=str(exe.parent),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        pattern = re.compile(
            r"^\s*([A-Za-z]+\d+):\s*(.+?)\s*\((\d+)\s*MiB(?:,\s*(\d+)\s*MiB\s*free)?\)",
            re.IGNORECASE,
        )
        for line in output.splitlines():
            m = pattern.match(line)
            if not m:
                continue
            dev_id, name, total_mib, free_mib = m.groups()
            total_gb = round(int(total_mib) / 1024.0, 2)
            free_gb = round(int(free_mib) / 1024.0, 2) if free_mib else None
            vendor = _infer_vendor(name)
            low_id = dev_id.lower()
            backend = (
                "cuda"
                if "cuda" in low_id
                else "vulkan"
                if "vulkan" in low_id
                else "rocm"
                if "rocm" in low_id or "hip" in low_id
                else "sycl"
                if "sycl" in low_id
                else "gpu"
            )
            devices.append(
                GpuDevice(
                    name=name.strip(),
                    vendor=vendor,
                    vram_total_gb=total_gb,
                    vram_free_gb=free_gb,
                    backend=backend,
                    device_id=dev_id,
                    is_integrated=_is_likely_igpu(name, total_gb),
                    source="llama-server",
                )
            )
    except (OSError, subprocess.SubprocessError):
        pass
    return devices


def _probe_active_windows_devicemap_gpus() -> list[GpuDevice]:
    """Read ONLY active display adapters loaded in current Windows boot (HARDWARE\\DEVICEMAP\\VIDEO)."""
    if os.name != "nt":
        return []
    devices: list[GpuDevice] = []
    seen_targets: set[str] = set()
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\VIDEO") as dm_key:
            _, val_count, _ = winreg.QueryInfoKey(dm_key)
            for idx in range(val_count):
                val_name, val_data, _ = winreg.EnumValue(dm_key, idx)
                if not val_name.startswith(r"\Device\Video") or not isinstance(val_data, str):
                    continue
                low_target = val_data.lower()
                if "basicdisplay" in low_target or "tsddd" in low_target:
                    continue

                # Convert '\Registry\Machine\...' -> HKLM relative subkey
                prefix = "\\registry\\machine\\"
                if not low_target.startswith(prefix):
                    continue
                rel_key = val_data[len(prefix) :]
                # Deduplicate multiple outputs (\0000, \0001, ...) belonging to the same GPU adapter GUID
                adapter_group = rel_key.rsplit("\\", 1)[0].lower()
                if adapter_group in seen_targets:
                    continue

                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rel_key) as vkey:
                        name = ""
                        for field_name in ("DriverDesc", "HardwareInformation.AdapterString"):
                            try:
                                val, _ = winreg.QueryValueEx(vkey, field_name)
                                if isinstance(val, bytes):
                                    val = val.decode("utf-16le", errors="ignore").rstrip("\x00")
                                if isinstance(val, str) and val.strip():
                                    name = val.strip()
                                    break
                            except OSError:
                                continue
                        if not name:
                            continue

                        vram_bytes = 0
                        for mem_field in (
                            "HardwareInformation.qwMemorySize",
                            "HardwareInformation.MemorySize",
                        ):
                            try:
                                raw, _ = winreg.QueryValueEx(vkey, mem_field)
                                if isinstance(raw, bytes):
                                    raw = int.from_bytes(raw[:8].ljust(8, b"\x00"), "little")
                                if isinstance(raw, int) and raw > 0:
                                    vram_bytes = raw
                                    break
                            except OSError:
                                continue

                        vendor = _infer_vendor(name)
                        if vendor == "Virtual":
                            continue
                        seen_targets.add(adapter_group)
                        vram_gb = round(vram_bytes / GB, 2) if vram_bytes else 0.0
                        backend = "cuda" if vendor == "NVIDIA" else "vulkan"
                        devices.append(
                            GpuDevice(
                                name=name,
                                vendor=vendor,
                                vram_total_gb=vram_gb,
                                vram_free_gb=None,
                                backend=backend,
                                device_id=val_name,
                                is_integrated=_is_likely_igpu(name, vram_gb),
                                source="active-devicemap",
                            )
                        )
                except OSError:
                    continue
    except OSError:
        pass
    return devices


def _dedupe_gpus(devices: list[GpuDevice]) -> list[GpuDevice]:
    seen: dict[str, GpuDevice] = {}
    priority = {"llama-server": 3, "nvidia-smi": 2, "active-devicemap": 1}
    for dev in devices:
        key = re.sub(r"\s+", " ", dev.name.lower()).strip()
        existing = seen.get(key)
        if existing is None:
            seen[key] = dev
        elif priority.get(dev.source, 0) > priority.get(existing.source, 0):
            if dev.vram_total_gb <= 0 and existing.vram_total_gb > 0:
                dev.vram_total_gb = existing.vram_total_gb
            seen[key] = dev
    result = list(seen.values())
    result.sort(
        key=lambda g: (not g.is_integrated, g.vram_total_gb),
        reverse=True,
    )
    return result


def detect_hardware(llama_server_path: str | None = None) -> HardwareSnapshot:
    """Detect active GPU(s) matching Windows Task Manager, plus CPU & System RAM."""
    vm = psutil.virtual_memory()
    cpu_name = _read_windows_cpu_name()
    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    logical = psutil.cpu_count(logical=True) or physical

    notes: list[str] = []
    llama_gpus = _probe_llama_server_devices(llama_server_path)
    nvidia_gpus = _probe_nvidia_smi()
    active_gpus = _probe_active_windows_devicemap_gpus()

    gpus = _dedupe_gpus([*llama_gpus, *nvidia_gpus, *active_gpus])

    if not gpus:
        notes.append("No active GPU detected directly; using System RAM.")

    primary = gpus[0] if gpus else None
    recommended_backend = "cpu"
    if primary:
        if primary.vendor == "NVIDIA":
            recommended_backend = "cuda" if primary.backend == "cuda" else "vulkan"
        elif primary.vendor in ("AMD", "Intel"):
            recommended_backend = "vulkan"
        else:
            recommended_backend = primary.backend or "vulkan"

    return HardwareSnapshot(
        cpu_name=cpu_name,
        cpu_cores_physical=physical,
        cpu_cores_logical=logical,
        ram_total_gb=vm.total / GB,
        ram_available_gb=vm.available / GB,
        ram_used_gb=vm.used / GB,
        gpus=gpus,
        primary_gpu=primary,
        recommended_backend=recommended_backend,
        notes=notes,
    )
