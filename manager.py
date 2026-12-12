#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Malte Dreyer
# SPDX-License-Identifier: MIT
"""
LLM Manager
================
Gradio-based management UI for vLLM deployments on any Linux system
with NVIDIA GPUs.

Supports:
- Automatic GPU discovery (nvidia-smi)
- Any number and mix of NVIDIA GPUs
- NVLink detection for tensor parallelism recommendations

Security features:
- Binds to localhost only (SSH tunnel required)
- No Google Fonts (GDPR-friendly)
- No analytics
- Standard Gradio session management

Runs on any Linux host with NVIDIA GPUs.
Version: 1.3.0
"""

__version__ = "1.3.0"

import gradio as gr
import docker
import hashlib
import json
import yaml
import os
import re
import secrets
import shlex
import subprocess
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict, field, fields

# =============================================================================
# Configuration
# =============================================================================

# Default installation directory. install.sh and the systemd unit override it
# through LLM_MANAGER_CONFIG_DIR; this is the value used when they do not.
DEFAULT_INSTALL_DIR = "/opt/gpu-llm-manager"


def _default_config_dir() -> str:
    """Fallback configuration directory when LLM_MANAGER_CONFIG_DIR is unset.

    A regular installation (install.sh, systemd unit) always sets the variable.
    The fallback keeps the manager usable when it is started by hand: the
    directory holding this file wins if it already carries a config.json, so a
    deployment under a custom path is found without extra configuration.
    """
    here = Path(__file__).resolve().parent
    if (here / "config.json").is_file():
        return str(here)
    return str(DEFAULT_INSTALL_DIR)


CONFIG_DIR = Path(os.environ.get("LLM_MANAGER_CONFIG_DIR") or _default_config_dir())
CONFIG_FILE = CONFIG_DIR / "config.json"
LITELLM_CONFIG = CONFIG_DIR / "litellm-config.yaml"
CADDYFILE = CONFIG_DIR / "Caddyfile"

# HuggingFace model cache - persistent storage for models
HF_CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", "/var/lib/llm-cache"))

DOCKER_NETWORK = "llm-network"

# Default image versions (can be overridden in the config)
DEFAULT_VLLM_IMAGE = "vllm/vllm-openai:v0.35.0"
DEFAULT_VLLM_OMNI_IMAGE = "vllm/vllm-omni:v0.34.0"
DEFAULT_LITELLM_IMAGE = "ghcr.io/berriai/litellm:v1.113.1"
DEFAULT_LITELLM_DB_IMAGE = "ghcr.io/berriai/litellm-database:v1.113.1"
DEFAULT_CADDY_IMAGE = "caddy:2.11.9"

# Manager label for Docker containers (used for discovery and cleanup)
MANAGER_LABEL = "gpu-llm-manager"

# Gradio server settings
SERVER_HOST = os.environ.get("GRADIO_HOST", "127.0.0.1")  # localhost only!
SERVER_PORT = int(os.environ.get("GRADIO_PORT", "7860"))


# =============================================================================
# GPU discovery
# =============================================================================

@dataclass
class GPUInfo:
    """Information about a single GPU."""
    index: int
    name: str
    memory_mb: int
    driver_version: str
    uuid: str
    
    @property
    def memory_gb(self) -> int:
        return self.memory_mb // 1024
    
    @property
    def short_name(self) -> str:
        """Short name without the 'NVIDIA' prefix."""
        return self.name.replace("NVIDIA ", "").replace("Tesla ", "")


@dataclass
class NVLinkPair:
    """NVLink connection between two GPUs."""
    gpu_a: int
    gpu_b: int
    link_count: int  # Number of NVLink connections


class GPUDiscovery:
    """Discovers the available NVIDIA GPUs and their topology."""
    
    _instance = None
    _detected: bool = False
    
    @classmethod
    def instance(cls) -> "GPUDiscovery":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def __init__(self):
        # Instance attributes (not class attributes!)
        self._gpus: List[GPUInfo] = []
        self._nvlink_pairs: List[NVLinkPair] = []
        self._system_ram_gb: int = 0
        
        if not GPUDiscovery._detected:
            self._detect()
            GPUDiscovery._detected = True
    
    def _detect(self) -> None:
        """Discovers GPUs via nvidia-smi."""
        self._gpus = []
        self._nvlink_pairs = []
        
        # WSL2: nvidia-smi lives in /usr/lib/wsl/lib/, not on the default PATH
        wsl_lib = "/usr/lib/wsl/lib"
        if os.path.isdir(wsl_lib) and wsl_lib not in os.environ.get("PATH", ""):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + wsl_lib
        
        # Determine system RAM
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        self._system_ram_gb = int(line.split()[1]) // (1024 * 1024)
                        break
        except (OSError, ValueError):
            self._system_ram_gb = 16  # Fallback
        
        # GPU discovery
        try:
            result = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,name,memory.total,driver_version,uuid",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10
            )
            
            if result.returncode != 0:
                print(f"⚠️  nvidia-smi Fehler: {result.stderr}")
                return
            
            for line in result.stdout.strip().split("\n"):
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    self._gpus.append(GPUInfo(
                        index=int(parts[0]),
                        name=parts[1],
                        memory_mb=int(float(parts[2])),
                        driver_version=parts[3],
                        uuid=parts[4]
                    ))
        
        except FileNotFoundError:
            print("⚠️  nvidia-smi nicht gefunden — keine GPU-Erkennung möglich")
        except subprocess.TimeoutExpired:
            print("⚠️  nvidia-smi Timeout")
        except Exception as e:
            print(f"⚠️  GPU-Erkennung fehlgeschlagen: {e}")
        
        # Detect NVLink topology
        if len(self._gpus) > 1:
            self._detect_nvlink()
    
    def _detect_nvlink(self) -> None:
        """Detects NVLink connections between GPUs."""
        try:
            result = subprocess.run(
                ["nvidia-smi", "topo", "-m"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode != 0:
                return
            
            lines = result.stdout.strip().split("\n")
            if not lines:
                return
            
            # Find the header row (contains "GPU0" or "GPU 0")
            header_idx = -1
            for i, line in enumerate(lines):
                if re.match(r'\s*(GPU\d|Legend)', line):
                    header_idx = i
                    break
            
            if header_idx < 0:
                return
            
            # Parse the topology matrix
            gpu_indices = [gpu.index for gpu in self._gpus]
            for line in lines[header_idx:]:
                line = line.strip()
                if not line or line.startswith("Legend"):
                    break
                
                # GPU row: "GPU0  X  NV12 NV12 ..."  or  "GPU 0  X  NV12 ..."
                match = re.match(r'GPU\s*(\d+)', line)
                if not match:
                    continue
                
                gpu_a = int(match.group(1))
                if gpu_a not in gpu_indices:
                    continue
                
                # Parse the cells after the GPU label
                # Split everything after "GPU<N>"
                rest = re.sub(r'^GPU\s*\d+\s*', '', line)
                cells = rest.split()
                
                for j, cell in enumerate(cells):
                    # NVLink: "NV12", "NV18", "NV1", etc.
                    nv_match = re.match(r'^NV(\d+)$', cell)
                    if nv_match:
                        link_count = int(nv_match.group(1))
                        gpu_b = j  # Column index = GPU index
                        if gpu_b in gpu_indices and gpu_a < gpu_b:
                            self._nvlink_pairs.append(NVLinkPair(gpu_a, gpu_b, link_count))
                    # NVSwitch (DGX): "NVB" or "NVSWITCH"
                    elif cell.startswith("NVB") or "NVSWITCH" in cell.upper():
                        gpu_b = j
                        if gpu_b in gpu_indices and gpu_a < gpu_b:
                            self._nvlink_pairs.append(NVLinkPair(gpu_a, gpu_b, 18))  # NVSwitch = max bandwidth
                            
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass  # NVLink detection is optional
        except Exception as e:
            print(f"⚠️  NVLink-Erkennung übersprungen: {e}")
    
    @property
    def gpus(self) -> List[GPUInfo]:
        return self._gpus
    
    @property
    def total_gpus(self) -> int:
        return len(self._gpus)
    
    @property
    def has_nvlink(self) -> bool:
        return len(self._nvlink_pairs) > 0
    
    @property
    def nvlink_pairs(self) -> List[NVLinkPair]:
        return self._nvlink_pairs
    
    @property
    def system_ram_gb(self) -> int:
        return self._system_ram_gb
    
    def get_gpu(self, index: int) -> Optional[GPUInfo]:
        """Returns the GPU info for a given index."""
        for gpu in self._gpus:
            if gpu.index == index:
                return gpu
        return None
    
    def get_min_gpu_memory_gb(self) -> int:
        """Returns the smallest GPU memory size (conservative for planning)."""
        if not self._gpus:
            return 0
        return min(g.memory_gb for g in self._gpus)
    
    
    @property
    def is_heterogeneous(self) -> bool:
        """True if the GPUs have differing VRAM sizes."""
        if len(self._gpus) <= 1:
            return False
        vram_sizes = {g.memory_gb for g in self._gpus}
        return len(vram_sizes) > 1
    
    @property
    def gpu_types_summary(self) -> Dict[str, List["GPUInfo"]]:
        """Groups GPUs by type and VRAM size."""
        gpu_types: Dict[str, List[GPUInfo]] = {}
        for gpu in self._gpus:
            key = f"{gpu.short_name} ({gpu.memory_gb} GB)"
            if key not in gpu_types:
                gpu_types[key] = []
            gpu_types[key].append(gpu)
        return gpu_types
    
    
    def get_recommended_shm_size(self) -> str:
        """Computes the recommended shared memory size for Docker."""
        ram = self._system_ram_gb
        if ram >= 512:
            return "32g"
        elif ram >= 128:
            return "16g"
        elif ram >= 64:
            return "8g"
        else:
            return "4g"
    
    def get_system_summary(self) -> str:
        """Returns a human-readable summary of the system."""
        if not self._gpus:
            return "Keine NVIDIA-GPUs erkannt"
        
        # Group GPUs by type
        parts = []
        for gpu_type, gpus in self.gpu_types_summary.items():
            parts.append(f"{len(gpus)}× {gpu_type}")
        
        summary = " + ".join(parts)
        if self.has_nvlink:
            summary += " [NVLink]"
        if self.is_heterogeneous:
            summary += " (verschiedene GPUs)"
        
        return summary
    
    def are_gpus_nvlink_connected(self, gpu_ids: List[int]) -> bool:
        """Checks whether all GPUs in the list are connected via NVLink."""
        if len(gpu_ids) <= 1:
            return True
        
        for i, gpu_a in enumerate(gpu_ids):
            for gpu_b in gpu_ids[i+1:]:
                a, b = min(gpu_a, gpu_b), max(gpu_a, gpu_b)
                if not any(p.gpu_a == a and p.gpu_b == b for p in self._nvlink_pairs):
                    return False
        return True


# Global GPU discovery instance (initialised on import/startup)
gpu_discovery = GPUDiscovery.instance()

# Derived constants (backwards compatibility)
TOTAL_GPUS = gpu_discovery.total_gpus
GPU_MEMORY_GB = gpu_discovery.get_min_gpu_memory_gb() if gpu_discovery.total_gpus > 0 else 0


# =============================================================================
# MIG partition management (Multi-Instance GPU)
# =============================================================================

@dataclass
class MIGInstance:
    """A single MIG GPU instance."""
    gpu_index: int          # Physical GPU (0-7)
    gi_id: int              # GPU instance ID
    ci_id: int              # Compute instance ID
    profile: str            # e.g. "1g.23gb"
    memory_gb: int          # e.g. 23
    uuid: str               # MIG UUID (MIG-xxxx-...)
    device_id: str          # Docker device ID: "0:0" (gpu_index:gi_id)
    assigned_model: str = "" # Name of the assigned model, or ""


# MIG presets: generated dynamically from the available GPU profiles
# Static presets as a fallback


# Uniform message for an nvidia-smi call that runs into a timeout. Background:
# child processes stuck in the driver's D state survive SIGKILL. Full
# protection is NOT achievable from user space - subprocess.run can still
# block in the final reap wait. The goal is therefore that core functions and
# the UI stay usable and that the reason for the failure is reported clearly.
#
TIMEOUT_MSG = "GPU-Abfrage nicht möglich — Treiber reagiert nicht"

# Overall budget for restore_mig_config across all GPUs.
MIG_RESTORE_BUDGET_SECONDS = 120


def get_mig_presets_for_gpu(gpu_index: int) -> List[dict]:
    """Returns the MIG presets that fit a given GPU, based on its available profiles."""
    try:
        # Fetch the available profiles from nvidia-smi
        result = subprocess.run(
            ["nvidia-smi", "mig", "-i", str(gpu_index), "-lgip"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return []
        
        # Parse profiles
        available_profiles = set()
        for line in result.stdout.splitlines():
            match = re.search(r'MIG\s+(\d+g\.\d+gb\S*)', line)
            if match:
                available_profiles.add(match.group(1))
        
        if not available_profiles:
            return []
        
        # Generate presets: every possible even split
        presets = []
        for profile in sorted(available_profiles, key=lambda p: int(re.search(r'(\d+)g\.', p).group(1))):
            # Read the maximum instance count from the nvidia-smi output
            max_instances = 0
            for line in result.stdout.splitlines():
                if profile in line:
                    nums = re.findall(r'(\d+)/(\d+)', line)
                    if nums:
                        max_instances = int(nums[0][1])
                        break
            
            if max_instances == 0:
                continue
            
            # Extract the memory size from the profile name
            mem_match = re.search(r'\.(\d+)gb', profile)
            mem_gb = int(mem_match.group(1)) if mem_match else 0
            
            for count in range(max_instances, 0, -1):
                label = f"{count}× {profile} ({count}× {mem_gb} GB)"
                presets.append({
                    "label": label,
                    "profiles": [profile] * count
                })
        
        return presets
    except subprocess.TimeoutExpired:
        print(f"⚠️  MIG-Preset-Erkennung GPU {gpu_index}: {TIMEOUT_MSG}")
        return []
    except Exception as e:
        print(f"MIG-Preset-Erkennung fehlgeschlagen für GPU {gpu_index}: {e}")
        return []


class MIGManager:
    """Manages MIG partitions through nvidia-smi."""
    
    def __init__(self):
        self._mig_config: Dict[int, List[str]] = {}  # gpu_index -> [profile_names] for persistence
    
    def is_mig_supported(self) -> bool:
        """Checks whether at least one GPU supports MIG (Ampere and newer: A100, H100, B200, ...)."""
        for gpu in gpu_discovery.gpus:
            name_lower = gpu.name.lower()
            if any(x in name_lower for x in ("a100", "a30", "h100", "h200", "b100", "b200", "gb200")):
                return True
        return False
    
    def get_mig_status(self, gpu_index: int) -> dict:
        """
        Returns the MIG status of a GPU.
        Returns: {"supported": bool, "enabled": bool, "instances": List[MIGInstance]}
        """
        result = {"supported": False, "enabled": False, "instances": []}
        
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-i", str(gpu_index),
                 "--query-gpu=mig.mode.current", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10
            )
            if proc.returncode == 0:
                mode = proc.stdout.strip().lower()
                result["supported"] = mode != "[not supported]" and mode != "[n/a]"
                result["enabled"] = mode == "enabled"
        except subprocess.TimeoutExpired:
            # No silent failure: the state stays "unknown", the caller sees
            # supported/enabled=False and the reason is in the log.
            print(f"⚠️  MIG-Status GPU {gpu_index}: {TIMEOUT_MSG}")
            result["timeout"] = True
        except Exception:
            pass
        
        if result["enabled"]:
            result["instances"] = self._list_instances(gpu_index)
        
        return result
    
    def get_all_mig_status(self) -> Dict[int, dict]:
        """Returns the MIG status of all GPUs."""
        statuses = {}
        for gpu in gpu_discovery.gpus:
            statuses[gpu.index] = self.get_mig_status(gpu.index)
        return statuses
    
    
    def _list_instances(self, gpu_index: int) -> List[MIGInstance]:
        """Lists the active MIG instances on a GPU."""
        instances = []
        try:
            # List GPU instances
            proc = subprocess.run(
                ["nvidia-smi", "mig", "-i", str(gpu_index), "-lgi"],
                capture_output=True, text=True, timeout=10
            )
            if proc.returncode != 0:
                return instances
            
            gi_list = []
            for line in proc.stdout.split("\n"):
                # Parse: | 0  MIG 1g.23gb  19  13  6:1 |
                if "|" in line and "MIG" in line:
                    match = re.search(
                        r'(\d+)\s+MIG\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+:\d+)',
                        line
                    )
                    if match:
                        gi_list.append({
                            "gpu": int(match.group(1)),
                            "profile": match.group(2),
                            "profile_id": int(match.group(3)),
                            "gi_id": int(match.group(4)),
                        })
            
            # Fetch UUIDs via nvidia-smi -L
            uuid_proc = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True, text=True, timeout=10
            )
            uuid_map = {}  # (gpu_index, device_index) -> UUID
            if uuid_proc.returncode == 0:
                current_gpu = -1
                device_idx = 0
                for line in uuid_proc.stdout.split("\n"):
                    if line.startswith("GPU "):
                        match = re.match(r'GPU (\d+):', line)
                        if match:
                            current_gpu = int(match.group(1))
                            device_idx = 0
                    elif "MIG" in line and current_gpu == gpu_index:
                        uuid_match = re.search(r'UUID:\s+(MIG-\S+)\)', line)
                        if uuid_match:
                            uuid_map[device_idx] = uuid_match.group(1)
                            device_idx += 1
            
            for idx, gi in enumerate(gi_list):
                profile = gi["profile"]
                # Extract the memory size from the profile name (e.g. "1g.23gb" -> 23)
                mem_match = re.search(r'\.(\d+)gb', profile)
                memory_gb = int(mem_match.group(1)) if mem_match else 0
                
                uuid = uuid_map.get(idx, "")
                # Docker device ID = gpu_index:device_index (consecutive 0,1,2,...)
                # NOT gpu_index:instance_id (which can have gaps: 3,4,5,6)
                device_id = f"{gpu_index}:{idx}"
                
                instances.append(MIGInstance(
                    gpu_index=gpu_index,
                    gi_id=gi["gi_id"],
                    ci_id=0,  # Default CI
                    profile=profile,
                    memory_gb=memory_gb,
                    uuid=uuid,
                    device_id=device_id,
                ))
        except subprocess.TimeoutExpired:
            print(f"⚠️  MIG Instanz-Abfrage GPU {gpu_index}: {TIMEOUT_MSG}")
        except Exception as e:
            print(f"MIG Instanz-Abfrage fehlgeschlagen für GPU {gpu_index}: {e}")
        
        return instances
    
    def get_all_instances(self) -> List[MIGInstance]:
        """Lists all active MIG instances across all GPUs."""
        all_instances = []
        for gpu in gpu_discovery.gpus:
            status = self.get_mig_status(gpu.index)
            if status["enabled"]:
                all_instances.extend(status["instances"])
        return all_instances
    
    def get_free_instances(self, config_mgr) -> List[MIGInstance]:
        """Returns the MIG instances that are not assigned to a model."""
        all_instances = self.get_all_instances()
        
        # Collect the assigned MIG devices
        assigned_devices = set()
        for model in config_mgr.get_all_models():
            if model.mig_device:
                assigned_devices.add(model.mig_device)
        
        free = []
        for inst in all_instances:
            if inst.device_id not in assigned_devices:
                free.append(inst)
            else:
                # Assign model names
                for model in config_mgr.get_all_models():
                    if model.mig_device == inst.device_id:
                        inst.assigned_model = model.name
                        break
        
        return free
    
    def enable_mig(self, gpu_index: int) -> Tuple[bool, str]:
        """Enables MIG mode on a GPU. Requires a GPU reset."""
        try:
            # Enable MIG
            proc = subprocess.run(
                ["nvidia-smi", "-i", str(gpu_index), "-mig", "1"],
                capture_output=True, text=True, timeout=30
            )
            if proc.returncode != 0:
                return False, f"MIG-Aktivierung fehlgeschlagen: {proc.stderr.strip()}"
            
            # GPU reset: several attempts with increasing aggressiveness
            reset = subprocess.run(
                ["nvidia-smi", "-i", str(gpu_index), "-r"],
                capture_output=True, text=True, timeout=30
            )
            if reset.returncode != 0:
                # Attempt 2: toggle persistence mode off and on
                subprocess.run(["nvidia-smi", "-i", str(gpu_index), "-pm", "0"],
                    capture_output=True, text=True, timeout=30)
                reset = subprocess.run(
                    ["nvidia-smi", "-i", str(gpu_index), "-r"],
                    capture_output=True, text=True, timeout=30)
                subprocess.run(["nvidia-smi", "-i", str(gpu_index), "-pm", "1"],
                    capture_output=True, text=True, timeout=30)
            
            if reset.returncode != 0:
                # Attempt 3: stop nvidia-persistenced briefly
                subprocess.run(["systemctl", "stop", "nvidia-persistenced"],
                    capture_output=True, text=True, timeout=30)
                import time
                time.sleep(1)
                reset = subprocess.run(
                    ["nvidia-smi", "-i", str(gpu_index), "-r"],
                    capture_output=True, text=True, timeout=30)
                subprocess.run(["systemctl", "start", "nvidia-persistenced"],
                    capture_output=True, text=True, timeout=30)
            
            if reset.returncode != 0:
                # Check whether the change is pending
                check = subprocess.run(
                    ["nvidia-smi", "-i", str(gpu_index), 
                     "--query-gpu=mig.mode.current,mig.mode.pending", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=10)
                status = check.stdout.strip() if check.returncode == 0 else ""
                if "Enabled" in status.split(",")[0]:
                    return True, f"MIG auf GPU {gpu_index} aktiviert"
                return False, (f"MIG auf GPU {gpu_index} steht auf \'pending\' — GPU-Reset fehlgeschlagen.\n"
                    f"Bei PCIe-GPUs (z.B. A100 PCIe) ist oft ein Reboot nötig:\n"
                    f"  1. Alle GPU-Container stoppen\n"
                    f"  2. sudo reboot\n"
                    f"  3. Nach Reboot im MIG-Tab Partitionen erstellen")
            
            return True, f"MIG auf GPU {gpu_index} aktiviert (GPU-Reset durchgeführt)"
        except subprocess.TimeoutExpired:
            return False, (f"{TIMEOUT_MSG} — MIG-Aktivierung auf GPU {gpu_index} "
                           f"abgebrochen. Kein automatischer Wiederholungsversuch; "
                           f"Zustand mit 'nvidia-smi -i {gpu_index} -q' prüfen.")
        except Exception as e:
            return False, f"Fehler: {str(e)}"
    
    def disable_mig(self, gpu_index: int) -> Tuple[bool, str]:
        """Disables MIG mode. Requires a GPU reset."""
        try:
            self.destroy_instances(gpu_index)
            
            proc = subprocess.run(
                ["nvidia-smi", "-i", str(gpu_index), "-mig", "0"],
                capture_output=True, text=True, timeout=30
            )
            if proc.returncode != 0:
                return False, f"MIG-Deaktivierung fehlgeschlagen: {proc.stderr.strip()}"
            
            # GPU reset with fallback strategy
            reset = subprocess.run(
                ["nvidia-smi", "-i", str(gpu_index), "-r"],
                capture_output=True, text=True, timeout=30)
            if reset.returncode != 0:
                subprocess.run(["nvidia-smi", "-i", str(gpu_index), "-pm", "0"],
                    capture_output=True, text=True, timeout=30)
                reset = subprocess.run(["nvidia-smi", "-i", str(gpu_index), "-r"],
                    capture_output=True, text=True, timeout=30)
                subprocess.run(["nvidia-smi", "-i", str(gpu_index), "-pm", "1"],
                    capture_output=True, text=True, timeout=30)
            if reset.returncode != 0:
                subprocess.run(["systemctl", "stop", "nvidia-persistenced"],
                    capture_output=True, text=True, timeout=30)
                import time
                time.sleep(1)
                reset = subprocess.run(["nvidia-smi", "-i", str(gpu_index), "-r"],
                    capture_output=True, text=True, timeout=30)
                subprocess.run(["systemctl", "start", "nvidia-persistenced"],
                    capture_output=True, text=True, timeout=30)
            if reset.returncode != 0:
                return False, (f"MIG auf GPU {gpu_index} steht auf \'pending disable\'.\n"
                    f"GPU-Reset fehlgeschlagen — Reboot erforderlich.")
            
            return True, f"MIG auf GPU {gpu_index} deaktiviert (GPU-Reset durchgeführt)"
        except subprocess.TimeoutExpired:
            return False, (f"{TIMEOUT_MSG} — MIG-Deaktivierung auf GPU {gpu_index} "
                           f"abgebrochen. Kein automatischer Wiederholungsversuch.")
        except Exception as e:
            return False, f"Fehler: {str(e)}"
    
    def create_instances(self, gpu_index: int, profiles: List[str]) -> Tuple[bool, str]:
        """
        Creates MIG instances from a list of profiles.
        Sorts the profiles automatically (largest first - an ordering
        constraint imposed by nvidia-smi).
        """
        if not profiles:
            return False, "Keine Profile angegeben"
        
        # Ordering: larger profiles first (7g > 4g > 3g > 2g > 1g)
        def profile_sort_key(p: str) -> int:
            match = re.match(r'(\d+)g', p)
            return -(int(match.group(1))) if match else 0
        
        sorted_profiles = sorted(profiles, key=profile_sort_key)
        profile_str = ",".join(sorted_profiles)
        
        try:
            # Delete the old instances first
            self.destroy_instances(gpu_index)
            
            # Create new instances (-C = create compute instances automatically)
            proc = subprocess.run(
                ["nvidia-smi", "mig", "-i", str(gpu_index), "-cgi", profile_str, "-C"],
                capture_output=True, text=True, timeout=30
            )
            if proc.returncode != 0:
                return False, f"MIG-Instanzen konnten nicht erstellt werden: {proc.stderr.strip()}"
            
            # Remember the configuration for persistence
            self._mig_config[gpu_index] = sorted_profiles
            
            # Count the results
            instances = self._list_instances(gpu_index)
            return True, f"{len(instances)} MIG-Instanzen auf GPU {gpu_index} erstellt: {profile_str}"
        except subprocess.TimeoutExpired:
            return False, (f"{TIMEOUT_MSG} — Anlegen der MIG-Instanzen auf GPU "
                           f"{gpu_index} abgebrochen.")
        except Exception as e:
            return False, f"Fehler: {str(e)}"
    
    def destroy_instances(self, gpu_index: int) -> Tuple[bool, str]:
        """Deletes all MIG instances on a GPU."""
        try:
            # Delete compute instances
            subprocess.run(
                ["nvidia-smi", "mig", "-i", str(gpu_index), "-dci"],
                capture_output=True, text=True, timeout=30
            )
            # Delete GPU instances
            proc = subprocess.run(
                ["nvidia-smi", "mig", "-i", str(gpu_index), "-dgi"],
                capture_output=True, text=True, timeout=30
            )
            
            self._mig_config.pop(gpu_index, None)
            
            if proc.returncode != 0 and "No GPU instances" not in proc.stderr:
                return False, f"Fehler beim Löschen: {proc.stderr.strip()}"
            
            return True, f"Alle MIG-Instanzen auf GPU {gpu_index} gelöscht"
        except subprocess.TimeoutExpired:
            return False, (f"{TIMEOUT_MSG} — Löschen der MIG-Instanzen auf GPU "
                           f"{gpu_index} abgebrochen.")
        except Exception as e:
            return False, f"Fehler: {str(e)}"
    
    def get_mig_overview(self, config_mgr) -> str:
        """Returns a human-readable overview of all GPUs and their MIG status."""
        lines = []
        lines.append("═" * 55)
        lines.append("  MIG-Partitionsübersicht")
        lines.append("═" * 55)
        
        if not self.is_mig_supported():
            lines.append("\n⚠️  Keine MIG-fähigen GPUs erkannt")
            lines.append("   MIG erfordert NVIDIA Ampere+ (A100, H100, B200, ...)")
            return "\n".join(lines)
        
        for gpu in gpu_discovery.gpus:
            status = self.get_mig_status(gpu.index)
            
            if not status["supported"]:
                lines.append(f"\nGPU {gpu.index}: {gpu.short_name} ({gpu.memory_gb} GB)")
                lines.append("   MIG: Nicht unterstützt")
                continue
            
            if status["enabled"]:
                lines.append(f"\nGPU {gpu.index}: {gpu.short_name} ({gpu.memory_gb} GB)  MIG: ✅ Aktiv")
                instances = status["instances"]
                if instances:
                    # Determine assignments
                    assigned = {}
                    for model in config_mgr.get_all_models():
                        if model.mig_device:
                            assigned[model.mig_device] = model.name
                    
                    for inst in instances:
                        model_name = assigned.get(inst.device_id, "(frei)")
                        icon = "🔴" if model_name != "(frei)" else "🟢"
                        lines.append(f"   {icon} MIG {inst.device_id}  {inst.profile}  ({inst.memory_gb} GB)  → {model_name}")
                else:
                    lines.append("   (Keine Instanzen erstellt — Profile konfigurieren)")
            else:
                # Check whether the GPU is occupied by models
                gpu_models = []
                for model in config_mgr.get_all_models():
                    if gpu.index in model.gpu_ids and not model.mig_device:
                        gpu_models.append(model.name)
                
                model_info = f" → {', '.join(gpu_models)}" if gpu_models else " (frei)"
                lines.append(f"\nGPU {gpu.index}: {gpu.short_name} ({gpu.memory_gb} GB)  MIG: ❌ Aus{model_info}")
        
        lines.append("\n" + "─" * 55)
        lines.append("ℹ️  MIG aktivieren: GPU auswählen → Aktion → Anwenden")
        lines.append("   MIG + TP>1 sind nicht kombinierbar")
        
        return "\n".join(lines)
    
    def save_mig_config(self, config_dir: Path) -> None:
        """Persists the current MIG configuration so it can be restored after a reboot."""
        config_file = config_dir / "mig_config.json"
        
        # Read the current configuration from the running system
        current = {}
        for gpu in gpu_discovery.gpus:
            status = self.get_mig_status(gpu.index)
            if status["enabled"] and status["instances"]:
                current[str(gpu.index)] = [inst.profile for inst in status["instances"]]
        
        with open(config_file, "w") as f:
            json.dump(current, f, indent=2)
    
    def restore_mig_config(self, config_dir: Path) -> Tuple[bool, str]:
        """Restores the MIG configuration from the saved config file."""
        config_file = config_dir / "mig_config.json"
        if not config_file.exists():
            return True, "Keine gespeicherte MIG-Konfiguration gefunden"
        
        try:
            with open(config_file) as f:
                saved = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            return False, f"MIG-Config konnte nicht geladen werden: {e}"
        
        # Overall time bracket around ALL sub-steps. A hanging GPU reset must not
        # delay the restore (and with it the service start) indefinitely;
        # remaining GPUs are skipped rather than waited for forever.
        #
        deadline = time.monotonic() + MIG_RESTORE_BUDGET_SECONDS
        results = []
        aborted = []
        for gpu_idx_str, profiles in saved.items():
            gpu_idx = int(gpu_idx_str)
            if time.monotonic() > deadline:
                aborted.append(str(gpu_idx))
                continue

            status = self.get_mig_status(gpu_idx)
            
            if not status["enabled"]:
                ok, msg = self.enable_mig(gpu_idx)
                if not ok:
                    results.append(f"GPU {gpu_idx}: MIG-Aktivierung fehlgeschlagen — {msg}")
                    continue
            
            if time.monotonic() > deadline:
                aborted.append(str(gpu_idx))
                continue

            ok, msg = self.create_instances(gpu_idx, profiles)
            results.append(f"GPU {gpu_idx}: {msg}")
        
        if aborted:
            results.append(f"⚠️  Zeitbudget von {MIG_RESTORE_BUDGET_SECONDS}s erschöpft — "
                           f"GPU {', '.join(aborted)} nicht wiederhergestellt. "
                           f"Manuell im MIG-Tab nachholen.")
        
        return True, "\n".join(results) if results else "Keine GPUs wiederherzustellen"


# Global MIG manager instance
mig_mgr = MIGManager()


# =============================================================================
# Model type system
# =============================================================================

# Model types (no enum - plain strings for JSON compatibility)
MODEL_TYPES = {
    "chat":             "Chat (Standard-LLM)",
    "embedding":        "Embedding",
    "reranker":         "Reranker / Scoring",
    "speech_to_text":   "Speech-to-Text (Batch)",
    "realtime_stt":     "Realtime STT (Streaming)",
    "vision":           "Vision-Language",
    "tts":              "Text-to-Speech",
    "image_generation": "Bildgenerierung (TTI)",
}

# Deprecated types -> migration to the new types
_DEPRECATED_TYPE_MAP = {
    "omni": "image_generation",  # Bare "omni" -> image generation as the default
}

# Type-specific defaults and configuration
MODEL_TYPE_DEFAULTS: Dict[str, dict] = {
    "chat": {
        # --enable-chunked-prefill / --enable-prefix-caching are engine defaults
        # as of the V1 engine, so they are not injected. Models that carry them
        # explicitly in extra_args keep working unchanged.
        "default_extra_args": "",
        "litellm_routing": True,
        "litellm_mode": None,
        "needs_host_port": False,
        "chat_capable": True,
        "image_recipe": None,
        "uses_omni_runtime": False,
    },
    "embedding": {
        "default_extra_args": "--runner pooling",
        "litellm_routing": True,
        "litellm_mode": "embedding",
        "needs_host_port": False,
        "chat_capable": False,
        "image_recipe": None,
        "uses_omni_runtime": False,
    },
    "reranker": {
        "default_extra_args": "--runner pooling",
        "litellm_routing": True,     # /v1/rerank is served by LiteLLM (hosted_vllm provider)
        "litellm_mode": "rerank",
        "needs_host_port": False,
        "chat_capable": False,
        "image_recipe": None,
        "uses_omni_runtime": False,
    },
    "speech_to_text": {
        "default_extra_args": "",
        "litellm_routing": False,         # LiteLLM bug: hosted_vllm needs vllm[audio] locally
        "litellm_mode": None,
        "needs_host_port": False,
        "chat_capable": False,
        "image_recipe": "whisper",
        "uses_omni_runtime": False,
    },
    "realtime_stt": {
        "default_extra_args": "",
        "default_env": {"VLLM_DISABLE_COMPILE_CACHE": "1"},
        "litellm_routing": False,
        "litellm_mode": None,
        "needs_host_port": False,
        "chat_capable": False,
        "image_recipe": "audio",
        "uses_omni_runtime": False,
    },
    "vision": {
        "default_extra_args": "",
        "litellm_routing": True,
        "litellm_mode": None,
        "needs_host_port": False,
        "chat_capable": True,
        "image_recipe": None,
        "uses_omni_runtime": False,
    },
    "tts": {
        "default_extra_args": "--enforce-eager",
        "litellm_routing": False,
        "litellm_mode": None,
        "needs_host_port": False,
        "chat_capable": False,
        "image_recipe": None,
        "uses_omni_runtime": True,
        "omni_stage_config": "qwen3_tts",
    },
    "image_generation": {
        "default_extra_args": "",
        "litellm_routing": False,
        "litellm_mode": None,
        "needs_host_port": False,
        "chat_capable": False,
        "image_recipe": None,
        "uses_omni_runtime": True,
    },
}

# Image recipes: additional pip packages per recipe name
# vLLM-Omni deploy configs (available in the Omni image under vllm_omni/deploy/)
OMNI_DEPLOY_CONFIGS = {
    "": "(Keine — manuell in Extra Args)",
    "qwen3_tts": "Qwen3 TTS",
    "voxtral_tts": "Voxtral TTS",
    "fish_qwen3_omni": "FishSpeech / Fish-S2-Pro",
    "cosyvoice3": "CosyVoice 3",
    "qwen2_5_omni": "Qwen2.5 Omni",
    "qwen3_omni_moe": "Qwen3 Omni MoE",
    "mimo_audio": "MIMO Audio",
    "bagel": "Bagel",
    "bagel_think": "Bagel Think",
    "glm_image": "GLM Image",
    "glm_tts": "GLM TTS",
    "voxcpm2": "VoxCPM 2",
    "qwen3_tts_high_concurrency": "Qwen3 TTS (High Concurrency)",
    "indextts2": "IndexTTS 2",
    "higgs_audio_v2": "Higgs Audio v2",
    "ming_flash_omni_tts": "MingFlash Omni TTS",
    # --- MOSS-TTS family (YAMLs live in the Omni image under vllm_omni/deploy/) ---
    "moss_tts": "MOSS TTS (v1.5 / 8B)",          # MossTTSDelayModel 8B, n_vq=32 - general-purpose voice clone
    "moss_ttsd": "MOSS TTSD (Dialog)",            # 8B, n_vq=16 - multi-speaker dialogue
    "moss_tts_realtime": "MOSS TTS Realtime",     # 1.7B, n_vq=16 - low latency
    "moss_tts_nano": "MOSS TTS Nano",
}


def _deploy_config_key(display_name: str) -> str:
    """Converts a deploy-config display name into its key."""
    for key, label in OMNI_DEPLOY_CONFIGS.items():
        if label == display_name:
            return key
    return ""


# Model types for which open access (/open/<n>/v1/*) can be enabled. All of
# them are routed through LiteLLM, so spend tracking and the path allowlist
# apply uniformly.
_OPEN_ACCESS_COMPATIBLE_TYPES = ("chat", "vision", "embedding", "reranker")

def _is_open_access_compatible(model_type: str) -> bool:
    """True if the model type supports open access."""
    return model_type in _OPEN_ACCESS_COMPATIBLE_TYPES

# Paths reachable through an open-access route (after the /open/<model> prefix
# has been stripped). Everything else answers 404.
OPEN_ACCESS_PATHS = ("/v1/chat/completions /v1/completions /v1/responses /v1/messages "
                     "/v1/embeddings /v1/rerank /v2/rerank /v1/models")


def _mask_secret(secret: str, show_chars: int = 4, reveal: bool = False) -> str:
    """Masks a secret string, showing only the beginning and the end.
    'sk-example1234abcd' -> 'sk-e...abcd'

    With reveal=True the full value is returned (for the global reveal toggle
    in the UI; temporary only, never persisted state).
    """
    if not secret:
        return "(nicht gesetzt)"
    if reveal:
        return secret
    if len(secret) <= show_chars * 2 + 3:
        return secret[:show_chars] + "..."
    return secret[:show_chars] + "..." + secret[-show_chars:]


def _mask_token_mid(token: str, reveal: bool = False) -> str:
    """Masks a token in table style, 'sk-12345678...abcd'.
    With reveal=True the full value is returned.
    Shared helper for every table masking.
    """
    if not token:
        return token
    if reveal:
        return token
    return f"{token[:12]}...{token[-4:]}" if len(token) > 16 else token

def _deploy_config_label(key: str) -> str:
    """Converts a deploy-config key into its display name."""
    return OMNI_DEPLOY_CONFIGS.get(key, "(Keine — manuell in Extra Args)")

# Directory of the vLLM-Omni deploy YAMLs inside the official image.
# The image copies the source tree to this fixed path, independent of the
# Python version. Only a fallback; DockerManager.resolve_omni_deploy_dir() finds the real location.
OMNI_DEPLOY_DIR_DEFAULT = "/app/vllm-omni/vllm_omni/deploy"

# Path at which an inline-maintained chat template is mounted in the container.
CHAT_TEMPLATE_CONTAINER_PATH = "/app/chat_template.jinja2"


def _image_tag(image: str) -> str:
    """Extracts the tag from an image string.

    Registry ports (``reg:5000/foo``) are ignored correctly because only the
    part after the last ``/`` is considered. Without a tag: ``latest``.
    """
    if not image:
        return "latest"
    last = image.rsplit("/", 1)[-1]
    if ":" in last:
        tag = last.rsplit(":", 1)[-1]
        return tag or "latest"
    return "latest"


def _image_repo(image: str) -> str:
    """Returns the repository part of an image string (without the tag)."""
    if not image:
        return ""
    head, sep, last = image.rpartition("/")
    if ":" in last:
        last = last.rsplit(":", 1)[0]
    return f"{head}{sep}{last}" if sep else last


def model_uses_omni_runtime(model) -> bool:
    """True if the model uses the vLLM-Omni runtime (TTS / image generation).

    Omni containers export their own ``vllm_omni:*`` metric family, which the
    token-based evaluations of the manager do not read.
    """
    type_defaults = MODEL_TYPE_DEFAULTS.get(getattr(model, "model_type", ""), {})
    return bool(type_defaults.get("uses_omni_runtime", False))


def _minor_line(tag: str) -> str:
    """Extracts the minor line from a version tag ('v0.27.0' -> '0.27')."""
    m = re.match(r'^v?(\d+)\.(\d+)', (tag or "").strip())
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def _model_needs_inline_chat_template(model) -> bool:
    """True if a Jinja2 template is mounted as a file for this model."""
    if getattr(model, "model_type", "") not in ("chat", "vision", "reranker"):
        return False
    tpl = (getattr(model, "chat_template", "") or "").strip()
    return bool(tpl) and ("{{" in tpl or "{%" in tpl)


IMAGE_RECIPES: Dict[str, dict] = {
    "audio": {
        "description": "vLLM + Audio-Abhängigkeiten (Realtime STT, Voxtral)",
        "pip_packages": [
            "mistral_common>=1.9.0",
            "librosa>=0.10.2",
            "soundfile>=0.12.1",
            "pydub>=0.25.1",
            "soxr",
        ],
        "tag_suffix": "audio",
    },
    "whisper": {
        "description": "vLLM + Audio-Abhängigkeiten (Batch STT, Qwen3-ASR)",
        "pip_packages": [
            "openai-whisper",
            "librosa>=0.10.2",
            "soundfile>=0.12.1",
            "pydub>=0.25.1",
            "soxr",
        ],
        "tag_suffix": "whisper",
    },
}

# Port range for directly exposed models
HOST_PORT_RANGE_START = 8100
HOST_PORT_RANGE_END = 8199


class ImageBuilder:
    """Builds and manages model-specific Docker images from recipes."""
    
    BUILDER_LABEL = "built-by"
    BUILDER_VALUE = "gpu-llm-manager"
    RECIPE_LABEL = "recipe"
    
    def __init__(self, docker_client):
        self.client = docker_client
    
    def get_recipe_image_name(self, recipe_name: str, base_image: str) -> str:
        """Returns the expected image name for a recipe."""
        if recipe_name not in IMAGE_RECIPES:
            return ""
        recipe = IMAGE_RECIPES[recipe_name]
        return f"vllm/vllm-openai:{_image_tag(base_image)}-{recipe['tag_suffix']}"
    
    def image_exists(self, image_name: str) -> bool:
        """Checks whether an image is present locally."""
        try:
            self.client.images.get(image_name)
            return True
        except docker.errors.ImageNotFound:
            return False
    
    def build_recipe(self, recipe_name: str, base_image: str) -> Tuple[bool, str]:
        """
        Builds an image from a recipe.

        Returns:
            (True, image_name) on success
            (False, error_message) on failure
        """
        if recipe_name not in IMAGE_RECIPES:
            return False, f"Unbekanntes Rezept: {recipe_name}"
        
        # Check whether the base image exists
        if not self.image_exists(base_image):
            return False, f"Basis-Image '{base_image}' nicht gefunden. Bitte erst 'Images ziehen'."
        
        recipe = IMAGE_RECIPES[recipe_name]
        target_image = self.get_recipe_image_name(recipe_name, base_image)
        
        pip_line = " ".join(f'"{p}"' for p in recipe["pip_packages"])
        dockerfile_content = (
            f"FROM {base_image}\n"
            # vLLM images ship a uv-managed virtualenv; fall back to pip for
            # images with a system Python.
            f"RUN (command -v uv >/dev/null 2>&1 && uv pip install --no-cache "
            f"--python \"$(command -v python3)\" {pip_line}) || "
            f"pip install --no-cache-dir --break-system-packages {pip_line}\n"
            f"LABEL {self.BUILDER_LABEL}={self.BUILDER_VALUE}\n"
            f"LABEL {self.RECIPE_LABEL}={recipe_name}\n"
        )
        
        import tempfile
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                dockerfile_path = os.path.join(tmpdir, "Dockerfile")
                with open(dockerfile_path, "w") as f:
                    f.write(dockerfile_content)
                
                print(f"📦 Baue Rezept-Image {target_image} ...")
                image, logs = self.client.images.build(
                    path=tmpdir,
                    tag=target_image,
                    rm=True,
                    forcerm=True,
                )
                print(f"   ✅ Image {target_image} gebaut")
                return True, target_image
                
        except Exception as e:
            return False, f"Build fehlgeschlagen: {str(e)}"
    
    def get_image_for_model_type(self, model_type: str, base_image: str) -> Tuple[str, bool]:
        """
        Returns the image name for a model type.
        Builds it automatically if needed.

        Returns:
            (image_name, was_built) - was_built=True if it was just built
        """
        type_defaults = MODEL_TYPE_DEFAULTS.get(model_type, {})
        recipe_name = type_defaults.get("image_recipe")
        
        if not recipe_name or recipe_name not in IMAGE_RECIPES:
            return base_image, False
        
        target_image = self.get_recipe_image_name(recipe_name, base_image)
        
        if self.image_exists(target_image):
            return target_image, False
        
        # Auto-build
        ok, result = self.build_recipe(recipe_name, base_image)
        if ok:
            return result, True
        else:
            return "", False
    
    def list_recipe_images(self) -> List[dict]:
        """Lists all recipe images built by the manager."""
        results = []
        try:
            images = self.client.images.list(
                filters={"label": f"{self.BUILDER_LABEL}={self.BUILDER_VALUE}"}
            )
            for img in images:
                tags = img.tags or []
                labels = img.labels or {}
                recipe = labels.get(self.RECIPE_LABEL, "unbekannt")
                size_gb = img.attrs.get("Size", 0) / (1024**3)
                created = img.attrs.get("Created", "")[:19].replace("T", " ")
                
                results.append({
                    "tags": tags,
                    "recipe": recipe,
                    "size_gb": size_gb,
                    "created": created,
                    "id": img.short_id,
                })
        except Exception as e:
            print(f"Fehler beim Auflisten der Rezept-Images: {e}")
        
        return results
    
    def get_recipe_images_info(self) -> str:
        """Returns a human-readable overview of the recipe images."""
        lines = ["─" * 50, "📦 Rezept-Images (vom Manager gebaut)", "─" * 50]
        
        images = self.list_recipe_images()
        if not images:
            lines.append("  Keine Rezept-Images vorhanden")
            lines.append("  (werden automatisch beim ersten Modellstart gebaut)")
        else:
            for img in images:
                tag_str = ", ".join(img["tags"]) if img["tags"] else "(untagged)"
                lines.append(f"  ✅ {tag_str}")
                lines.append(f"     Rezept: {img['recipe']} | Größe: {img['size_gb']:.2f} GB | Gebaut: {img['created']}")
        
        lines.append("")
        lines.append("Verfügbare Rezepte:")
        for name, recipe in IMAGE_RECIPES.items():
            lines.append(f"  • {name}: {recipe['description']}")
            lines.append(f"    Pakete: {', '.join(recipe['pip_packages'])}")
        
        return "\n".join(lines)
    
    def cleanup_unused_images(self, active_images: List[str]) -> str:
        """Removes recipe images that are no longer referenced by any model."""
        images = self.list_recipe_images()
        removed = []
        kept = []
        
        for img in images:
            in_use = False
            for tag in img["tags"]:
                if tag in active_images:
                    in_use = True
                    break
            
            if in_use:
                kept.append(img["tags"][0] if img["tags"] else img["id"])
            else:
                try:
                    self.client.images.remove(img["id"], force=False)
                    removed.append(img["tags"][0] if img["tags"] else img["id"])
                except Exception as e:
                    kept.append(f"{img['id']} (Fehler: {e})")
        
        lines = []
        if removed:
            lines.append(f"✅ {len(removed)} nicht mehr benötigte Rezept-Images entfernt:")
            for r in removed:
                lines.append(f"   • {r}")
        if kept:
            lines.append(f"ℹ️  {len(kept)} Rezept-Images behalten (in Verwendung)")
        if not removed and not kept:
            lines.append("ℹ️  Keine Rezept-Images vorhanden")
        
        return "\n".join(lines)


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration of a single LLM model."""
    name: str
    hf_model_id: str
    gpu_ids: List[int]
    mig_device: str = ""             # MIG device ID, e.g. "0:0" (GPU:MIG instance)
    model_type: str = "chat"         # Model type (see MODEL_TYPES)
    quantization: str = "auto"
    max_model_len: int = 32768
    extra_args: str = ""
    chat_template: str = ""          # Path to a Jinja2 template, or "auto"
    litellm_extra: str = ""          # Extra LiteLLM parameters as YAML
    litellm_aliases: str = ""        # LiteLLM aliases as a YAML list
    vllm_version: str = ""           # Per-model vLLM version (Docker tag, empty = global default)
    image_override: str = ""         # Custom Docker image (overrides default + recipe)
    host_port: int = 0               # 0 = automatic/internal, >0 = fixed host port
    extra_env: str = ""              # Extra environment variables (KEY=VALUE per line)
    replicas: int = 1                # Number of replicas (load balancing via LiteLLM)
    open_access: bool = False        # Open-access route /open/<n>/v1/* (any bearer key)
    deploy_config: str = ""          # vLLM-Omni deploy config (e.g. "qwen3_tts")
    trust_remote_code: bool = False  # --trust-remote-code (security risk! only for models with custom code)
    watermark_mode: str = "off"      # Marking of AI-generated output: off | strict | managed
    is_omni: bool = False            # Superseded by model_type; read for config compatibility
    status: str = "stopped"
    container_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        # Migration: is_omni=True -> model_type="image_generation"
        if data.get("is_omni", False) and not data.get("model_type"):
            data = dict(data)  # Copy, so the original is not mutated
            data["model_type"] = "image_generation"
            data["is_omni"] = False
        
        # Migration: map deprecated model_types onto the current ones
        if data.get("model_type") in _DEPRECATED_TYPE_MAP:
            data = dict(data) if not isinstance(data, dict) else data
            data["model_type"] = _DEPRECATED_TYPE_MAP[data["model_type"]]
        
        # Filter unknown fields for backwards compatibility
        valid_fields = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)


@dataclass 
class AppConfig:
    """Main application configuration."""
    models: Dict[str, dict] = field(default_factory=dict)
    litellm_api_key: str = field(default_factory=lambda: f"sk-{secrets.token_hex(24)}")
    hf_token: str = ""
    https_hostname: str = ""
    https_email: str = ""
    https_admin_ips: str = ""  # Comma-separated list of admin IPs (empty = allow all)
    acme_ca: str = ""  # Custom ACME server URL (empty = Let's Encrypt)
    http_direct_access: bool = False  # LiteLLM reachable directly over HTTP/port 4000
    # Docker image versions (empty = default)
    vllm_version: str = ""
    vllm_omni_version: str = ""  # For Omni models (audio/video)
    litellm_version: str = ""
    caddy_version: str = ""
    # Per-user API keys with individual RPM limits
    # List of dicts: {"name": str, "key": str, "rpm_limit": int|None, "tpm_limit": int|None,
    #                 "max_parallel_requests": int|None, "models": list|None, "created_at": str}
    api_keys: List[dict] = field(default_factory=list)
    # PostgreSQL for LiteLLM virtual keys (empty = disabled, generated when the first key is created)
    db_password: str = ""
    # Direct-route keys (for STT/TTS/TTI via Caddy, independent of LiteLLM)
    # List of dicts: {"name": str, "key": str, "created_at": str}
    direct_route_keys: List[dict] = field(default_factory=list)
    # Monitoring
    monitoring_enabled: bool = False
    monitoring_retention_days: int = 90
    grafana_password: str = ""
    prometheus_version: str = "v3.16.0"
    grafana_version: str = "13.4.0"
    alias_hostnames: List[dict] = field(default_factory=list)  # [{hostname, model, virtual_key, rpm_limit}]
    consistency_ignore: List[str] = field(default_factory=list)  # Container names the consistency tab ignores as "known external"
    # Marking of AI-generated content. Which models are marked is a per-model
    # setting (ModelConfig.watermark_mode); these are the shared parts.
    # Profiles: [{id, key, algorithm, context_width, created_at, retired_at, models}]
    watermark_profiles: List[dict] = field(default_factory=list)
    watermark_active_profile: str = ""           # id of the profile used for generation
    watermark_min_temperature: float = 0.3       # lower bound enforced for models in strict mode
    watermark_operator_name: str = ""            # shown in headers, detector answers and /watermark/info
    watermark_contact: str = ""                  # how to request a detection key
    watermark_significance: float = 0.001        # significance level after correction
    watermark_min_tokens: int = 50               # below: verdict "too_short"
    watermark_detection_rpm: int = 30            # default rate limit per detection key
    watermark_detection_public: bool = False     # publish /watermark/detect through Caddy
    watermark_debug_secret: str = field(default_factory=lambda: secrets.token_hex(16))
    # Detection keys: [{name, key, contact, rpm_limit (0 = unlimited), created_at}]
    detection_keys: List[dict] = field(default_factory=list)
    watermark_selftests: List[dict] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        # Filter unknown fields
        valid_fields = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)


# =============================================================================
# Replica helpers (ONE source for names and GPU splitting)
# =============================================================================
# These live at module level on purpose: the start path, apply_updates and the
# consistency report all need them, and DockerManager cannot reach a closure
# inside create_app. Duplicating the replica layout in two places means the
# report computes its target once per model with the full GPU list while the
# start path cuts a per-replica GPU slice - the two then disagree about
# --max-num-seqs and the device IDs even though the containers are correct.
# One definition, three callers.

def get_replica_names(name: str, replicas: int) -> List[str]:
    """Model names of all replicas. With replicas <= 1, the name itself."""
    if replicas <= 1:
        return [name]
    return [f"{name}-{i}" for i in range(replicas)]


def split_gpus_for_replicas(gpu_ids: List[int], replicas: int) -> List[List[int]]:
    """Splits the GPU list evenly across the replicas."""
    gpu_ids = list(gpu_ids or [])
    if replicas <= 1:
        return [gpu_ids]
    per_replica = len(gpu_ids) // replicas
    return [gpu_ids[i * per_replica:(i + 1) * per_replica] for i in range(replicas)]


def validate_replica_layout(model) -> Optional[str]:
    """Checks whether the GPU list divides evenly across the replicas. None = fine.

    Returns the same text the start path emits as an error message, so that
    the report and the start path make the same statement.
    """
    replicas = max(1, getattr(model, "replicas", 1))
    if replicas <= 1 or getattr(model, "mig_device", ""):
        return None
    n = len(getattr(model, "gpu_ids", None) or [])
    if n < replicas:
        return f"{n} GPUs reichen nicht für {replicas} Replicas"
    if n % replicas != 0:
        return f"{n} GPUs nicht durch {replicas} Replicas teilbar"
    return None


def build_replica_model(model, index: int, replicas: Optional[int] = None):
    """Builds the model copy for replica <index> (name suffix + GPU slice).

    Exactly the shape the start path hands to start_vllm_container.
    With replicas <= 1 the model is returned unchanged.
    """
    from copy import deepcopy
    replicas = max(1, replicas if replicas is not None else getattr(model, "replicas", 1))
    if replicas <= 1:
        return model
    replica_model = deepcopy(model)
    replica_model.name = f"{model.name}-{index}"
    groups = split_gpus_for_replicas(getattr(model, "gpu_ids", None) or [], replicas)
    replica_model.gpu_ids = groups[index] if index < len(groups) else []
    return replica_model


@dataclass
class ResolvedImage:
    """Result of the central image resolution for a model.

    ``image``      - the image to use in the end (including the recipe suffix).
    ``base_image`` - the base image without the recipe suffix; only this one is
                     pulled, recipe images are built.
    ``recipe``     - recipe name, or "" (no recipe).
    ``source``     - where the version came from: override | model | global | default.
    ``version``    - resolved tag of the base image.
    """
    image: str
    base_image: str
    recipe: str = ""
    source: str = "default"
    version: str = ""
    uses_omni: bool = False

    @property
    def needs_build(self) -> bool:
        """True if ``image`` is a recipe image (built, not pulled)."""
        return bool(self.recipe) and self.image != self.base_image


# =============================================================================
# Capability scaffolding and validation warnings
# =============================================================================
# Deliberately MINIMAL and extensible, NOT a complete matrix.
# A rule is a dict with:
#   name    - short identifier (for tests/logs)
#   applies - (version: str) -> bool   ... does the rule apply to this target version?
#   check   - (model, version) -> Optional[str]  ... warning text or None
# Warnings are NOT blocking; they show up in the UI when saving.
#
# Deliberately NOT implemented: a rule "vllm_version < v0.21 + model needs
# Transformers 5.8". The Transformers requirement cannot be derived from the
# hf_model_id - such a rule would be guessed, not checked.

# Parser names of vLLM 0.35 (vllm/tool_parsers), plus two of earlier lines.
KNOWN_TOOL_CALL_PARSERS = {
    "apertus", "beam", "cohere_command3", "cohere_command4", "deepseek_v3",
    "deepseek_v31", "deepseek_v32", "deepseek_v4", "deepseek_v41", "dots",
    "ernie45", "functiongemma", "gemma4", "gigachat3", "glm45", "glm47",
    "granite", "granite-20b-fc", "granite4", "granite_toolcall_parser",
    "hermes", "hf", "hunyuan_a13b", "hy_v3", "hy_v4", "inkling", "internlm",
    "jamba", "k2_horizon", "kimi_k2", "kimi_k3", "lfm2", "ling3",
    "llama3_json", "llama4_json", "llama4_pythonic", "longcat", "mimo",
    "minicpm5", "minimax", "minimax_m2", "minimax_m3", "mistral", "muse",
    "muse_glimmer", "musespark", "olmo3", "openai", "phi4_mini_json", "plamo3",
    "poolside_v1", "pythonic", "qwen3_coder", "qwen3_json", "qwen3_xml",
    "ripple", "seed_oss", "step3", "step3p5", "step5", "xlam", "zaya",
    "zaya_xml",
}


def _extra_arg_value(extra_args: str, flag: str) -> Optional[str]:
    """Reads the value of a flag out of an extra_args free-text field (or None)."""
    if not extra_args or flag not in extra_args:
        return None
    toks = extra_args.replace("\n", " ").split()
    for i, t in enumerate(toks):
        if t == flag and i + 1 < len(toks):
            return toks[i + 1]
        if t.startswith(flag + "="):
            return t.split("=", 1)[1]
    return None


def _rule_task_deprecated(model, version):
    if "--task" in (getattr(model, "extra_args", "") or ""):
        return ("`--task` in den Extra-Argumenten wird von vLLM nicht mehr akzeptiert — "
                "stattdessen `--runner pooling` verwenden.")
    return None


def _rule_stage_configs_removed(model, version):
    if "--stage-configs-path" in (getattr(model, "extra_args", "") or ""):
        return ("`--stage-configs-path` in den Extra-Argumenten wird von vLLM-Omni nicht mehr "
                "akzeptiert — stattdessen `--deploy-config` verwenden.")
    return None


def _rule_unknown_tool_parser(model, version):
    val = _extra_arg_value(getattr(model, "extra_args", "") or "", "--tool-call-parser")
    if val and val not in KNOWN_TOOL_CALL_PARSERS:
        return (f"`--tool-call-parser {val}` ist dem Manager nicht bekannt — "
                f"gegen das Ziel-Image verifizieren.")
    return None


VERSION_RULES: List[dict] = [
    {"name": "task_deprecated", "applies": lambda v: True, "check": _rule_task_deprecated},
    {"name": "stage_configs_removed", "applies": lambda v: True, "check": _rule_stage_configs_removed},
    {"name": "unknown_tool_parser", "applies": lambda v: True, "check": _rule_unknown_tool_parser},
]


def evaluate_version_rules(model, version: str = "") -> List[str]:
    """Evaluates all applicable VERSION_RULES for a model.

    Returns a list of warning texts (empty = nothing noteworthy). Errors in
    individual rules are swallowed - a broken rule must not prevent a model
    from being saved.
    """
    warnings: List[str] = []
    for rule in VERSION_RULES:
        try:
            if not rule["applies"](version):
                continue
            msg = rule["check"](model, version)
            if msg:
                warnings.append(msg)
        except Exception:
            continue
    return warnings


# =============================================================================
# Marking of AI-generated content (text watermark, audio watermark, detection)
# =============================================================================
# Text: vLLM embeds a statistical watermark while sampling (--watermark-config).
# Audio: vLLM-Omni marks generated audio as post-processing (AudioSeal).
#
# A model carries ONE setting, `watermark_mode`:
#   off      - nothing is marked
#   strict   - every output is marked: vLLM enforces the watermark, a client
#              cannot opt out, and greedy requests are lifted to a temperature
#              that can carry it
#   managed  - marked by default, without getting in the way: temperature 0
#              stays available (such output is not marked), and an alias with
#              `watermark: false` is an explicit exception that only keys
#              naming that alias may use
# Everything else (flags, policy file, detector targets) is derived from it.

WATERMARK_TEXT_TYPES = ("chat", "vision")
WATERMARK_AUDIO_TYPES = ("tts",)
WATERMARK_MODES = ("off", "strict", "managed")
# First vLLM / vLLM-Omni release that has everything the manager configures
# (`enforce` and `key_file` for text, the modality config for audio).
WATERMARK_MIN_VLLM_VERSION = "v0.34.0"
WATERMARK_KEY_MOUNT_DIR = "/run/watermark"
WATERMARK_DIR = CONFIG_DIR / "watermark"
WATERMARK_DETECTOR_CONTAINER = "watermark-detector"
WATERMARK_DETECTOR_PORT = 9000
WATERMARK_ROUTE_HEADER = "X-LLM-Manager-Route"

# Text algorithms the manager can configure, with the detector class vLLM ships
# for each. vLLM implements Gumbel-max today; an algorithm added upstream (for
# example SynthID-Text) becomes available by adding one entry here.
WATERMARK_ALGORITHMS: Dict[str, dict] = {
    "gumbel": {"label": "Gumbel-max", "detector_class": "GumbelWatermarkDetector"},
}
WATERMARK_DEFAULT_ALGORITHM = "gumbel"
WATERMARK_AUDIO_CONFIG = {"modalities": {"audio": {"algorithm": "audioseal"}}, "strict": True}

# Files that make up a tokenizer. They are copied next to the detector so that
# old text stays verifiable after the model cache has been cleaned.
WATERMARK_TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt",
    "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "config.json",
)

WATERMARK_SELFTEST_PROMPTS = (
    "Beschreibe in etwa 200 Wörtern einen Spaziergang durch eine alte Hafenstadt am frühen Morgen.",
    "Erkläre in etwa 200 Wörtern, warum Bibliotheken auch im digitalen Zeitalter wichtig bleiben.",
    "Schreibe eine kurze Geschichte von etwa 200 Wörtern über eine verlorene Taschenuhr.",
    "Erläutere in etwa 200 Wörtern, wie ein Gezeitenkraftwerk funktioniert.",
    "Describe in about 200 words a market square on a rainy autumn afternoon.",
    "Explain in about 200 words why cities plant trees along their streets.",
    "Write a short story of about 200 words about a lighthouse keeper and a stray dog.",
    "Explain in about 200 words how a sourdough starter works.",
)

# Human-written reference texts for the false-positive side of the self-test.
WATERMARK_REFERENCE_TEXTS = (
    "Der Wochenmarkt beginnt lange, bevor die ersten Kunden kommen. Gegen fünf Uhr rollen die Lieferwagen auf den "
    "Platz, und die Händler bauen im Licht der Laternen ihre Stände auf. Kisten mit Äpfeln werden gestapelt, Planen "
    "gespannt, Waagen geprüft. Wer hier seit Jahren verkauft, kennt seine Nachbarn und deren Gewohnheiten genau. Man "
    "hilft sich mit Wechselgeld aus, leiht sich einen Hammer und tauscht Neuigkeiten. Erst wenn der Kaffee aus der "
    "Thermoskanne getrunken ist und die Sonne über die Dächer steigt, beginnt der eigentliche Handel. Dann wird es "
    "laut, und die Ruhe des frühen Morgens ist bis zum nächsten Markttag vergessen.",
    "Eine Brücke zu unterhalten ist eine Aufgabe ohne Ende. Sobald der Anstrich an einem Ende fertig ist, zeigen sich "
    "am anderen die ersten Roststellen. Die Arbeiter kennen jede Niete und jeden Träger, sie wissen, wo sich das "
    "Wasser sammelt und wo der Wind besonders stark angreift. Bei Frost dehnt sich das Material anders als im Sommer, "
    "und die Fugen müssen dem folgen können. Regelmäßig klopfen Prüfer die Bauteile ab und hören auf den Klang. Ein "
    "dumpfer Ton verrät oft mehr als jedes Messgerät. So bleibt ein Bauwerk über Generationen sicher, obwohl kaum "
    "jemand bemerkt, wie viel Sorgfalt dafür täglich nötig ist.",
    "Wer zum ersten Mal ein Instrument stimmt, hört zunächst nur ein Durcheinander. Zwei Töne liegen nah beieinander, "
    "und zwischen ihnen entsteht ein langsames Schweben. Je näher sie sich kommen, desto ruhiger wird dieses Schweben, "
    "bis es schließlich ganz verschwindet. Dieser Augenblick ist leicht zu überhören und schwer zu vergessen. Geübte "
    "Musiker brauchen dafür kein Gerät, sie verlassen sich auf ihr Gehör und auf die Erfahrung vieler Proben. Das "
    "Stimmen ist deshalb mehr als eine Vorbereitung. Es ist die erste gemeinsame Handlung eines Ensembles, noch bevor "
    "ein einziger Takt gespielt wurde.",
    "The ferry leaves the island twice a day, and everything on the island is arranged around those two departures. "
    "Shops open after the morning boat has unloaded the bread and the newspapers. The school bell rings once the "
    "teachers have walked up from the pier. In winter the crossing can be cancelled without warning, and then the "
    "island simply waits. People check the sky, the flag on the harbour wall, and the colour of the water. Nobody "
    "complains much. A cancelled boat means a quiet evening, a longer conversation at the counter, and a shelf that "
    "stays empty until the wind decides otherwise.",
    "Repairing an old clock is mostly a matter of patience. The watchmaker removes the hands first, then the dial, "
    "and lays every screw on a cloth in the order it came out. Dust and dried oil are the usual culprits, far more "
    "often than a broken part. Each wheel is cleaned, inspected under a lens, and set back into place. When the "
    "movement finally starts to tick, the work is still not finished. The clock has to run for several days on the "
    "bench, and it is compared against a reference every morning. Only then is it returned to its owner, usually "
    "with a short note about how to wind it.",
    "A good trail is built to be forgotten. Walkers should notice the valley, the light and the weather, not the "
    "path under their boots. To achieve that, the crew studies how water moves across the slope long before the "
    "first stone is set. Drains are placed where the ground is wettest, and steps are cut only where the gradient "
    "leaves no choice. Local rock is preferred because it weathers at the same pace as its surroundings. After a "
    "few seasons, moss covers the edges and the work disappears into the hillside. The best compliment a trail "
    "builder can receive is that nobody thought about the trail at all.",
)


def watermark_mode(model) -> str:
    """Effective marking mode of a model: 'off', 'strict' or 'managed'.

    Text models (chat, vision) support both modes. Audio models (tts) only
    support 'strict', because nothing sits between the client and the
    container that could grant exceptions.
    """
    mode = getattr(model, "watermark_mode", "off") or "off"
    mtype = getattr(model, "model_type", "")
    if mtype in WATERMARK_TEXT_TYPES and mode in ("strict", "managed"):
        return mode
    if mtype in WATERMARK_AUDIO_TYPES and mode == "strict":
        return "strict"
    return "off"


def active_watermark_profile(app_config) -> Optional[dict]:
    """The key profile used for generation, or None if there is none yet."""
    if not app_config:
        return None
    for profile in getattr(app_config, "watermark_profiles", None) or []:
        if profile.get("id") == app_config.watermark_active_profile and not profile.get("retired_at"):
            return profile
    return None


def create_watermark_profile(app_config, algorithm: str = WATERMARK_DEFAULT_ALGORITHM) -> dict:
    """Creates a new key profile and makes it the active one.

    Profiles are immutable: a change of key or algorithm is always a new
    profile. Retired profiles stay in the list so that text generated with
    them remains verifiable.
    """
    now = datetime.now().isoformat(timespec="seconds")
    for profile in app_config.watermark_profiles:
        if not profile.get("retired_at"):
            profile["retired_at"] = now
    profile = {
        "id": f"wm-{datetime.now():%Y%m%d}-{secrets.token_hex(2)}",
        "key": secrets.randbits(63),
        "algorithm": algorithm,
        "context_width": 4,
        "created_at": now,
        "retired_at": None,
        "models": [],
    }
    app_config.watermark_profiles.append(profile)
    app_config.watermark_active_profile = profile["id"]
    return profile


def model_watermark_active(model, app_config) -> bool:
    """True if text output of this model is watermarked."""
    return (getattr(model, "model_type", "") in WATERMARK_TEXT_TYPES
            and watermark_mode(model) != "off"
            and active_watermark_profile(app_config) is not None)


def model_audio_watermark_active(model) -> bool:
    """True if audio output of this model is watermarked."""
    return getattr(model, "model_type", "") in WATERMARK_AUDIO_TYPES and watermark_mode(model) == "strict"


def any_text_watermark_configured(models, app_config) -> bool:
    return any(model_watermark_active(m, app_config) for m in models)


def watermark_key_path(profile: dict) -> Path:
    return WATERMARK_DIR / "keys" / f"{profile['id']}.key"


def write_watermark_key_file(profile: dict) -> Path:
    """Writes the key of a profile to its own file (0600) and returns the path.

    vLLM reads the key from this file (`key_file`), so the key never appears
    in the container command. The file name carries the profile id: after a
    rotation the command differs and the consistency tab shows the drift.
    """
    path = watermark_key_path(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    content = f"{int(profile['key'])}\n"
    if not path.exists() or path.read_text() != content:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(content)
    os.chmod(path, 0o600)
    return path


def _version_tuple(tag: str) -> Optional[Tuple[int, int, int]]:
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)", tag or "")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def watermark_image_check(resolved) -> Tuple[str, str]:
    """Checks whether an image can watermark. Returns (level, message).

    level is '' (fine), 'block' (known to be too old) or 'warn' (cannot be
    judged: image override or a tag that is not a version).
    """
    if getattr(resolved, "source", "") == "override":
        return "warn", ("Image-Override gesetzt: Version nicht prüfbar. Das Image muss "
                        f"Wasserzeichen unterstützen (ab {WATERMARK_MIN_VLLM_VERSION}).")
    have = _version_tuple(_image_tag(getattr(resolved, "base_image", "") or getattr(resolved, "image", "")))
    if have is None:
        return "warn", (f"Image-Tag ist keine Versionsnummer: Wasserzeichen-Unterstützung "
                        f"(ab {WATERMARK_MIN_VLLM_VERSION}) nicht prüfbar.")
    if have < _version_tuple(WATERMARK_MIN_VLLM_VERSION):
        return "block", (f"Kennzeichnung braucht vLLM ab {WATERMARK_MIN_VLLM_VERSION}. "
                         f"Bitte die vLLM-Version des Modells anheben.")
    return "", ""


def validate_watermark_settings(model, app_config) -> str:
    """Checks the marking settings of a model. Returns '' or the reason to reject.

    Everything that would silently switch the watermark off is rejected here,
    so that what the overview shows is what actually happens.
    """
    requested = getattr(model, "watermark_mode", "off") or "off"
    mtype = getattr(model, "model_type", "")
    extra_args = getattr(model, "extra_args", "") or ""
    if requested not in WATERMARK_MODES:
        return f"Unbekannter Kennzeichnungs-Modus: {requested}"
    if "--watermark-config" in extra_args:
        return ("`--watermark-config` wird vom Manager verwaltet. Bitte aus den Extra-Argumenten "
                "entfernen und den Modus im Tab Kennzeichnung wählen.")
    if requested != "off":
        if mtype in WATERMARK_AUDIO_TYPES:
            if requested == "managed":
                return ("Audio-Modelle unterstützen nur den Modus Strikt: "
                        "Ausnahmen lassen sich für Direkt-Routen nicht durchsetzen.")
        elif mtype not in WATERMARK_TEXT_TYPES:
            return "Kennzeichnung ist nur für Chat-, Vision- und TTS-Modelle möglich."
    marked_text = requested != "off" and mtype in WATERMARK_TEXT_TYPES
    if marked_text and "--speculative-config" in extra_args:
        return ("Spekulatives Decoding (`--speculative-config`) lässt sich nicht mit dem "
                "Gumbel-Wasserzeichen kombinieren. Bitte eines von beiden abschalten.")

    aliases, alias_err = parse_litellm_aliases(getattr(model, "litellm_aliases", ""))
    if alias_err:
        return ""  # reported by the alias validation
    for alias in aliases:
        name = alias["name"]
        exempt = alias.get("watermark") is False
        extra_body = alias.get("extra_body") or {}
        params = alias.get("params") or {}
        if "watermarking" in extra_body or "watermarking" in params:
            return (f"Alias '{name}': `watermarking` darf nicht direkt gesetzt werden. "
                    f"Für eine Ausnahme `watermark: false` am Alias verwenden.")
        if exempt and requested != "managed":
            return (f"Alias '{name}': `watermark: false` ist nur möglich, wenn das Modell im "
                    f"Modus Verwaltet läuft.")
        if exempt and name == model.name:
            return (f"Alias '{name}': Der Alias mit dem Namen des Modells kann keine Ausnahme sein. "
                    f"Bitte einen eigenen Namen wählen, zum Beispiel '{name}-agent'.")
        if requested == "strict" and mtype in WATERMARK_TEXT_TYPES and _disables_sampling(params, extra_body):
            return (f"Alias '{name}': temperature 0, top_k 1 oder Beam Search schalten das "
                    f"Wasserzeichen ab. Im Modus Strikt ist das nicht möglich.")
    if marked_text:
        try:
            extra = yaml.safe_load(getattr(model, "litellm_extra", "") or "") or {}
        except yaml.YAMLError:
            extra = {}
        if isinstance(extra, dict):
            body = extra.get("extra_body") if isinstance(extra.get("extra_body"), dict) else {}
            if "watermarking" in extra or "watermarking" in body:
                return "LiteLLM Extra: `watermarking` darf nicht direkt gesetzt werden."
            if requested == "strict" and _disables_sampling(extra, body):
                return ("LiteLLM Extra: temperature 0, top_k 1 oder Beam Search schalten das "
                        "Wasserzeichen ab. Im Modus Strikt ist das nicht möglich.")
    return ""


def _disables_sampling(params: dict, extra_body: dict) -> bool:
    """True if a parameter bundle forces decoding that cannot carry a watermark."""
    for scope in (params or {}, extra_body or {}):
        temp = scope.get("temperature")
        if isinstance(temp, (int, float)) and not isinstance(temp, bool) and temp == 0:
            return True
        if scope.get("top_k") == 1 or scope.get("use_beam_search") is True:
            return True
    return False


def watermark_alias_modes(model, app_config) -> List[Tuple[str, str]]:
    """(public name, mode) for a model and each of its aliases.

    mode is 'strict', 'managed', 'exempt' or 'off'. 'exempt' is an alias of a
    managed model that carries `watermark: false`.
    """
    base = watermark_mode(model) if model_watermark_active(model, app_config) else "off"
    names = [(model.name, base)]
    aliases, err = parse_litellm_aliases(getattr(model, "litellm_aliases", ""))
    if err:
        return names
    for alias in aliases:
        if alias["name"] == model.name:
            continue
        exempt = base == "managed" and alias.get("watermark") is False
        names.append((alias["name"], "exempt" if exempt else base))
    return names


def generate_watermark_policy(models, app_config) -> dict:
    """Builds the policy the LiteLLM callback enforces. Pure function, no keys.

    Lists every running text model that is routed through LiteLLM, with one
    entry per public name (model and aliases).
    """
    entries: Dict[str, dict] = {}
    profile = active_watermark_profile(app_config)
    for model in models:
        if model.status != "running" or model.model_type not in WATERMARK_TEXT_TYPES:
            continue
        if not MODEL_TYPE_DEFAULTS.get(model.model_type, {}).get("litellm_routing", False):
            continue
        for name, mode in watermark_alias_modes(model, app_config):
            marked = mode in ("strict", "managed")
            entries[name] = {"base": model.name, "mode": mode,
                             "profile": profile["id"] if (marked and profile) else None}
    return {
        "version": 1,
        "min_temperature": float(getattr(app_config, "watermark_min_temperature", 0.3) or 0.0),
        "operator": getattr(app_config, "watermark_operator_name", "") or "",
        "models": entries,
    }


def _write_if_changed(path: Path, content: str, mode: int = 0o644, atomic: bool = False) -> bool:
    """Writes a text file only when its content differs. Returns True if written.

    atomic=True replaces the file (safe for directory mounts); atomic=False
    rewrites it in place, which a single-file bind mount requires.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.read_text(encoding="utf-8") == content:
            return False
    except OSError:
        pass
    if atomic:
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
    else:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
    os.chmod(path, mode)
    return True


def _safe_file_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", name)


def _hf_snapshot_dir(hf_model_id: str) -> Optional[Path]:
    """Newest snapshot directory of a model in the manager's HF cache, or None."""
    base = HF_CACHE_DIR / "hub" / f"models--{hf_model_id.replace('/', '--')}" / "snapshots"
    try:
        snaps = [p for p in base.iterdir() if p.is_dir()]
    except OSError:
        return None
    return max(snaps, key=lambda p: p.stat().st_mtime) if snaps else None


def watermark_tokenizer_dir(model_name: str) -> Path:
    return WATERMARK_DIR / "detector" / "tokenizers" / _safe_file_name(model_name)


def preserve_tokenizer(model) -> bool:
    """Copies the tokenizer files of a model next to the detector.

    Detection needs the tokenizer the text was generated with. Keeping a copy
    makes detection independent of the model cache, which may be cleaned or
    updated. Returns True if a usable copy exists afterwards.
    """
    dst = watermark_tokenizer_dir(model.name)
    if (dst / "digest.txt").exists():
        return True
    snap = _hf_snapshot_dir(model.hf_model_id)
    if snap is None:
        return False
    found = []
    for fname in WATERMARK_TOKENIZER_FILES:
        src = snap / fname
        try:
            if src.is_file() and src.stat().st_size <= 64 * 1024 * 1024:
                found.append((fname, src))
        except OSError:
            continue
    if not any(name != "config.json" and name != "tokenizer_config.json" for name, _ in found):
        return False
    dst.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for fname, src in sorted(found):
        data = src.read_bytes()
        (dst / fname).write_bytes(data)
        if fname != "config.json":
            digest.update(fname.encode() + b"\0" + data)
    (dst / "digest.txt").write_text(digest.hexdigest())
    return True


def generate_detector_config(models, app_config) -> dict:
    """Builds the detector configuration. It contains the keys (file mode 0600).

    One target per (model, profile) the model was ever served with. The
    detector merges targets that share tokenizer and profile into one test,
    which keeps the number of statistical tests - and the correction for
    them - small.
    """
    targets = []
    for profile in getattr(app_config, "watermark_profiles", None) or []:
        algo = WATERMARK_ALGORITHMS.get(profile.get("algorithm", ""))
        if not algo:
            continue
        for name in profile.get("models") or []:
            tdir = watermark_tokenizer_dir(name)
            try:
                digest = (tdir / "digest.txt").read_text().strip()
            except OSError:
                continue
            targets.append({
                "model": name, "profile": profile["id"], "key": int(profile["key"]),
                "detector_class": algo["detector_class"],
                "context_width": int(profile.get("context_width", 4)),
                "tokenizer_dir": f"/app/wm/tokenizers/{tdir.name}",
                "tokenizer_digest": digest,
            })
    key_limits = {}
    for entry in getattr(app_config, "detection_keys", None) or []:
        digest = hashlib.sha256(str(entry.get("key", "")).encode()).hexdigest()
        key_limits[digest] = int(entry.get("rpm_limit", app_config.watermark_detection_rpm) or 0)
    return {
        "significance": float(app_config.watermark_significance),
        "min_tokens": int(app_config.watermark_min_tokens),
        "rpm": int(app_config.watermark_detection_rpm),
        "max_chars": 200000,
        "operator": app_config.watermark_operator_name or "",
        "contact": app_config.watermark_contact or "",
        "debug_secret": app_config.watermark_debug_secret,
        "key_limits": key_limits,
        "targets": targets,
    }


def write_watermark_runtime_files(models, app_config) -> None:
    """Writes policy, LiteLLM callback, detector program and detector config.

    Called whenever the LiteLLM configuration is regenerated. The policy is a
    directory-mounted file and is replaced atomically; the callback is a
    single-file mount and is rewritten in place.
    """
    in_use = (any(watermark_mode(m) != "off" for m in models)
              or bool(getattr(app_config, "watermark_profiles", None)))
    if not in_use:
        return  # marking was never switched on: leave no trace
    litellm_dir = WATERMARK_DIR / "litellm"
    _write_if_changed(litellm_dir / "watermark_policy.py", WATERMARK_LITELLM_CALLBACK)
    policy = generate_watermark_policy(models, app_config)
    _write_if_changed(litellm_dir / "policy.json",
                      json.dumps(policy, indent=1, sort_keys=True), atomic=True)
    detector_dir = WATERMARK_DIR / "detector"
    _write_if_changed(detector_dir / "wm_detector.py", WATERMARK_DETECTOR_SERVER, atomic=True)
    for model in models:
        if model_watermark_active(model, app_config):
            preserve_tokenizer(model)
    _write_if_changed(detector_dir / "detector.json",
                      json.dumps(generate_detector_config(models, app_config), indent=1, sort_keys=True),
                      mode=0o600, atomic=True)


def parse_watermark_counters(metrics_text: str) -> Dict[str, int]:
    """Sums vllm:watermark_requests_total per status from a /metrics payload."""
    counts: Dict[str, int] = {}
    for line in metrics_text.splitlines():
        if not line.startswith("vllm:watermark_requests_total{"):
            continue
        m = re.search(r'status="([a-z_]+)"[^}]*}\s+([0-9.eE+-]+)', line)
        if m:
            counts[m.group(1)] = counts.get(m.group(1), 0) + int(float(m.group(2)))
    return counts


# -----------------------------------------------------------------------------
# Program that runs INSIDE the LiteLLM container (mounted as watermark_policy.py).
# Kept as a string so the manager stays a single file. CI compiles it.
# -----------------------------------------------------------------------------
WATERMARK_LITELLM_CALLBACK = r'''"""Watermark policy for the LiteLLM proxy.

Generated by GPU LLM Manager - do not edit, it is overwritten.

What it does for every text generation request:
  * removes a client-supplied `watermarking` field (clients never decide)
  * strict models: keeps sampling in a range that can carry a watermark
  * exempt aliases: lets only keys through that name the alias explicitly
  * open-access route: restricts the request to the model of that route
  * adds x-ai-* response headers
It fails closed: without a readable policy, generation requests get 503.
"""
import json
import os
import time

from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger

POLICY_FILE = os.environ.get("WM_POLICY_FILE", "/app/wm_policy/policy.json")
ROUTE_HEADER = "x-llm-manager-route"
NON_GENERATIVE = {
    "embeddings", "aembedding", "embedding", "rerank", "arerank", "moderation",
    "amoderation", "audio_transcription", "atranscription", "transcription",
}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scopes(data):
    scopes = [data]
    body = data.get("extra_body")
    if isinstance(body, dict):
        scopes.append(body)
        nested = body.get("extra_body")
        if isinstance(nested, dict):
            scopes.append(nested)
    return scopes


def strip_client_opt_out(data):
    for scope in _scopes(data):
        scope.pop("watermarking", None)


def guard_sampling(data, min_temperature):
    """Keeps decoding random enough to carry a watermark."""
    for scope in _scopes(data):
        temp = scope.get("temperature")
        if _is_number(temp) and temp < min_temperature:
            scope["temperature"] = min_temperature
        top_k = scope.get("top_k")
        if _is_number(top_k) and 0 < top_k < 2:
            scope.pop("top_k", None)
        if scope.get("use_beam_search"):
            scope.pop("use_beam_search", None)


def request_headers(data):
    request = data.get("proxy_server_request")
    headers = request.get("headers") if isinstance(request, dict) else None
    if not isinstance(headers, dict):
        return {}
    return {str(k).lower(): str(v) for k, v in headers.items()}


def may_use_exempt_alias(user_api_key_dict, name):
    """Only the proxy admin and keys that list the alias by name may use it."""
    role = getattr(user_api_key_dict, "user_role", None)
    role = getattr(role, "value", role)
    if role == "proxy_admin":
        return True
    models = getattr(user_api_key_dict, "models", None) or []
    return name in list(models)


def _metadata(data):
    for key in ("metadata", "litellm_metadata"):
        if isinstance(data.get(key), dict):
            return data[key]
    return None


class WatermarkPolicy(CustomLogger):
    def __init__(self):
        super().__init__()
        self._policy = None
        self._mtime = None
        self._checked = 0.0

    def load_policy(self):
        now = time.monotonic()
        if self._policy is not None and now - self._checked < 2.0:
            return self._policy
        self._checked = now
        try:
            mtime = os.stat(POLICY_FILE).st_mtime_ns
            if self._policy is None or mtime != self._mtime:
                with open(POLICY_FILE, encoding="utf-8") as handle:
                    policy = json.load(handle)
                if not isinstance(policy.get("models"), dict):
                    raise ValueError("policy has no model table")
                self._policy, self._mtime = policy, mtime
        except Exception as exc:  # fail closed
            print("[watermark-policy] cannot load %s: %s" % (POLICY_FILE, exc), flush=True)
            self._policy, self._mtime = None, None
        return self._policy

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type in NON_GENERATIVE or not isinstance(data, dict):
            return data
        policy = self.load_policy()
        if policy is None:
            raise HTTPException(status_code=503, detail="watermark policy unavailable")
        name = data.get("model")
        entry = policy["models"].get(name) if isinstance(name, str) else None
        route = request_headers(data).get(ROUTE_HEADER, "")
        if route.startswith("open:"):
            open_model = route[5:]
            if entry is None or entry.get("base") != open_model or entry.get("mode") == "exempt":
                raise HTTPException(
                    status_code=403,
                    detail="this open-access route serves model '%s' only" % open_model)
        if entry is None:
            return data
        strip_client_opt_out(data)
        mode = entry.get("mode")
        if mode == "strict":
            # Only strict promises "every output": greedy decoding cannot
            # carry a watermark, so it is lifted. Managed models keep
            # temperature 0 available; such a request is simply not marked.
            guard_sampling(data, float(policy.get("min_temperature") or 0.0))
        elif mode == "exempt":
            if not may_use_exempt_alias(user_api_key_dict, name):
                raise HTTPException(
                    status_code=403,
                    detail="model '%s' is not watermarked and needs a key that lists it explicitly" % name)
        meta = _metadata(data)
        if meta is not None:
            meta["wm_public_model"] = name
        return data

    async def async_post_call_response_headers_hook(
            self, data, user_api_key_dict, response, request_headers=None, litellm_call_info=None):
        try:
            policy = self.load_policy()
            if policy is None or not isinstance(data, dict):
                return None
            meta = _metadata(data) or {}
            name = meta.get("wm_public_model") or meta.get("model_group") or data.get("model")
            entry = policy["models"].get(name) if isinstance(name, str) else None
            if entry is None:
                return None
            marked = entry.get("mode") in ("strict", "managed")
            headers = {"x-ai-generated": "true", "x-ai-watermarked": "true" if marked else "false"}
            if marked and entry.get("profile"):
                headers["x-ai-watermark-profile"] = str(entry["profile"])
            operator = str(policy.get("operator") or "")
            if operator and operator.isascii() and operator.isprintable():
                headers["x-ai-provider"] = operator
            return headers
        except Exception:
            return None


proxy_handler_instance = WatermarkPolicy()
'''


# -----------------------------------------------------------------------------
# Program that runs INSIDE the detector container (a vLLM image without GPU).
# -----------------------------------------------------------------------------
WATERMARK_DETECTOR_SERVER = r'''"""Watermark detection service.

Generated by GPU LLM Manager - do not edit, it is overwritten.

POST /detect  {"text": "...", "model": "<optional>"}  ->  verdict
GET  /health

A statistical test: every (tokenizer, key profile) pair is one test and the
p-values are Bonferroni-corrected. Submitted text is never logged.
"""
import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

NOTE = ("Statistical test. 'not_detected' does not mean that a text was written by a human: "
        "short, edited or low-entropy text may carry too little signal.")

STATE = {"config": {}, "tests": [], "failed": [], "hits": {}, "lock": threading.Lock()}


def load(config):
    from transformers import AutoTokenizer
    from vllm.v1 import watermarking

    tests, failed, tokenizers = {}, [], {}
    for target in config.get("targets", []):
        ident = (target["tokenizer_digest"], target["profile"])
        try:
            if ident in tests:
                tests[ident]["models"].append(target["model"])
                continue
            digest = target["tokenizer_digest"]
            if digest not in tokenizers:
                tokenizers[digest] = AutoTokenizer.from_pretrained(
                    target["tokenizer_dir"], local_files_only=True)
            detector_class = getattr(watermarking, target["detector_class"])
            detector = detector_class(
                key=int(target["key"]),
                context_width=int(target.get("context_width", 4)),
                p_value_threshold=float(config["significance"]))
            tests[ident] = {"models": [target["model"]], "profile": target["profile"],
                            "tokenizer": tokenizers[digest], "detector": detector}
        except Exception as exc:
            failed.append({"model": target.get("model"), "profile": target.get("profile"),
                           "error": "%s: %s" % (type(exc).__name__, exc)})
            print("[detector] target %s/%s unavailable: %s"
                  % (target.get("model"), target.get("profile"), exc), flush=True)
    return list(tests.values()), failed


def detect(text, model=None):
    config = STATE["config"]
    tests = [t for t in STATE["tests"] if model is None or model in t["models"]]
    if not tests:
        return {"verdict": "no_target", "tests": 0, "note": NOTE}
    results = []
    for test in tests:
        token_ids = test["tokenizer"].encode(text, add_special_tokens=False)
        outcome = test["detector"].detect(token_ids)
        results.append({"models": test["models"], "profile": test["profile"],
                        "tokens_scored": int(outcome.num_scored_tokens),
                        "p_value": float(outcome.p_value)})
    count = len(results)
    for result in results:
        result["p_value_adjusted"] = min(1.0, result["p_value"] * count)
    best = min(results, key=lambda r: r["p_value_adjusted"])
    if best["tokens_scored"] < int(config["min_tokens"]):
        verdict = "too_short"
    elif best["p_value_adjusted"] < float(config["significance"]):
        verdict = "watermarked"
    else:
        verdict = "not_detected"
    return {
        "verdict": verdict,
        "p_value_adjusted": best["p_value_adjusted"],
        "significance": float(config["significance"]),
        "tests": count,
        "best_match": {"models": best["models"], "profile": best["profile"],
                       "tokens_scored": best["tokens_scored"]},
        "operator": config.get("operator", ""),
        "note": NOTE,
        "_all": results,
    }


def allowed(bearer):
    """Sliding-window rate limit per bearer token. 0 means unlimited."""
    config = STATE["config"]
    digest = hashlib.sha256(bearer.encode()).hexdigest()
    limit = config.get("key_limits", {}).get(digest, int(config.get("rpm", 30)))
    if limit <= 0:
        return True, 0
    now = time.monotonic()
    with STATE["lock"]:
        hits = [t for t in STATE["hits"].get(digest, []) if now - t < 60.0]
        if len(hits) >= limit:
            STATE["hits"][digest] = hits
            return False, int(60 - (now - hits[0])) + 1
        hits.append(now)
        STATE["hits"][digest] = hits
    return True, 0


class Handler(BaseHTTPRequestHandler):
    server_version = "watermark-detector"

    def log_message(self, fmt, *args):  # request lines are logged explicitly below
        return

    def reply(self, status, payload, headers=None):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/info":
            config = STATE["config"]
            return self.reply(200, {
                "operator": config.get("operator", ""),
                "detection_endpoint": "/watermark/detect",
                "how_to_get_a_key": config.get("contact", ""),
                "method": "statistical text watermark (vLLM), tested per tokenizer and key profile",
                "note": NOTE})
        if path != "/health":
            return self.reply(404, {"error": "not found"})
        tests = [{"models": t["models"], "profile": t["profile"]} for t in STATE["tests"]]
        self.reply(200, {"status": "ok", "tests": tests, "unavailable": STATE["failed"]})

    def do_POST(self):
        started = time.monotonic()
        url = urlparse(self.path)
        if url.path not in ("/detect", "/watermark/detect"):
            return self.reply(404, {"error": "not found"})
        config = STATE["config"]
        secret = self.headers.get("X-WM-Debug-Secret", "")
        trusted = bool(secret) and secret == config.get("debug_secret")
        bearer = self.headers.get("Authorization", "")
        if not trusted:
            ok, retry = allowed(bearer)
            if not ok:
                return self.reply(429, {"error": "rate limit exceeded"}, {"Retry-After": str(retry)})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 4 * int(config.get("max_chars", 200000)):
                return self.reply(413, {"error": "missing or oversized body"})
            payload = json.loads(self.rfile.read(length))
            text = payload.get("text")
            model = payload.get("model") or None
            if not isinstance(text, str) or not text.strip():
                return self.reply(400, {"error": "field 'text' is required"})
            if len(text) > int(config.get("max_chars", 200000)):
                return self.reply(413, {"error": "text too long"})
        except (ValueError, AttributeError):
            return self.reply(400, {"error": "invalid JSON body"})
        try:
            result = detect(text, model)
        except Exception as exc:
            print("[detector] detection failed: %s" % type(exc).__name__, flush=True)
            return self.reply(500, {"error": "detection failed"})
        details = result.pop("_all", [])
        if trusted and parse_qs(url.query).get("debug") == ["1"]:
            result["details"] = details
        print("[detector] key=%s chars=%d verdict=%s ms=%d" % (
            hashlib.sha256(bearer.encode()).hexdigest()[:8], len(text), result["verdict"],
            int((time.monotonic() - started) * 1000)), flush=True)
        self.reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        STATE["config"] = json.load(handle)
    STATE["tests"], STATE["failed"] = load(STATE["config"])
    print("[detector] %d test(s) ready, %d target(s) unavailable"
          % (len(STATE["tests"]), len(STATE["failed"])), flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
'''


# =============================================================================
# Docker manager class
# =============================================================================

def vllm_container_name(name: str) -> str:
    """Docker name of the vLLM container for a model or replica name.

    The single source for that name: the container start, the Caddy upstreams
    and the LiteLLM api_base all have to agree on it.
    """
    sanitized = re.sub(r'[^a-zA-Z0-9_-]', '-', name.lower())
    sanitized = re.sub(r'-+', '-', sanitized).strip('-')
    return f"vllm-{sanitized[:63]}"


_HOSTNAME_RE = re.compile(r'^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$')


def is_valid_hostname(hostname: str) -> bool:
    """True for a plain DNS name. Anything else must not reach the Caddyfile."""
    return bool(hostname) and len(hostname) <= 253 and bool(_HOSTNAME_RE.match(hostname))


class DockerManager:
    """Manages the Docker containers for vLLM and the infrastructure."""
    
    def __init__(self):
        try:
            self.client = docker.from_env(timeout=120)
            self.client.ping()
        except docker.errors.DockerException as e:
            raise RuntimeError(f"Docker nicht verfügbar: {e}")
        
        self._ensure_network()
        # The config reference is set later
        self._config = None
        # In-memory cache for the vllm_omni/deploy directory, per image tag
        self._omni_deploy_dir_cache: Dict[str, str] = {}
    
    def set_config(self, config: AppConfig) -> None:
        """Sets the config reference used for image versions."""
        self._config = config
    
    def get_vllm_image(self) -> str:
        """Returns the vLLM image including its version."""
        if self._config and self._config.vllm_version:
            return f"vllm/vllm-openai:{self._config.vllm_version}"
        return DEFAULT_VLLM_IMAGE
    
    def get_litellm_image(self) -> str:
        """Returns the LiteLLM image including its version.

        When db_password is set, the -database image is used automatically
        (it ships Prisma for virtual keys).
        """
        use_db = self._config and self._config.db_password
        
        if self._config and self._config.litellm_version:
            tag = self._config.litellm_version
            if use_db:
                return f"ghcr.io/berriai/litellm-database:{tag}"
            return f"ghcr.io/berriai/litellm:{tag}"
        
        if use_db:
            return DEFAULT_LITELLM_DB_IMAGE
        return DEFAULT_LITELLM_IMAGE
    
    def get_caddy_image(self) -> str:
        """Returns the Caddy image including its version."""
        if self._config and self._config.caddy_version:
            return f"caddy:{self._config.caddy_version}"
        return DEFAULT_CADDY_IMAGE
    
    def get_vllm_omni_image(self) -> str:
        """Returns the vLLM-Omni image including its version."""
        if self._config and self._config.vllm_omni_version:
            return f"vllm/vllm-omni:{self._config.vllm_omni_version}"
        return DEFAULT_VLLM_OMNI_IMAGE
    
    def _ensure_network(self) -> None:
        """Creates the Docker network if it does not exist yet."""
        try:
            self.client.networks.get(DOCKER_NETWORK)
        except docker.errors.NotFound:
            self.client.networks.create(DOCKER_NETWORK, driver="bridge")
    
    def _sanitize_name(self, name: str) -> str:
        """Sanitises a name for use as a Docker container name."""
        # Alphanumeric, hyphens and underscores only
        sanitized = re.sub(r'[^a-zA-Z0-9_-]', '-', name.lower())
        sanitized = re.sub(r'-+', '-', sanitized).strip('-')
        return sanitized[:63]  # Docker limit
    
    def get_container(self, name: str) -> Optional[docker.models.containers.Container]:
        """Fetches a container by name."""
        container_name = vllm_container_name(name)
        try:
            return self.client.containers.get(container_name)
        except docker.errors.NotFound:
            return None
    
    def get_container_status(self, name: str) -> str:
        """Returns the status of a container."""
        container = self.get_container(name)
        if container:
            return container.status
        return "not_found"
    
    def _parse_extra_args(self, extra_args: str) -> Tuple[List[str], Dict[str, str]]:
        """
        Parses extra arguments and extracts environment variables.
        """
        if not extra_args or not extra_args.strip():
            return [], {}
        
        env_vars = {}
        remaining_parts = []
        
        # Process lines and tokens
        for line in extra_args.split("\n"):
            line = line.strip()
            if not line:
                continue
            
            # Extract ENV:KEY=VALUE entries
            if line.startswith("ENV:"):
                env_part = line[4:]
                if "=" in env_part:
                    key, _, value = env_part.partition("=")
                    key = key.strip()
                    value = value.strip()
                    # Allow safe environment variable names only
                    if re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', key):
                        env_vars[key] = value
                continue
            
            remaining_parts.append(line)
        
        # Parse the CLI args
        # shlex destroys JSON quotes, so: extract the JSON blocks first, run
        # shlex over the remainder, then put them back
        arg_string = " ".join(remaining_parts)
        
        # Block shell injection characters (but allow the JSON characters {}"')
        if re.search(r'[;&|`$!#]', arg_string):
            arg_string = re.sub(r'[;&|`$!#]', '', arg_string)
        
        # Protect JSON blocks {...} (nested and repeated ones too)
        json_placeholders = {}
        
        def _protect_json(s):
            """Replaces every {} block with a placeholder."""
            result = []
            depth = 0
            start = -1
            last_end = 0
            counter = 0
            for i, c in enumerate(s):
                if c == '{' and depth == 0:
                    start = i
                    depth = 1
                elif c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0 and start >= 0:
                        json_str = s[start:i+1]
                        placeholder = f"__JSON_{counter}__"
                        counter += 1
                        json_placeholders[placeholder] = json_str
                        result.append(s[last_end:start])
                        result.append(placeholder)
                        last_end = i + 1
                        start = -1
            result.append(s[last_end:])
            return "".join(result)
        
        protected = _protect_json(arg_string)
        
        try:
            cmd_args = shlex.split(protected)
        except ValueError:
            cmd_args = protected.split()
        
        # Replace the placeholders with the original JSON
        cmd_args = [json_placeholders.get(a, a) for a in cmd_args]
        
        return cmd_args, env_vars
    
    # =================================================================
    # Central resolution
    # These helpers are side-effect free and are used by BOTH paths -
    # start_vllm_container and compute_expected_spec. Drift between the start
    # path and the target path is therefore structurally impossible.
    # =================================================================

    def resolve_model_image(self, model: "ModelConfig") -> ResolvedImage:
        """Resolves the Docker image of a model.

        Priority: image_override -> model.vllm_version -> global version
        -> DEFAULT_*_IMAGE constant.

        For Omni models ``model.vllm_version`` names the ``vllm/vllm-omni``
        tag. For recipe models the recipe base tag follows the resolved
        per-model version (no longer the global default).
        """
        type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, MODEL_TYPE_DEFAULTS["chat"])
        uses_omni = bool(type_defaults.get("uses_omni_runtime", False))
        per_model = (getattr(model, "vllm_version", "") or "").strip()

        # image_override beats everything, recipes included (unchanged behaviour).
        override = (getattr(model, "image_override", "") or "").strip()
        if override:
            return ResolvedImage(image=override, base_image=override, recipe="",
                                 source="override", version=_image_tag(override),
                                 uses_omni=uses_omni)

        if uses_omni:
            if per_model:
                base, source = f"vllm/vllm-omni:{per_model}", "model"
            elif self._config and self._config.vllm_omni_version:
                base, source = f"vllm/vllm-omni:{self._config.vllm_omni_version}", "global"
            else:
                base, source = DEFAULT_VLLM_OMNI_IMAGE, "default"
            return ResolvedImage(image=base, base_image=base, recipe="", source=source,
                                 version=_image_tag(base), uses_omni=True)

        if per_model:
            base, source = f"vllm/vllm-openai:{per_model}", "model"
        elif self._config and self._config.vllm_version:
            base, source = f"vllm/vllm-openai:{self._config.vllm_version}", "global"
        else:
            base, source = DEFAULT_VLLM_IMAGE, "default"

        recipe_name = type_defaults.get("image_recipe")
        if recipe_name and recipe_name in IMAGE_RECIPES:
            base_tag = _image_tag(base)
            image = f"vllm/vllm-openai:{base_tag}-{IMAGE_RECIPES[recipe_name]['tag_suffix']}"
            return ResolvedImage(image=image, base_image=base, recipe=recipe_name,
                                 source=source, version=base_tag, uses_omni=False)

        return ResolvedImage(image=base, base_image=base, recipe="", source=source,
                             version=_image_tag(base), uses_omni=False)

    def resolve_omni_deploy_dir(self, image: str) -> str:
        """Determines the vllm_omni/deploy directory of an Omni image.

        The result is cached in memory per image tag; the probe run happens
        lazily on first need, not at service start. On failure
        OMNI_DEPLOY_DIR_DEFAULT applies, with a warning in the log.

        If the image is missing locally the default is returned WITHOUT a
        cache entry - it is probed again after a later pull.
        """
        if not image:
            return OMNI_DEPLOY_DIR_DEFAULT
        cached = self._omni_deploy_dir_cache.get(image)
        if cached:
            return cached

        try:
            self.client.images.get(image)
        except docker.errors.ImageNotFound:
            return OMNI_DEPLOY_DIR_DEFAULT
        except Exception as e:
            print(f"⚠️  Omni-Deploy-Pfad: Image '{image}' nicht prüfbar ({e}) — nutze Default")
            return OMNI_DEPLOY_DIR_DEFAULT

        probe = ("import vllm_omni,os;"
                 "print(os.path.join(os.path.dirname(vllm_omni.__file__),'deploy'))")
        container = None
        try:
            container = self.client.containers.run(
                image, entrypoint=["python3"], command=["-c", probe],
                detach=True, network_disabled=True, labels={"managed-by": MANAGER_LABEL})
            container.wait(timeout=60)
            raw = container.logs(stdout=True, stderr=False)
            text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            path = ""
            for line in reversed(text.strip().splitlines()):
                line = line.strip()
                if line.startswith("/"):
                    path = line
                    break
            if path:
                self._omni_deploy_dir_cache[image] = path
                return path
            raise ValueError("keine verwertbare Ausgabe")
        except Exception as e:
            print(f"⚠️  Omni-Deploy-Pfad für '{image}' nicht ermittelbar ({e}) — "
                  f"nutze Default {OMNI_DEPLOY_DIR_DEFAULT}")
            self._omni_deploy_dir_cache[image] = OMNI_DEPLOY_DIR_DEFAULT
            return OMNI_DEPLOY_DIR_DEFAULT
        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass

    def _resolve_device_ids(self, model: "ModelConfig",
                            strict: bool = True) -> Tuple[List[str], Optional[str]]:
        """Determines the device IDs of a model (GPU indices or MIG device).

        strict=True (start path) reports missing valid GPUs as an error,
        strict=False (target computation) returns the empty list instead.
        """
        if model.mig_device:
            return [model.mig_device], None
        all_gpu_indices = {gpu.index for gpu in gpu_discovery.gpus}
        device_ids = [str(g) for g in model.gpu_ids if g in all_gpu_indices]
        if strict and not device_ids:
            return [], "Keine gültigen GPU-IDs angegeben"
        return device_ids, None

    def build_vllm_command(self, model: "ModelConfig",
                           device_ids: List[str]) -> Tuple[List[str], List[str], Dict[str, str]]:
        """Builds (entrypoint, cmd, env) for a vLLM container.

        Side-effect free: writes no files and starts no builds. The only
        exception is the cached deploy-path lookup for Omni images, which
        starts one short probe container per image exactly once.

        The entrypoint is overridden for ALL vLLM containers and the command
        is passed in positional ``vllm serve`` style. The ``--model`` flag is
        dropped entirely (deprecated in 0.27).
        """
        type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, MODEL_TYPE_DEFAULTS["chat"])
        uses_omni = bool(type_defaults.get("uses_omni_runtime", False))
        extra_args = model.extra_args or ""

        if model.mig_device:
            num_gpus = 1
        else:
            num_gpus = len(device_ids) if device_ids else max(1, len(model.gpu_ids))

        if uses_omni:
            # vLLM-Omni runtime: simplified parameters (no KV cache management
            # for diffusion/TTS).
            cmd = [
                "vllm", "serve", model.hf_model_id,
                "--omni",
                "--served-model-name", model.name, model.hf_model_id,
                "--host", "0.0.0.0",
                "--port", "8000",
                "--tensor-parallel-size", str(num_gpus),
            ]
            if getattr(model, "trust_remote_code", False):
                cmd.append("--trust-remote-code")

            deploy_cfg = getattr(model, "deploy_config", "") or type_defaults.get("omni_stage_config", "")
            has_deploy_config = False
            if deploy_cfg and "--deploy-config" not in extra_args and "--stage-configs-path" not in extra_args:
                deploy_dir = self.resolve_omni_deploy_dir(self.resolve_model_image(model).image)
                cmd.extend(["--deploy-config", f"{deploy_dir.rstrip('/')}/{deploy_cfg}.yaml"])
                has_deploy_config = True

            # gpu-memory-utilization only without a deploy config (the YAML brings
            # its own per-stage values).
            if not has_deploy_config and "--gpu-memory-utilization" not in extra_args:
                cmd.extend(["--gpu-memory-utilization", "0.90"])

            if not has_deploy_config:
                type_extra = type_defaults.get("default_extra_args", "")
                if type_extra:
                    for arg in type_extra.split():
                        if arg not in extra_args and arg not in cmd:
                            cmd.append(arg)

            extra_cmd, extra_env = self._parse_extra_args(model.extra_args)
            if extra_cmd:
                cmd.extend(extra_cmd)

            if model_audio_watermark_active(model):
                cmd.extend(["--watermark-config",
                            json.dumps(WATERMARK_AUDIO_CONFIG, separators=(",", ":"), sort_keys=True)])
        else:
            max_seqs = num_gpus * 64
            max_batched_tokens = max(8192, (model.max_model_len or 32768) // 2)

            cmd = [
                "vllm", "serve", model.hf_model_id,
                "--served-model-name", model.name, model.hf_model_id,
                "--tensor-parallel-size", str(num_gpus),
                "--host", "0.0.0.0",
                "--port", "8000",
                "--max-num-seqs", str(max_seqs),
                "--max-num-batched-tokens", str(max_batched_tokens),
            ]
            # --gpu-memory-utilization is deliberately not set: vLLM sizes the
            # extensible KV cache from the memory that is free after warmup.
            # Set it in the extra args when a GPU is shared with other work.
            if getattr(model, "trust_remote_code", False):
                cmd.append("--trust-remote-code")

            type_extra = type_defaults.get("default_extra_args", "")
            if type_extra:
                for arg in type_extra.split():
                    if arg not in extra_args and arg not in cmd:
                        cmd.append(arg)

            if model.quantization and model.quantization not in ("none", "auto"):
                cmd.extend(["--quantization", model.quantization])

            if model.max_model_len and model.max_model_len > 0:
                cmd.extend(["--max-model-len", str(model.max_model_len)])

            extra_cmd, extra_env = self._parse_extra_args(model.extra_args)
            if extra_cmd:
                cmd.extend(extra_cmd)

            # Text watermark. The key is read from a mounted file (the start
            # path writes it), so it never appears in the command. `enforce`
            # is what separates the two modes: strict overrides every
            # request-level opt-out, managed leaves room for exempt aliases.
            if model_watermark_active(model, self._config):
                profile = active_watermark_profile(self._config)
                wm_config = {
                    "algorithm": profile["algorithm"],
                    "context_width": int(profile.get("context_width", 4)),
                    "enforce": watermark_mode(model) == "strict",
                    "key_file": f"{WATERMARK_KEY_MOUNT_DIR}/{profile['id']}.key",
                }
                cmd.extend(["--watermark-config",
                            json.dumps(wm_config, separators=(",", ":"), sort_keys=True)])

        # Chat template flag (only the start path writes the file itself)
        if _model_needs_inline_chat_template(model):
            cmd.extend(["--chat-template", CHAT_TEMPLATE_CONTAINER_PATH])

        # =============================================================
        # Environment variables
        # =============================================================
        env: Dict[str, str] = {}
        if not model.mig_device:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(len(device_ids)))
        env.update({
            "VLLM_LOGGING_LEVEL": "INFO",
            "HF_HOME": "/root/.cache/huggingface",
        })

        # MOSS deploy configs set stage 1 max_model_len=196608 (> the derived
        # max_position_embeddings=40960). Without this env variable vLLM rejects
        # the value and the codec stage dies on startup (exit 1).
        _active_deploy_cfg = getattr(model, "deploy_config", "") or type_defaults.get("omni_stage_config", "")
        if isinstance(_active_deploy_cfg, str) and _active_deploy_cfg.startswith("moss_"):
            env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

        hf_token = os.environ.get("HF_TOKEN", "")
        if not hf_token and self._config and self._config.hf_token:
            hf_token = self._config.hf_token
        if hf_token:
            env["HF_TOKEN"] = hf_token

        type_env = type_defaults.get("default_env", {})
        if type_env:
            env.update(type_env)

        if extra_env:
            env.update(extra_env)

        if model.extra_env and model.extra_env.strip():
            for line in model.extra_env.strip().splitlines():
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    key, _, value = line.partition("=")
                    env[key.strip()] = value.strip()

        # The ENTRYPOINT is overridden for ALL vLLM containers.
        return [], cmd, env

    # =================================================================
    # Consistency check (actual/target comparison)
    # compute_expected_spec is SIDE-EFFECT FREE: it writes NO files and starts
    # NO builds. Command, env and image come from the same helpers the start
    # path uses (build_vllm_command, resolve_model_image), so the two cannot
    # drift apart.
    # =================================================================

    # `--model` stays listed so that a container started in `--model` style does
    #   NOT produce drift against the positional target state (or vice versa).
    # `--enable-chunked-prefill`/`--enable-prefix-caching` are defaults as of
    #   the V1 engine; they are ignored in both directions so that existing
    #   models carrying the flag explicitly stay drift-free.
    _ARG_IGNORE = {"--host", "--port", "--served-model-name", "--model",
                   "--tensor-parallel-size", "--omni", "--deploy-config",
                   "--chat-template",
                   "--enable-chunked-prefill", "--enable-prefix-caching"}
    _ENV_IGNORE = {"CUDA_VISIBLE_DEVICES", "HF_HOME", "TRANSFORMERS_CACHE",
                   "VLLM_LOGGING_LEVEL", "HF_TOKEN"}

    def compute_expected_spec(self, model: "ModelConfig") -> dict:
        """Computes the expected (target) setup of a model WITHOUT side effects.

        Uses exactly the same helpers as start_vllm_container:
        resolve_model_image() and build_vllm_command(). The start logic is no
        longer mirrored by hand here - drift between the start path and the
        target path is therefore structurally impossible.
        """
        device_ids, _ = self._resolve_device_ids(model, strict=False)
        entrypoint, cmd, env = self.build_vllm_command(model, device_ids)
        resolved = self.resolve_model_image(model)

        return {"image": resolved.image, "cmd": cmd, "env": env,
                "device_ids": device_ids, "uses_omni": resolved.uses_omni,
                "entrypoint": entrypoint, "resolved_image": resolved,
                "container_name": vllm_container_name(model.name)}

    def _normalize_args(self, cmd: List[str]) -> Tuple[Dict[str, str], set]:
        """Splits a command list into (value flags, boolean flags), ignoring
        mandatory/derived flags and positionals. Order-independent."""
        flags, bools = {}, set()
        toks = [t for t in (cmd or []) if t]
        i = 0
        while i < len(toks):
            t = toks[i]
            if isinstance(t, str) and t.startswith("--"):
                if i + 1 < len(toks) and not str(toks[i + 1]).startswith("--"):
                    flags[t] = str(toks[i + 1])
                    i += 2
                else:
                    bools.add(t)
                    i += 1
            else:
                i += 1
        for k in list(flags):
            if k in self._ARG_IGNORE:
                del flags[k]
        bools -= self._ARG_IGNORE
        return flags, bools

    @staticmethod
    def _mask_val(key: str, value, reveal: bool) -> str:
        """Masks the values of sensitive keys unless reveal=True."""
        if value is None:
            return "—"
        s = str(value)
        if reveal:
            return s
        kl = str(key).lower()
        if any(t in kl for t in ("token", "key", "secret", "password", "passwd", "auth")):
            if len(s) <= 8:
                return "****"
            return s[:4] + "…" + s[-2:]
        return s

    def _compare_container(self, model, expected, container, reveal_secrets=False):
        """Compares the expected target state against a running container.
        Returns (types, detail_lines, aspects)."""
        types, details, aspects = [], [], set()
        attrs = container.attrs or {}
        conf = attrs.get("Config", {}) or {}

        # --- Image (type D) ---
        actual_image = conf.get("Image", "") or ""
        if expected and actual_image and actual_image != expected["image"]:
            types.append("D")
            aspects.add("image")
            # Report a pure tag difference as a "version" difference (cosmetic;
            # the aspect stays "image" so that "adopt actual" keeps working)
            if _image_repo(actual_image) == _image_repo(expected["image"]):
                details.append(f"Version: Soll `{_image_tag(expected['image'])}` ↔ "
                               f"Ist `{_image_tag(actual_image)}` "
                               f"(Image `{_image_repo(actual_image)}`)")
            else:
                details.append(f"Image: Soll `{expected['image']}` ↔ Ist `{actual_image}`")

        # --- Args/env (type C) ---
        if expected:
            exp_flags, exp_bools = self._normalize_args(expected["cmd"])
            act_flags, act_bools = self._normalize_args(conf.get("Cmd", []) or [])
            for k in sorted(set(exp_flags) | set(act_flags)):
                ev, av = exp_flags.get(k), act_flags.get(k)
                if ev != av:
                    types.append("C")
                    aspects.add("args")
                    details.append(f"Arg {k}: Soll `{self._mask_val(k, ev, reveal_secrets)}` "
                                   f"↔ Ist `{self._mask_val(k, av, reveal_secrets)}`")
            only_exp = exp_bools - act_bools
            only_act = act_bools - exp_bools
            for k in sorted(only_exp):
                types.append("C")
                aspects.add("args")
                details.append(f"Flag {k}: im Soll, fehlt im Ist")
            for k in sorted(only_act):
                types.append("C")
                aspects.add("args")
                details.append(f"Flag {k}: im Ist, nicht im Soll")
            # Env (target keys only, without fixed/secret ignores)
            actual_env = {}
            for e in conf.get("Env", []) or []:
                if "=" in e:
                    k, _, v = e.partition("=")
                    actual_env[k] = v
            for k, v in expected["env"].items():
                if k in self._ENV_IGNORE:
                    continue
                av = actual_env.get(k)
                if av != v:
                    types.append("C")
                    aspects.add("args")
                    details.append(f"Env {k}: Soll `{self._mask_val(k, v, reveal_secrets)}` "
                                   f"↔ Ist `{self._mask_val(k, av, reveal_secrets)}`")

        # --- GPU/MIG (type E) ---
        if expected:
            try:
                dev_reqs = (attrs.get("HostConfig", {}) or {}).get("DeviceRequests", []) or []
                actual_dev = []
                for dr in dev_reqs:
                    actual_dev.extend(dr.get("DeviceIDs", []) or [])
                exp_dev = expected["device_ids"]
                # Only compare when both sides carry a value
                if exp_dev and actual_dev and set(map(str, exp_dev)) != set(map(str, actual_dev)):
                    types.append("E")
                    aspects.add("gpus")
                    details.append(f"GPU/MIG: Soll {exp_dev} ↔ Ist {actual_dev}")
            except Exception:
                pass

        return list(dict.fromkeys(types)), details, aspects

    def get_consistency_report(self, reveal_secrets: bool = False) -> List[dict]:
        """Compares config.json (target) against the running containers (actual)."""
        results = []
        ignore = set(getattr(self._config, "consistency_ignore", []) or [])
        # Collect the running/known containers
        containers = {}
        try:
            for c in self.client.containers.list(all=True):
                containers[c.name] = c
        except Exception as e:
            return [{"kind": "error", "model": "—", "container": "—", "types": [],
                     "summary": f"Docker nicht erreichbar: {e}", "aspects": [], "details": []}]

        managed_names = set()
        for name, mdata in self._config.models.items():
            try:
                model = ModelConfig.from_dict(mdata)
            except Exception as e:
                results.append({"kind": "error", "model": name, "container": "—",
                                "types": [], "summary": f"config-Eintrag unlesbar: {e}",
                                "aspects": [], "details": []})
                continue
            replicas = max(1, getattr(model, "replicas", 1))
            # Names come from the shared helper - identical to the start path
            expected_names = [vllm_container_name(rn)
                              for rn in get_replica_names(model.name, replicas)]
            managed_names.update(expected_names)

            # Track the replica index: the target depends on the GPU slice
            running_indexed = [(i, n) for i, n in enumerate(expected_names)
                               if n in containers and containers[n].status == "running"]
            running_names = [n for _, n in running_indexed]

            # Type F: replica count
            if replicas > 1 and len(running_names) != replicas:
                results.append({"kind": "drift", "model": name,
                                "container": f"{len(running_names)}/{replicas} Replicas",
                                "types": ["F"], "aspects": ["replicas"],
                                "summary": f"Replica-Anzahl: Soll {replicas}, läuft {len(running_names)}",
                                "details": [f"Erwartete Container: {', '.join(expected_names)}"]})

            # Type A: nothing is running
            if not running_names:
                if not (replicas > 1):  # already reported above for replicas
                    results.append({"kind": "missing", "model": name, "container": "—",
                                    "types": ["A"], "aspects": [],
                                    "summary": "Soll vorhanden, kein Container läuft",
                                    "details": [f"Erwartet: {expected_names[0]}"]})
                continue

            # If the GPU list does not divide evenly, no per-replica target can be
            # computed. Report it as a config error instead of raising an exception
            # or inventing a wrong target.
            layout_err = validate_replica_layout(model)
            if layout_err:
                results.append({"kind": "error", "model": name, "container": running_names[0],
                                "types": [], "aspects": [],
                                "summary": f"Config-Fehler: {layout_err}",
                                "details": ["Ohne aufgehende GPU-Aufteilung ist kein "
                                            "Replica-Soll berechenbar.",
                                            "Der Startpfad lehnt das Modell mit derselben "
                                            "Meldung ab — GPU-Anzahl oder Replica-Zahl "
                                            "in der Konfiguration korrigieren."]})
                continue

            # Compute the target PER REPLICA. The start path cuts a copy with a GPU
            # slice for each replica; a target computed once per model with the full
            # GPU list would otherwise produce spurious drift in --max-num-seqs
            # (num_gpus x 64) and in the device IDs.
            for idx, cn in running_indexed:
                replica_model = build_replica_model(model, idx, replicas)
                try:
                    expected = self.compute_expected_spec(replica_model)
                except Exception as e:
                    results.append({"kind": "error", "model": name, "container": cn,
                                    "types": [], "aspects": [],
                                    "summary": f"Soll-Berechnung fehlgeschlagen: {e}",
                                    "details": []})
                    continue
                types, details, aspects = self._compare_container(
                    replica_model, expected, containers[cn], reveal_secrets)
                if types:
                    results.append({"kind": "drift", "model": name, "container": cn,
                                    "types": types, "aspects": sorted(aspects),
                                    "summary": "Abweichung: " + ", ".join(
                                        f"Typ {t}" for t in types),
                                    "details": details})
                else:
                    results.append({"kind": "ok", "model": name, "container": cn,
                                    "types": [], "aspects": [],
                                    "summary": "in sync", "details": []})

        # Type B: unmanaged vllm containers
        for cn, c in containers.items():
            if not cn.startswith("vllm-") or cn in managed_names or cn in ignore:
                continue
            labels = (c.attrs.get("Config", {}) or {}).get("Labels", {}) or {}
            mgd = labels.get("managed-by", "")
            note = "" if mgd == MANAGER_LABEL else " (kein Manager-Label)"
            results.append({"kind": "unmanaged", "model": "—", "container": cn,
                            "types": ["B"], "aspects": [],
                            "summary": f"Läuft, kein config-Eintrag{note}",
                            "details": [f"Status: {c.status}",
                                        f"Image: {(c.attrs.get('Config', {}) or {}).get('Image', '?')}"]})
        return results

    def apply_actual_to_config(self, config_mgr, model_name: str, aspect: str) -> str:
        """Adopts the actual state of one aspect into config.json (no Docker access).
        aspect is one of {args, image, gpus, replicas}. Writes a backup first."""
        if model_name not in self._config.models:
            return f"❌ Modell '{model_name}' nicht in der Konfiguration."
        try:
            model = ModelConfig.from_dict(self._config.models[model_name])
        except Exception as e:
            return f"❌ config-Eintrag unlesbar: {e}"

        cn = vllm_container_name(model.name)
        container = self.get_container(model.name)
        if container is None:
            # Try replica 0
            try:
                container = self.client.containers.get(
                    vllm_container_name(f'{model.name}-0'))
            except Exception:
                container = None
        if container is None:
            return f"❌ Kein laufender Container für '{model_name}' gefunden."
        attrs = container.attrs or {}
        conf = attrs.get("Config", {}) or {}

        # Backup
        try:
            import shutil
            cfg_path = getattr(config_mgr, "config_file", CONFIG_FILE)
            bak = cfg_path.with_name(f"config.json.bak-{datetime.now():%Y%m%d-%H%M%S}")
            shutil.copy(cfg_path, bak)
        except Exception as e:
            return f"❌ Backup fehlgeschlagen, abgebrochen: {e}"

        changed = ""
        if aspect == "image":
            actual = conf.get("Image", "")
            if not actual:
                return "❌ Konnte Ist-Image nicht ermitteln."
            old = model.image_override
            config_mgr.update_model(model_name, image_override=actual)
            changed = f"image_override: `{old or '(leer)'}` → `{actual}`"
        elif aspect == "replicas":
            replicas = max(1, getattr(model, "replicas", 1))
            running = 0
            for i in range(max(replicas, 16)):
                nm = vllm_container_name(f'{model.name}-{i}')
                c = None
                try:
                    c = self.client.containers.get(nm)
                except Exception:
                    break
                if c and c.status == "running":
                    running += 1
            running = running or 1
            old = replicas
            config_mgr.update_model(model_name, replicas=running)
            changed = f"replicas: {old} → {running}"
        elif aspect == "gpus":
            dev_reqs = (attrs.get("HostConfig", {}) or {}).get("DeviceRequests", []) or []
            actual_dev = []
            for dr in dev_reqs:
                actual_dev.extend(dr.get("DeviceIDs", []) or [])
            if not actual_dev:
                return "❌ Konnte Ist-Geräte nicht ermitteln."
            # MIG format "GPU:instance" contains ':' -> goes into mig_device, else gpu_ids
            if any(":" in str(d) for d in actual_dev):
                config_mgr.update_model(model_name, mig_device=str(actual_dev[0]), gpu_ids=[])
                changed = f"mig_device → `{actual_dev[0]}`"
            else:
                try:
                    ids = [int(d) for d in actual_dev]
                except Exception:
                    ids = model.gpu_ids
                config_mgr.update_model(model_name, gpu_ids=ids, mig_device="")
                changed = f"gpu_ids → {ids}"
        elif aspect == "args":
            # Write the actual args (minus mandatory/derived) back into extra_args
            act_flags, act_bools = self._normalize_args(conf.get("Cmd", []) or [])
            parts = []
            for k, v in act_flags.items():
                if k == "--watermark-config":
                    continue  # owned by the marking mode, never part of extra_args
                parts.append(f"{k} {v}")
            for b in sorted(act_bools):
                parts.append(b)
            new_extra = " ".join(parts)
            old = model.extra_args
            config_mgr.update_model(model_name, extra_args=new_extra)
            changed = f"extra_args ← Ist-Args ({len(parts)} Flags)\n  alt: `{old}`\n  neu: `{new_extra}`"
        else:
            return f"❌ Unbekannter Aspekt: {aspect}"

        return f"✅ Übernommen für '{model_name}'.\n{changed}\nBackup: {bak.name}\n\n" \
               f"Hinweis: Der laufende Container wurde NICHT verändert. Die Änderung wirkt " \
               f"beim nächsten Start/Restart."

    def start_vllm_container(self, model: ModelConfig) -> Tuple[bool, str]:
        """Starts a vLLM container for a model."""
        container_name = vllm_container_name(model.name)

        # Check whether it is already running
        existing = self.get_container(model.name)
        if existing and existing.status == "running":
            return False, f"Container '{model.name}' läuft bereits"

        # Remove the old container if present
        if existing:
            try:
                existing.remove(force=True)
            except docker.errors.APIError:
                pass

        # Load the type defaults
        type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, MODEL_TYPE_DEFAULTS["chat"])

        # =================================================================
        # GPU/MIG device assignment
        # =================================================================

        device_ids, dev_err = self._resolve_device_ids(model, strict=True)
        if dev_err:
            return False, dev_err

        # =================================================================
        # Command/env via the shared builder
        # Identical to compute_expected_spec - no more mirroring.
        # =================================================================

        entrypoint, cmd, environment = self.build_vllm_command(model, device_ids)

        # Materialise the chat template as a file (side effect - deliberately NOT
        # in the builder; the builder only sets the corresponding flag).
        template_volume = {}
        if _model_needs_inline_chat_template(model):
            template_dir = CONFIG_DIR / "templates"
            template_dir.mkdir(parents=True, exist_ok=True)
            template_file = template_dir / f"{model.name}_chat_template.jinja2"
            template_file.write_text(model.chat_template.strip())
            template_volume = {str(template_file.absolute()):
                               {"bind": CHAT_TEMPLATE_CONTAINER_PATH, "mode": "ro"}}

        # =================================================================
        # Volumes
        # =================================================================

        HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        volumes = {
            str(HF_CACHE_DIR.absolute()): {
                "bind": "/root/.cache/huggingface",
                "mode": "rw"
            }
        }
        volumes.update(template_volume)

        # Watermark key file (side effect - the builder only sets the flag)
        if model_watermark_active(model, self._config):
            wm_profile = active_watermark_profile(self._config)
            wm_key_file = write_watermark_key_file(wm_profile)
            volumes[str(wm_key_file.absolute())] = {
                "bind": f"{WATERMARK_KEY_MOUNT_DIR}/{wm_profile['id']}.key", "mode": "ro"}

        # =================================================================
        # Image selection via the central resolver
        # image_override > per-model version > global version > default
        # =================================================================

        resolved = self.resolve_model_image(model)
        vllm_image = resolved.image

        # Fail closed: a model that is meant to be marked does not start on an
        # image that is known to be too old to mark.
        if model_watermark_active(model, self._config) or model_audio_watermark_active(model):
            wm_level, wm_msg = watermark_image_check(resolved)
            if wm_level == "block":
                return False, wm_msg

        if resolved.needs_build:
            # Recipe image: does it exist locally? If not, build it automatically -
            # the base tag follows the resolved per-model version.
            try:
                self.client.images.get(vllm_image)
            except docker.errors.ImageNotFound:
                build_ok, build_msg = self._build_recipe_image(resolved.recipe, resolved.base_image)
                if build_ok:
                    vllm_image = build_msg  # build_msg carries the image name on success
                else:
                    return False, (f"Rezept-Image fehlt und Build fehlgeschlagen: {build_msg}\n\n"
                                   "Alternative: Manuell bauen oder 'Docker Image Override' im Modell setzen.")

        # =================================================================
        # Port mapping (for models with direct access)
        # =================================================================
        
        ports = {}
        if type_defaults.get("needs_host_port", False):
            host_port = model.host_port if model.host_port > 0 else self._find_free_host_port()
            if host_port > 0:
                ports = {"8000/tcp": ("127.0.0.1", host_port)}
        
        # =================================================================
        # Start the container
        # =================================================================
        
        try:
            # The entrypoint is overridden for ALL vLLM containers (entrypoint=[])
            # and the full command is passed in positional `vllm serve` style.
            # Official Omni images define no entrypoint anyway; for the standard
            # images the positional style avoids the `--model` flag that was
            # deprecated in 0.27. The value comes from build_vllm_command().
            #
            container = self.client.containers.run(
                vllm_image,
                command=cmd,
                entrypoint=entrypoint,
                name=container_name,
                detach=True,
                environment=environment,
                device_requests=[
                    docker.types.DeviceRequest(
                        device_ids=device_ids,
                        capabilities=[["gpu"]]
                    )
                ],
                volumes=volumes,
                ports=ports if ports else None,
                network=DOCKER_NETWORK,
                shm_size=gpu_discovery.get_recommended_shm_size(),
                restart_policy={"Name": "unless-stopped"},
                labels={
                    "managed-by": MANAGER_LABEL,
                    "model-name": model.name,
                    "model-type": model.model_type,
                }
            )
            
            # Assemble the success message
            type_label = MODEL_TYPES.get(model.model_type, model.model_type)
            info_parts = [f"Container gestartet ({type_label}): {container.short_id}"]
            
            if model.mig_device:
                info_parts.append(f"MIG {model.mig_device}")
            
            if ports:
                port_num = list(ports.values())[0]
                info_parts.append(f"Port {port_num}")
            
            warnings = []
            if not model.mig_device and len(device_ids) > 1:
                int_ids = [int(g) for g in device_ids]
                
                if gpu_discovery.has_nvlink:
                    if not gpu_discovery.are_gpus_nvlink_connected(int_ids):
                        warnings.append("⚠️ GPUs nicht per NVLink verbunden — TP-Performance reduziert")
                else:
                    warnings.append("ℹ️ Kein NVLink — TP via PCIe")
                
                selected_gpus = [gpu_discovery.get_gpu(i) for i in int_ids]
                vram_sizes = {g.memory_gb for g in selected_gpus if g}
                if len(vram_sizes) > 1:
                    min_vram = min(vram_sizes)
                    max_vram = max(vram_sizes)
                    warnings.append(f"⚠️ Gemischte GPUs ({min_vram}–{max_vram} GB)")
            
            result = " | ".join(info_parts)
            if warnings:
                result += " | " + " | ".join(warnings)
            return True, result
        
        except docker.errors.ImageNotFound:
            return False, f"Docker Image '{vllm_image}' nicht gefunden. Bitte erst 'Images ziehen' ausführen."
        except docker.errors.APIError as e:
            return False, f"Docker API Fehler: {str(e)}"
    
    def _build_recipe_image(self, recipe_name: str, base_image: str) -> Tuple[bool, str]:
        """Builds an image from a recipe. Delegates to ImageBuilder."""
        builder = ImageBuilder(self.client)
        return builder.build_recipe(recipe_name, base_image)
    
    def _find_free_host_port(self) -> int:
        """Finds the next free host port for direct container exposure."""
        used_ports = set()
        
        # Collect the ports of running containers
        try:
            for container in self.client.containers.list():
                labels = container.labels or {}
                if labels.get("managed-by") == MANAGER_LABEL:
                    port_bindings = container.attrs.get("HostConfig", {}).get("PortBindings", {}) or {}
                    for bindings in port_bindings.values():
                        if bindings:
                            for b in bindings:
                                try:
                                    used_ports.add(int(b.get("HostPort", 0)))
                                except (ValueError, TypeError):
                                    pass
        except Exception:
            pass
        
        # Collect the ports from the config (including stopped models)
        if self._config:
            for model_data in self._config.models.values():
                hp = model_data.get("host_port", 0)
                if hp > 0:
                    used_ports.add(hp)
        
        # Find the next free port
        for port in range(HOST_PORT_RANGE_START, HOST_PORT_RANGE_END + 1):
            if port not in used_ports:
                return port
        
        return 0  # No free port
    
    def stop_container(self, name: str) -> Tuple[bool, str]:
        """Stops and removes a container."""
        container = self.get_container(name)
        if not container:
            return True, f"Container '{name}' existiert nicht"
        
        try:
            container.stop(timeout=30)
            container.remove()
            return True, f"Container '{name}' gestoppt"
        except docker.errors.APIError as e:
            return False, f"Fehler beim Stoppen: {str(e)}"
    
    def get_container_logs(self, name: str, tail: int = 100) -> str:
        """Fetches the most recent logs of a container."""
        container = self.get_container(name)
        if not container:
            return f"Container '{name}' nicht gefunden"
        
        try:
            logs = container.logs(tail=tail, timestamps=True)
            return logs.decode("utf-8", errors="replace")
        except docker.errors.APIError as e:
            return f"Fehler beim Laden der Logs: {str(e)}"
    
    def start_postgres(self, db_password: str) -> Tuple[bool, str]:
        """Starts the PostgreSQL container for LiteLLM virtual keys."""
        container_name = "litellm-db"
        
        try:
            existing = self.client.containers.get(container_name)
            if existing.status == "running":
                return True, "PostgreSQL läuft bereits"
            try:
                existing.start()
                return True, "PostgreSQL gestartet"
            except docker.errors.APIError:
                # Container is attached to the old network, or some other error - remove and recreate
                existing.remove(force=True)
        except docker.errors.NotFound:
            pass
        
        try:
            container = self.client.containers.run(
                "postgres:16-alpine",
                name=container_name,
                detach=True,
                environment={
                    "POSTGRES_DB": "litellm",
                    "POSTGRES_USER": "litellm",
                    "POSTGRES_PASSWORD": db_password,
                },
                volumes={
                    "litellm-db-data": {"bind": "/var/lib/postgresql/data", "mode": "rw"}
                },
                # No port exposure - reachable inside the Docker network only
                network=DOCKER_NETWORK,
                restart_policy={"Name": "unless-stopped"},
                labels={"managed-by": MANAGER_LABEL},
            )
            
            # Wait for readiness (max 30s)
            import time
            for i in range(15):
                time.sleep(2)
                try:
                    result = container.exec_run(
                        ["pg_isready", "-U", "litellm", "-d", "litellm"],
                        demux=True
                    )
                    if result.exit_code == 0:
                        return True, f"PostgreSQL gestartet: {container.short_id}"
                except Exception:
                    pass
            
            return False, "PostgreSQL gestartet, aber Readiness-Timeout (30s)"
        
        except docker.errors.ImageNotFound:
            return False, "Docker Image 'postgres:16-alpine' nicht gefunden. Bitte pullen."
        except docker.errors.APIError as e:
            return False, f"Docker API Fehler: {str(e)}"
    
    def stop_postgres(self) -> Tuple[bool, str]:
        """Stops the PostgreSQL container (the data stays in the volume)."""
        try:
            container = self.client.containers.get("litellm-db")
            container.stop(timeout=10)
            # Do NOT remove the container - restart_policy brings it back when needed
            # NEVER delete the litellm-db-data volume automatically (it holds every virtual key)
            return True, "PostgreSQL gestoppt (Daten erhalten)"
        except docker.errors.NotFound:
            return True, "PostgreSQL war nicht gestartet"
        except docker.errors.APIError as e:
            return False, f"Fehler: {str(e)}"
    
    # =================================================================
    # Watermark detector and counters
    # =================================================================

    def watermark_detector_image(self, models) -> str:
        """Image for the detector: the newest vLLM image among the marked models.

        The detector only needs the tokenizer library and vLLM's detector
        classes, both of which the vLLM image ships; no extra image is pulled.
        """
        best, best_version = "", None
        for model in models:
            if not model_watermark_active(model, self._config):
                continue
            base = self.resolve_model_image(model).base_image
            version = _version_tuple(_image_tag(base)) or (0, 0, 0)
            if best_version is None or version > best_version:
                best, best_version = base, version
        return best or self.get_vllm_image()

    def start_watermark_detector(self, models) -> Tuple[bool, str]:
        """(Re)creates the detector container. It gets no GPU and no host port."""
        detector_dir = WATERMARK_DIR / "detector"
        if not (detector_dir / "detector.json").exists():
            return False, "Detektor-Konfiguration fehlt"
        image = self.watermark_detector_image(models)
        self.stop_watermark_detector()
        try:
            self._ensure_network()
            container = self.client.containers.run(
                image,
                entrypoint=["python3"],
                command=["/app/wm/wm_detector.py", "--config", "/app/wm/detector.json",
                         "--port", str(WATERMARK_DETECTOR_PORT)],
                name=WATERMARK_DETECTOR_CONTAINER,
                detach=True,
                environment={"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
                             "TRANSFORMERS_OFFLINE": "1"},
                volumes={str(detector_dir.absolute()): {"bind": "/app/wm", "mode": "ro"}},
                network=DOCKER_NETWORK,
                restart_policy={"Name": "unless-stopped"},
                labels={"managed-by": MANAGER_LABEL, "component": "watermark-detector"},
            )
            return True, f"Detektor gestartet: {container.short_id}"
        except docker.errors.ImageNotFound:
            return False, f"Docker Image '{image}' nicht gefunden"
        except docker.errors.APIError as e:
            return False, f"Docker API Fehler: {str(e)}"

    def stop_watermark_detector(self) -> None:
        try:
            self.client.containers.get(WATERMARK_DETECTOR_CONTAINER).remove(force=True)
        except Exception:
            pass

    def watermark_detector_url(self) -> str:
        """URL of the running detector inside the Docker network, or ''."""
        try:
            container = self.client.containers.get(WATERMARK_DETECTOR_CONTAINER)
            if container.status != "running":
                return ""
            networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
            for net_info in networks.values():
                if net_info.get("IPAddress"):
                    return f"http://{net_info['IPAddress']}:{WATERMARK_DETECTOR_PORT}"
        except Exception:
            pass
        return ""

    def read_watermark_counters(self, model) -> Optional[Dict[str, int]]:
        """Watermark request counters of a model, summed over its replicas.

        Returns None when no container answered, and an empty dict when the
        containers answer but do not export the metric (watermark not active).
        """
        totals: Optional[Dict[str, int]] = None
        for replica in get_replica_names(model.name, getattr(model, "replicas", 1)):
            container = self.get_container(replica)
            if container is None or container.status != "running":
                continue
            try:
                networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
                ip = next((n.get("IPAddress") for n in networks.values() if n.get("IPAddress")), "")
                if not ip:
                    continue
                with urllib.request.urlopen(f"http://{ip}:8000/metrics", timeout=3) as resp:
                    counts = parse_watermark_counters(resp.read().decode("utf-8", "replace"))
            except Exception:
                continue
            totals = totals or {}
            for status, value in counts.items():
                totals[status] = totals.get(status, 0) + value
        return totals

    def safe_restart_litellm(self, config_path: Path, api_key: str, 
                              http_direct: bool = False, db_password: str = "") -> Tuple[bool, str]:
        """Safe LiteLLM restart: stop, wait, start again.

        Safety rules:
        - PostgreSQL is NEVER stopped or removed
        - Caddy is NEVER touched
        - 3s pass between stop and start
        """
        import time
        
        # 1. Stop and remove the old container
        try:
            existing = self.client.containers.get("litellm-proxy")
            existing.stop(timeout=15)
            existing.remove()
        except docker.errors.NotFound:
            pass
        except docker.errors.APIError as e:
            print(f"⚠️  LiteLLM-Stop Warnung: {e}")
        
        # 2. Wait briefly (let the Docker network settle)
        time.sleep(3)
        
        # 3. Start again
        return self.start_litellm(config_path, api_key, http_direct, db_password)
    
    def start_litellm(self, config_path: Path, api_key: str, http_direct: bool = False, db_password: str = "") -> Tuple[bool, str]:
        """Starts the LiteLLM proxy container."""
        container_name = "litellm-proxy"
        
        # Start PostgreSQL automatically when a password is configured
        if db_password:
            pg_ok, pg_msg = self.start_postgres(db_password)
            if not pg_ok:
                print(f"⚠️  PostgreSQL-Start fehlgeschlagen: {pg_msg}")
        
        # Remove an existing container and create it again. A plain restart
        # would keep the old mounts, and the mounts depend on the configuration
        # (the watermark policy is mounted only when it is in use). PostgreSQL
        # and its volume are not touched.
        try:
            self.client.containers.get(container_name).remove(force=True)
        except docker.errors.NotFound:
            pass
        except docker.errors.APIError as e:
            return False, f"Docker API Fehler: {str(e)}"

        if not config_path.exists():
            return False, "LiteLLM Config nicht gefunden"
        
        # Port mapping only when direct HTTP is enabled
        ports = {"4000/tcp": ("127.0.0.1", 4000)} if http_direct else {}
        
        litellm_image = self.get_litellm_image()
        
        env = {
            "LITELLM_MASTER_KEY": api_key,
            "UI_USERNAME": "admin",
            "UI_PASSWORD": api_key,
        }
        
        # DATABASE_URL as an env var (not in YAML - protects the password)
        if db_password:
            env["DATABASE_URL"] = f"postgresql://litellm:{db_password}@litellm-db:5432/litellm"

        volumes = {str(config_path.absolute()): {"bind": "/app/config.yaml", "mode": "ro"}}
        # Watermark policy: the callback module has to sit next to the config
        # file; the policy lives in a directory mount so it can be replaced
        # atomically and is picked up without a restart.
        wm_litellm_dir = WATERMARK_DIR / "litellm"
        try:
            wants_policy = "watermark_policy.proxy_handler_instance" in config_path.read_text()
        except OSError:
            wants_policy = False
        if wants_policy and (wm_litellm_dir / "watermark_policy.py").exists() \
                and (wm_litellm_dir / "policy.json").exists():
            volumes[str((wm_litellm_dir / "watermark_policy.py").absolute())] = {
                "bind": "/app/watermark_policy.py", "mode": "ro"}
            volumes[str(wm_litellm_dir.absolute())] = {"bind": "/app/wm_policy", "mode": "ro"}
        
        try:
            container = self.client.containers.run(
                litellm_image,
                command=["--config", "/app/config.yaml", "--port", "4000", "--host", "0.0.0.0"],
                name=container_name,
                detach=True,
                environment=env,
                volumes=volumes,
                ports=ports,
                network=DOCKER_NETWORK,
                restart_policy={"Name": "unless-stopped"},
                labels={"managed-by": MANAGER_LABEL}
            )
            
            port_info = " (HTTP Port 4000 exposed)" if http_direct else ""
            db_info = " + PostgreSQL" if db_password else ""
            return True, f"LiteLLM gestartet: {container.short_id}{port_info}{db_info}"
        
        except docker.errors.ImageNotFound:
            return False, f"Docker Image '{litellm_image}' nicht gefunden"
        except docker.errors.APIError as e:
            return False, f"Docker API Fehler: {str(e)}"
    
    def stop_litellm(self) -> Tuple[bool, str]:
        """Stops the LiteLLM container.

        Safety: PostgreSQL and Caddy are NOT touched.
        The PostgreSQL data (virtual keys) is preserved.
        """
        try:
            container = self.client.containers.get("litellm-proxy")
            container.stop(timeout=15)
            container.remove()
            return True, "LiteLLM gestoppt"
        except docker.errors.NotFound:
            return True, "LiteLLM war nicht gestartet"
        except docker.errors.APIError as e:
            return False, f"Fehler: {str(e)}"
    
    def get_litellm_logs(self, tail: int = 100) -> str:
        """Fetches the LiteLLM logs."""
        try:
            container = self.client.containers.get("litellm-proxy")
            return container.logs(tail=tail).decode("utf-8", errors="replace")
        except docker.errors.NotFound:
            return "LiteLLM Container nicht gefunden"
    
    def start_caddy(self, caddyfile_path: Path) -> Tuple[bool, str]:
        """Starts Caddy for HTTPS."""
        container_name = "caddy-proxy"
        
        try:
            existing = self.client.containers.get(container_name)
            existing.remove(force=True)
        except docker.errors.NotFound:
            pass
        
        if not caddyfile_path.exists():
            return False, "Caddyfile nicht gefunden"
        
        caddy_image = self.get_caddy_image()
        try:
            container = self.client.containers.run(
                caddy_image,
                name=container_name,
                detach=True,
                ports={
                    "80/tcp": 80,
                    "443/tcp": 443,
                },
                volumes={
                    str(caddyfile_path.absolute()): {"bind": "/etc/caddy/Caddyfile", "mode": "ro"},
                    "caddy_data": {"bind": "/data", "mode": "rw"},
                    "caddy_config": {"bind": "/config", "mode": "rw"},
                },
                network=DOCKER_NETWORK,
                restart_policy={"Name": "unless-stopped"},
                labels={"managed-by": MANAGER_LABEL}
            )
            return True, f"Caddy gestartet: {container.short_id}"
        
        except docker.errors.ImageNotFound:
            return False, f"Docker Image '{caddy_image}' nicht gefunden"
        except docker.errors.APIError as e:
            return False, f"Docker API Fehler: {str(e)}"
    
    def stop_caddy(self) -> Tuple[bool, str]:
        """Stops Caddy."""
        try:
            container = self.client.containers.get("caddy-proxy")
            container.stop(timeout=10)
            container.remove()
            return True, "Caddy gestoppt"
        except docker.errors.NotFound:
            return True, "Caddy war nicht gestartet"
    
    def get_container_image(self, container_name: str) -> str:
        """Returns the image of a container (even a stopped one), otherwise ""."""
        try:
            c = self.client.containers.get(container_name)
        except docker.errors.NotFound:
            return ""
        except docker.errors.APIError:
            return ""
        return ((c.attrs or {}).get("Config", {}) or {}).get("Image", "") or ""

    def collect_model_images(self) -> Dict[str, dict]:
        """Collects ALL images referenced by the configuration.

        Iterates over every configured model (not just the running ones) and
        adds the resolved image per model, plus the recipe BASE image where
        applicable, into a deduplicated set. The four global images are always
        included as well.

        Returns ``{image: {"pullable": bool, "kind": str, "models": [...],
        "recipe": str}}``. ``kind`` is one of global | model | override | recipe.
        Recipe images have ``pullable=False`` - they are built, not pulled.
        """
        images: Dict[str, dict] = {}

        def _add(name, kind, pullable, model_name="", recipe=""):
            if not name:
                return
            entry = images.setdefault(name, {"pullable": pullable, "kind": kind,
                                             "models": [], "recipe": recipe})
            # An image that is built somewhere stays non-pullable.
            entry["pullable"] = entry["pullable"] and pullable
            if recipe:
                entry["recipe"] = recipe
            if model_name and model_name not in entry["models"]:
                entry["models"].append(model_name)

        # 1. Global infrastructure images
        _add(self.get_vllm_image(), "global", True)
        _add(self.get_vllm_omni_image(), "global", True)
        _add(self.get_litellm_image(), "global", True)
        _add(self.get_caddy_image(), "global", True)

        # 2. All configured models
        if self._config:
            for name, mdata in (self._config.models or {}).items():
                try:
                    model = ModelConfig.from_dict(mdata)
                except Exception:
                    continue
                try:
                    r = self.resolve_model_image(model)
                except Exception:
                    continue
                kind = "override" if r.source == "override" else "model"
                # The base image is the pull target
                _add(r.base_image, kind, True, model.name)
                if r.needs_build:
                    # Recipe images are built, not pulled
                    _add(r.image, "recipe", False, model.name, recipe=r.recipe)

        return images

    def pull_images(self) -> str:
        """Pulls all Docker images and shows the update status (model-aware)."""
        results = []
        collected = self.collect_model_images()
        images = [img for img, info in collected.items() if info["pullable"]]
        skipped = [(img, info) for img, info in collected.items() if not info["pullable"]]

        for image in images:
            try:
                old_id = None
                try:
                    old_id = self.client.images.get(image).short_id
                except docker.errors.ImageNotFound:
                    pass
                
                self.client.images.pull(image)
                new_image = self.client.images.get(image)
                new_id = new_image.short_id
                
                # Extract the version from the image tag (more reliable than labels)
                tag = image.split(":")[-1] if ":" in image else "latest"
                created = new_image.attrs.get("Created", "")[:10]  # Date only
                
                if old_id and old_id != new_id:
                    results.append(f"✅ {image} AKTUALISIERT")
                    results.append(f"   {old_id} → {new_id} ({created})")
                elif old_id:
                    results.append(f"ℹ️ {image} bereits aktuell ({created})")
                else:
                    results.append(f"✅ {image} heruntergeladen ({created})")
                    
            except docker.errors.APIError as e:
                # Locally built or private images cannot be pulled - that is not an
                # error as long as the image is present.
                local = False
                try:
                    self.client.images.get(image)
                    local = True
                except Exception:
                    pass
                users = ", ".join(collected.get(image, {}).get("models", []))
                if local:
                    results.append(f"ℹ️ {image} lokal vorhanden (Pull nicht möglich)")
                else:
                    results.append(f"❌ {image}: {str(e)}")
                if users:
                    results.append(f"   genutzt von: {users}")

        if skipped:
            results.append("")
            results.append("Rezept-Images (werden gebaut, nicht gezogen):")
            for image, info in skipped:
                users = ", ".join(info.get("models", []))
                mark = "✅" if self._image_present(image) else "⚠️"
                results.append(f"  {mark} {image}" + (f" — {users}" if users else ""))

        results.append("")
        results.append("💡 Nach vLLM-Update: Laufende Modelle neu starten!")
        return "\n".join(results)

    def _image_present(self, image: str) -> bool:
        """True if the image is present locally."""
        try:
            self.client.images.get(image)
            return True
        except Exception:
            return False
    
    def _resolve_image_version(self, image) -> str:
        """
        Determines the actual software version of a Docker image.

        Checks in this order:
        1. Software-specific environment variables (VLLM_VERSION, LITELLM_VERSION)
        2. Other tags on the same image (e.g. latest -> v0.15.1)
        3. OCI labels (filtered, to exclude OS versions such as 22.04)

        Returns:
            Version string, or "" if it cannot be determined
        """
        attrs = image.attrs
        
        # Known OS versions inherited from base images
        OS_VERSIONS = {"22.04", "24.04", "20.04", "18.04", "24.10", "23.10", "23.04"}
        
        # 1. Software-specific environment variables (most reliable source)
        env_list = attrs.get("Config", {}).get("Env", []) or []
        for env_entry in env_list:
            if "=" in env_entry:
                key, _, value = env_entry.partition("=")
                # Software-specific variables only, NOT a generic "VERSION"
                if key in ("VLLM_VERSION", "LITELLM_VERSION") and value:
                    return value
        
        # 2. Check the other tags on the same image
        # When "latest" and "v0.15.1" point at the same image ID,
        # both appear in RepoTags
        repo_tags = attrs.get("RepoTags", []) or []
        version_tags = []
        for rt in repo_tags:
            if ":" in rt:
                t = rt.split(":")[-1]
                # Version tags: v0.x.y, v1.x.y etc.
                # Excluded: "latest", architecture suffixes, OS versions, "main*"
                if t in OS_VERSIONS or t in ("latest",) or t.startswith("main"):
                    continue
                if re.match(r'^v?\d+\.\d+', t):
                    version_tags.append(t)
        
        if version_tags:
            version_tags.sort(key=_semver_sort_key, reverse=True)
            return version_tags[0]
        
        # 3. OCI labels (filtered)
        labels = attrs.get("Config", {}).get("Labels", {}) or {}
        for label_key in ("org.opencontainers.image.version",):
            value = labels.get(label_key, "")
            if value and value not in OS_VERSIONS:
                return value
        
        # 4. Fallback: read the pip version from the image (short container run)
        # Only for vllm images, which often set no env variable
        image_id = attrs.get("Id", "")
        image_tags_str = " ".join(repo_tags)
        
        if "vllm" in image_tags_str:
            try:
                result = self.client.containers.run(
                    image_id,
                    command=["pip", "show", "vllm"],
                    entrypoint="",
                    remove=True,
                    detach=False,
                    stderr=False,
                    network_disabled=True,
                    mem_limit="256m",
                )
                output = result.decode("utf-8", errors="replace") if isinstance(result, bytes) else str(result)
                for line in output.split("\n"):
                    if line.startswith("Version:"):
                        ver = line.split(":", 1)[1].strip()
                        if ver:
                            return f"v{ver}" if not ver.startswith("v") else ver
            except Exception:
                pass  # Container run failed - not a problem
        
        return ""
    
    def get_image_info(self) -> str:
        """Shows detailed information about every referenced image."""
        lines = []
        collected = self.collect_model_images()
        # Stable ordering: global first, then model/override, then recipe images
        order = {"global": 0, "model": 1, "override": 2, "recipe": 3}
        images = sorted(collected, key=lambda i: (order.get(collected[i]["kind"], 9), i))

        for image_name in images:
            info = collected[image_name]
            # Extract the tag from the image name
            tag = image_name.split(":")[-1] if ":" in image_name else "latest"
            
            try:
                image = self.client.images.get(image_name)
                attrs = image.attrs
                
                # Basic info
                created = attrs.get("Created", "")[:19].replace("T", " ")
                size_gb = attrs.get("Size", 0) / (1024**3)
                
                # RepoDigests (unique ID of the image in the registry)
                repo_digests = attrs.get("RepoDigests", [])
                digest_short = ""
                if repo_digests:
                    full_digest = repo_digests[0].split("@")[-1] if "@" in repo_digests[0] else ""
                    digest_short = full_digest[:19] if full_digest else ""
                
                # Determine the actual version (especially for "latest")
                resolved_version = self._resolve_image_version(image)
                
                # Display
                if resolved_version and tag in ("latest", "main-latest"):
                    lines.append(f"✅ {image_name}  →  {resolved_version}")
                else:
                    lines.append(f"✅ {image_name}")
                
                lines.append(f"   Tag: {tag}")
                if resolved_version and resolved_version != tag:
                    lines.append(f"   Version: {resolved_version}")
                lines.append(f"   ID: {image.short_id}")
                lines.append(f"   Build-Datum: {created}")
                
                if digest_short:
                    lines.append(f"   Digest: {digest_short}...")
                    
                lines.append(f"   Größe: {size_gb:.2f} GB")
                
            except docker.errors.ImageNotFound:
                lines.append(f"❌ {image_name}")
                if info["kind"] == "recipe":
                    lines.append(f"   Nicht gebaut (Rezept '{info.get('recipe','')}' — "
                                 f"wird beim Modellstart automatisch erstellt)")
                else:
                    lines.append(f"   Nicht installiert — 'Images ziehen' ausführen")
            if info.get("models"):
                lines.append(f"   Genutzt von: {', '.join(info['models'])}")
            if info["kind"] == "recipe":
                lines.append(f"   Herkunft: Rezept-Build (wird nicht gezogen)")
            elif info["kind"] == "override":
                lines.append(f"   Herkunft: Docker Image Override")
            lines.append("")
        
        lines.append("─" * 50)
        lines.append("💡 Versionen oben konfigurieren, dann 'Images ziehen'")
        lines.append("ℹ️  Bei 'latest': Tatsächliche Version wird aus Image-Metadaten ermittelt")
        return "\n".join(lines)


# =============================================================================
# Docker registry tag lookup
# =============================================================================

def _semver_sort_key(tag: str) -> Tuple:
    """
    Builds a sort key for semantic versioning.
    Sorts by major.minor.patch descending, stable versions before pre-releases.

    Examples: v0.16.0 > v0.15.1 > v0.14.0 > v0.14.0rc2 > v0.14.0rc1
    """
    # Strip the "v" prefix and any suffixes such as "-stable", "-x86_64", "-aarch64"
    clean = tag.lstrip("v").split("-")[0]
    
    # Separate the main version from the pre-release (e.g. "0.14.0rc1" -> "0.14.0", "rc1")
    match = re.match(r'^(\d+)\.(\d+)(?:\.(\d+))?(?:(rc|alpha|beta|dev)(\d+))?', clean)
    if match:
        major, minor = int(match.group(1)), int(match.group(2))
        patch = int(match.group(3)) if match.group(3) else 0
        pre_type = match.group(4)
        pre_num = int(match.group(5)) if match.group(5) else 0
        # Stable releases (no pre-release) get a high value
        pre_order = 1000 if pre_type is None else {"rc": 3, "beta": 2, "alpha": 1, "dev": 0}.get(pre_type, 0)
        return (major, minor, patch, pre_order, pre_num)
    
    # Fallback: tags that cannot be parsed go right to the back
    return (-1, -1, -1, -1, -1)


_TAG_FETCH_CACHE: dict = {}
_TAG_FETCH_TTL_SECONDS = 60.0
_TAG_FETCH_NEG_TTL_SECONDS = 10.0  # cache empty results briefly: no duplicate timeout when offline


def _ttl_cache_tags(fn):
    """Short-lived cache for registry lookups: prevents duplicate network requests
    while the two language instances start up; the refresh button fetches fresh
    data again once the TTL expires. Failures (empty lists) are not cached."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = (fn.__name__, args, tuple(sorted(kwargs.items())))
        hit = _TAG_FETCH_CACHE.get(key)
        now = time.monotonic()
        if hit is not None:
            ttl = _TAG_FETCH_TTL_SECONDS if hit[1] else _TAG_FETCH_NEG_TTL_SECONDS
            if now - hit[0] < ttl:
                return list(hit[1])
        val = fn(*args, **kwargs)
        _TAG_FETCH_CACHE[key] = (now, list(val) if val else [])
        return val
    return wrapper


@_ttl_cache_tags
def fetch_docker_hub_tags(repository: str, limit: int = 100) -> List[str]:
    """
    Fetches the available tags from Docker Hub.

    Uses ordering=-last_updated to get the newest tags first, and paginates
    when needed to capture all version tags.

    NOTE: ordering=-name (alphabetical) is NOT suitable, because with semver
    tags v0.9 > v0.2 > v0.16 lexicographically, which pushes newer versions
    (v0.10+) onto page 2 and beyond.

    Args:
        repository: e.g. "vllm/vllm-openai" or "library/caddy"
        limit: maximum number of tags per page (page_size for the API, max 100)

    Returns:
        List of tags (unfiltered, unsorted - the caller filters and sorts)
    """
    # Official images (such as caddy) need a "library/" prefix
    if "/" not in repository:
        repository = f"library/{repository}"
    
    all_tags = []
    # last_updated: newest tags first -> current versions land on page 1
    url = f"https://hub.docker.com/v2/repositories/{repository}/tags?page_size={limit}&ordering=-last_updated"
    max_pages = 5  # Safety limit: max 500 tags
    
    try:
        for _ in range(max_pages):
            if not url:
                break
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode())
                results = data.get("results", [])
                if not results:
                    break
                all_tags.extend(tag["name"] for tag in results)
                
                # Keep paginating only while there could still be v-tags
                # and we do not have enough release tags yet
                next_url = data.get("next")
                version_tags = [t for t in all_tags if t.startswith("v")]
                if len(version_tags) >= 50 or not next_url:
                    break
                url = next_url
        
        return all_tags
    except Exception as e:
        print(f"Fehler beim Abrufen von Docker Hub Tags für {repository}: {e}")
        return []


@_ttl_cache_tags
def fetch_ghcr_tags(repository: str, limit: int = 30) -> List[str]:
    """
    Fetches the available tags from the GitHub Container Registry via the GitHub API.

    Args:
        repository: e.g. "berriai/litellm"
        limit: maximum number of tags

    Returns:
        List of tags
    """
    # Use the GitHub releases API rather than GHCR directly (more reliable for public repos)
    owner, repo = repository.split("/")
    url = f"https://api.github.com/repos/{owner}/{repo}/releases?per_page={limit}"
    
    try:
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "GPU-LLM-Manager"
        })
        with urllib.request.urlopen(req, timeout=10) as response:
            releases = json.loads(response.read().decode())
            tags = []
            for release in releases:
                tag = release.get("tag_name", "")
                if tag:
                    tags.append(tag)
            return tags
    except Exception as e:
        print(f"Fehler beim Abrufen von GitHub Releases für {repository}: {e}")
        return []


def get_available_vllm_versions() -> List[str]:
    """Fetches the available vLLM versions, sorted by version number (newest first)."""
    tags = fetch_docker_hub_tags("vllm/vllm-openai", limit=100)
    # Filter down to meaningful versions (v*), but without architecture suffixes
    # v0.16.0 OK, v0.16.0.post1 OK, v0.16.0-x86_64 no, v0.16.0-aarch64 no
    # Plain release tags only: v0.35.0 and v0.35.0.post1, but no architecture
    # or variant builds (v0.35.0-aarch64, -efa, -cu129, ...).
    filtered = [t for t in tags if re.fullmatch(r"v\d+\.\d+\.\d+(\.post\d+)?", t)]
    # Sort by semantic versioning (newest first)
    filtered.sort(key=_semver_sort_key, reverse=True)
    # Deduplicate (in case pagination returns duplicates)
    seen = set()
    deduped = []
    for t in filtered:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    # "latest" goes right at the top
    deduped.insert(0, "latest")
    return deduped[:30] if deduped else ["latest", "v0.35.0", "v0.34.0"]


def get_available_vllm_omni_versions() -> List[str]:
    """Fetches the available vLLM-Omni versions, sorted by version number (newest first)."""
    tags = fetch_docker_hub_tags("vllm/vllm-omni", limit=100)
    # Plain release tags only: v0.35.0 and v0.35.0.post1, but no architecture
    # or variant builds (v0.35.0-aarch64, -efa, -cu129, ...).
    filtered = [t for t in tags if re.fullmatch(r"v\d+\.\d+\.\d+(\.post\d+)?", t)]
    filtered.sort(key=_semver_sort_key, reverse=True)
    seen = set()
    deduped = [t for t in filtered if t not in seen and not seen.add(t)]
    deduped.insert(0, "latest")
    return deduped[:30] if deduped else ["latest", "v0.34.0"]


def get_available_litellm_versions() -> List[str]:
    """Fetches the available LiteLLM versions from GitHub releases, sorted by version number."""
    tags = fetch_ghcr_tags("BerriAI/litellm", limit=50)
    # Release tags only (v1.113.1), no dev or rc builds. "main-stable" follows
    # the latest stable build and is the default.
    filtered = sorted({t for t in tags if re.fullmatch(r"v\d+\.\d+\.\d+(-stable)?", t)},
                      key=_semver_sort_key, reverse=True)
    return filtered[:15] + ["main-stable", "main-latest"]


def get_available_caddy_versions() -> List[str]:
    """Fetches the available Caddy versions, sorted by version number (newest first)."""
    tags = fetch_docker_hub_tags("caddy", limit=100)
    # Filter: versions (X.Y.Z) only, nothing OS-specific
    filtered = []
    for t in tags:
        # Only tags such as "2.9.1", "2.11.0-beta.2", not "2.9.1-alpine"
        if re.match(r'^\d+\.\d+\.\d+(-[\w.]+)?$', t) and "alpine" not in t and "windows" not in t:
            filtered.append(t)
    # Sort by semantic versioning (newest first)
    filtered.sort(key=_semver_sort_key, reverse=True)
    filtered.insert(0, "latest")
    return filtered[:15] if filtered else ["latest", "2.9.1", "2.8.4"]


# =============================================================================
# Config manager class
# =============================================================================

class ConfigManager:
    """Manages the application configuration."""
    
    def __init__(self, config_dir: Path):
        self.config_dir = config_dir
        self.config_file = config_dir / "config.json"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.config = self._load()
        self._migrate_config()
    
    def _migrate_config(self) -> None:
        """One-off migration of older config formats."""
        migrated = False
        
        for name, model_data in self.config.models.items():
            # Migration v2->v3: is_omni=True -> model_type
            if model_data.get("is_omni", False) and not model_data.get("model_type"):
                model_data["model_type"] = "image_generation"
                model_data["is_omni"] = False
                migrated = True
            
            # Make sure model_type exists (old configs without the field)
            if "model_type" not in model_data:
                model_data["model_type"] = "chat"
                migrated = True
            
            # Migrate deprecated types (e.g. omni -> image_generation)
            if model_data.get("model_type") in _DEPRECATED_TYPE_MAP:
                old_type = model_data["model_type"]
                model_data["model_type"] = _DEPRECATED_TYPE_MAP[old_type]
                print(f"   ℹ️  Modell '{name}': Typ '{old_type}' → '{model_data['model_type']}'")
                migrated = True
        
        if migrated:
            self._save()
            print("   ℹ️  Config-Migration durchgeführt")
    
    def _load(self) -> AppConfig:
        """Loads the configuration from disk."""
        if self.config_file.exists():
            try:
                with open(self.config_file, "r") as f:
                    data = json.load(f)
                return AppConfig.from_dict(data)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warnung: Fehlerhafte Config, erstelle neue: {e}")
        
        # Create a new config
        config = AppConfig()
        config.hf_token = os.environ.get("HF_TOKEN", "")
        self._save(config)
        return config
    
    def _save(self, config: Optional[AppConfig] = None) -> None:
        """Saves the configuration."""
        if config is None:
            config = self.config
        # config.json holds the master key, the database password, the HF
        # token and the watermark keys: readable by the service user only.
        fd = os.open(str(self.config_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(config.to_dict(), f, indent=2)
        os.chmod(self.config_file, 0o600)
    
    def save(self) -> None:
        """Public method for saving."""
        self._save()
    
    def get_model(self, name: str) -> Optional[ModelConfig]:
        """Fetches a model from the config."""
        if name in self.config.models:
            return ModelConfig.from_dict(self.config.models[name])
        return None
    
    def add_model(self, model: ModelConfig) -> None:
        """Adds a model."""
        self.config.models[model.name] = model.to_dict()
        self._save()
    
    def update_model(self, name: str, **kwargs) -> None:
        """Updates a model."""
        if name in self.config.models:
            self.config.models[name].update(kwargs)
            self._save()
    
    def remove_model(self, name: str) -> None:
        """Removes a model."""
        if name in self.config.models:
            del self.config.models[name]
            self._save()
    
    def get_all_models(self) -> List[ModelConfig]:
        """Returns all models."""
        return [ModelConfig.from_dict(m) for m in self.config.models.values()]
    
    def get_used_gpus(self) -> set:
        """Returns all occupied GPUs (including MIG-enabled ones)."""
        used = set()
        for model_data in self.config.models.values():
            model = ModelConfig.from_dict(model_data)
            if model.status == "running":
                used.update(model.gpu_ids)
            # Mark MIG GPUs as occupied (they cannot be assigned as a whole GPU)
            if model.mig_device:
                gpu_idx = int(model.mig_device.split(":")[0])
                used.add(gpu_idx)
        return used
    
    def get_free_gpus(self) -> List[int]:
        """Returns all free GPUs (no running models, MIG not enabled)."""
        used = self.get_used_gpus()
        all_gpu_indices = [gpu.index for gpu in gpu_discovery.gpus]
        
        # Exclude MIG-enabled GPUs as well
        for gpu in gpu_discovery.gpus:
            mig_status = mig_mgr.get_mig_status(gpu.index)
            if mig_status["enabled"]:
                used.add(gpu.index)
        
        return [i for i in all_gpu_indices if i not in used]


# =============================================================================
# Cache manager class
# =============================================================================

@dataclass
class CachedModel:
    """Information about a cached model."""
    model_id: str
    path: Path
    size_bytes: int
    last_accessed: datetime
    
    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024**3)
    
    @property
    def size_str(self) -> str:
        if self.size_bytes >= 1024**3:
            return f"{self.size_gb:.1f} GB"
        elif self.size_bytes >= 1024**2:
            return f"{self.size_bytes / (1024**2):.1f} MB"
        else:
            return f"{self.size_bytes / 1024:.1f} KB"


class CacheManager:
    """Manages the HuggingFace model cache."""
    
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.hub_dir = cache_dir / "hub"
        self._ensure_cache_dir()
    
    def _ensure_cache_dir(self) -> None:
        """Makes sure the cache directory exists."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hub_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_dir_size(self, path: Path) -> int:
        """Computes the size of a directory recursively."""
        total = 0
        try:
            for entry in path.rglob('*'):
                if entry.is_file():
                    try:
                        total += entry.stat().st_size
                    except (OSError, PermissionError):
                        pass
        except (OSError, PermissionError):
            pass
        return total
    
    def _get_last_accessed(self, path: Path) -> datetime:
        """Determines the time of last access."""
        try:
            # Find the newest file in the directory
            newest = None
            for entry in path.rglob('*'):
                if entry.is_file():
                    try:
                        mtime = entry.stat().st_mtime
                        if newest is None or mtime > newest:
                            newest = mtime
                    except (OSError, PermissionError):
                        pass
            if newest:
                return datetime.fromtimestamp(newest)
        except (OSError, PermissionError):
            pass
        return datetime.now()
    
    def get_cached_models(self) -> List[CachedModel]:
        """Lists all cached models."""
        models = []
        
        if not self.hub_dir.exists():
            return models
        
        # HuggingFace cache layout: hub/models--org--name/
        for entry in self.hub_dir.iterdir():
            if entry.is_dir() and entry.name.startswith("models--"):
                # models--meta-llama--Llama-3.1-405B-Instruct -> meta-llama/Llama-3.1-405B-Instruct
                parts = entry.name.replace("models--", "").split("--")
                if len(parts) >= 2:
                    model_id = "/".join(parts)
                else:
                    model_id = parts[0]
                
                size = self._get_dir_size(entry)
                last_accessed = self._get_last_accessed(entry)
                
                models.append(CachedModel(
                    model_id=model_id,
                    path=entry,
                    size_bytes=size,
                    last_accessed=last_accessed
                ))
        
        # Sort by size (largest first)
        models.sort(key=lambda m: m.size_bytes, reverse=True)
        return models
    
    def get_total_cache_size(self) -> int:
        """Returns the total size of the cache."""
        return self._get_dir_size(self.cache_dir)
    
    def get_cache_stats(self) -> dict:
        """Returns statistics about the cache."""
        models = self.get_cached_models()
        total_size = self.get_total_cache_size()
        
        return {
            "total_size_bytes": total_size,
            "total_size_str": f"{total_size / (1024**3):.1f} GB" if total_size >= 1024**3 else f"{total_size / (1024**2):.1f} MB",
            "model_count": len(models),
            "cache_dir": str(self.cache_dir),
        }
    
    def delete_model(self, model_id: str) -> Tuple[bool, str]:
        """Deletes a model from the cache."""
        # Convert model_id into a cache path
        cache_name = "models--" + model_id.replace("/", "--")
        cache_path = self.hub_dir / cache_name
        
        if not cache_path.exists():
            return False, f"Modell '{model_id}' nicht im Cache gefunden"
        
        try:
            import shutil
            size_before = self._get_dir_size(cache_path)
            shutil.rmtree(cache_path)
            size_str = f"{size_before / (1024**3):.1f} GB" if size_before >= 1024**3 else f"{size_before / (1024**2):.1f} MB"
            return True, f"Modell '{model_id}' gelöscht ({size_str} freigegeben)"
        except Exception as e:
            return False, f"Fehler beim Löschen: {str(e)}"
    
    def clear_cache(self) -> Tuple[bool, str]:
        """Deletes the entire cache."""
        try:
            import shutil
            size_before = self.get_total_cache_size()
            
            # Delete the hub directory only, not the configuration
            if self.hub_dir.exists():
                shutil.rmtree(self.hub_dir)
                self.hub_dir.mkdir(parents=True, exist_ok=True)
            
            size_str = f"{size_before / (1024**3):.1f} GB" if size_before >= 1024**3 else f"{size_before / (1024**2):.1f} MB"
            return True, f"Cache vollständig gelöscht ({size_str} freigegeben)"
        except Exception as e:
            return False, f"Fehler beim Löschen des Caches: {str(e)}"
    
    def is_model_cached(self, model_id: str) -> bool:
        """Checks whether a model is present in the cache."""
        cache_name = "models--" + model_id.replace("/", "--")
        cache_path = self.hub_dir / cache_name
        return cache_path.exists() and any(cache_path.iterdir())
    
    def get_model_cache_size(self, model_id: str) -> int:
        """Returns the cache size of a specific model."""
        cache_name = "models--" + model_id.replace("/", "--")
        cache_path = self.hub_dir / cache_name
        if cache_path.exists():
            return self._get_dir_size(cache_path)
        return 0


# =============================================================================
# Energy monitor class
# =============================================================================

from collections import deque

@dataclass
class PowerSample:
    """A single power measurement."""
    timestamp: datetime
    gpu_powers: Dict[int, float]  # GPU index -> watts
    total_power: float

@dataclass
class TokenSample:
    """Token counters at a point in time."""
    timestamp: datetime
    model_tokens: Dict[str, Dict[str, int]]  # model_name -> {"prompt": n, "generation": n}

@dataclass
class BenchmarkSession:
    """A benchmark session with start and stop timestamps."""
    name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    start_tokens: Dict[str, Dict[str, int]] = field(default_factory=dict)
    end_tokens: Dict[str, Dict[str, int]] = field(default_factory=dict)
    power_samples: List[PowerSample] = field(default_factory=list)
    
    @property
    def duration_seconds(self) -> float:
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()
    
    @property
    def total_energy_wh(self) -> float:
        """Computes energy in Wh from the power samples (trapezoidal rule)."""
        if len(self.power_samples) < 2:
            return 0.0
        
        total_joules = 0.0
        for i in range(1, len(self.power_samples)):
            dt = (self.power_samples[i].timestamp - self.power_samples[i-1].timestamp).total_seconds()
            avg_power = (self.power_samples[i].total_power + self.power_samples[i-1].total_power) / 2
            total_joules += avg_power * dt
        
        return total_joules / 3600  # Joules -> Wh
    
    def get_token_delta(self) -> Dict[str, Dict[str, int]]:
        """Computes the token delta between start and end."""
        delta = {}
        for model, end_counts in self.end_tokens.items():
            start_counts = self.start_tokens.get(model, {"prompt": 0, "generation": 0})
            delta[model] = {
                "prompt": end_counts.get("prompt", 0) - start_counts.get("prompt", 0),
                "generation": end_counts.get("generation", 0) - start_counts.get("generation", 0)
            }
        return delta
    
    @property
    def total_tokens(self) -> int:
        """Total number of tokens in this session."""
        delta = self.get_token_delta()
        return sum(d["prompt"] + d["generation"] for d in delta.values())
    
    @property
    def wh_per_1k_tokens(self) -> Optional[float]:
        """Energy efficiency in Wh per 1000 tokens."""
        tokens = self.total_tokens
        if tokens == 0:
            return None
        return (self.total_energy_wh / tokens) * 1000


class EnergyMonitor:
    """
    Monitors GPU energy consumption and token throughput.

    Uses nvidia-smi for power metrics and the vLLM /metrics endpoint for
    token counts.
    """
    
    def __init__(self, config_mgr: 'ConfigManager', sample_interval: float = 2.0, 
                 max_samples: int = 3600):
        """
        Args:
            config_mgr: reference to the ConfigManager, for the model-to-GPU mapping
            sample_interval: seconds between measurements (default: 2s)
            max_samples: maximum number of stored samples (default: 3600 = 2h at 2s)
        """
        self.config_mgr = config_mgr
        self.sample_interval = sample_interval
        self.max_samples = max_samples
        
        # Ring buffer for power samples
        self.power_history: deque = deque(maxlen=max_samples)
        self.token_history: deque = deque(maxlen=max_samples)
        
        # Active session
        self.current_session: Optional[BenchmarkSession] = None
        self.completed_sessions: List[BenchmarkSession] = []
        
        # Background thread
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        
        # Docker client (lazy init, reused)
        self._docker_client = None
    
    def start(self) -> None:
        """Starts background sampling."""
        if self._running:
            return
        
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
    
    def stop(self) -> None:
        """Stops background sampling."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
    
    def _sample_loop(self) -> None:
        """Background loop for continuous sampling."""
        consecutive_timeouts = 0
        while self._running:
            try:
                # Take a power sample
                power_sample = self._read_gpu_power()
                if power_sample:
                    with self._lock:
                        self.power_history.append(power_sample)
                        if self.current_session:
                            self.current_session.power_samples.append(power_sample)
                
                # Take a token sample (less often, every 10s)
                if len(self.power_history) % 5 == 0:
                    token_sample = self._read_token_counts()
                    if token_sample:
                        with self._lock:
                            self.token_history.append(token_sample)
                
            except subprocess.TimeoutExpired:
                # A hanging nvidia-smi call stops ONLY the sampling - the app stays
                # usable. After several consecutive timeouts the interval is
                # stretched instead of retrying endlessly on the same path.
                #
                consecutive_timeouts += 1
                print(f"⚠️  EnergyMonitor: {TIMEOUT_MSG} "
                      f"(Sampling pausiert, Versuch {consecutive_timeouts})")
            except Exception as e:
                print(f"EnergyMonitor Sampling-Fehler: {e}")
            else:
                consecutive_timeouts = 0
            
            # Back off while the driver stays blocked (max. 60 s)
            delay = self.sample_interval
            if consecutive_timeouts:
                delay = min(60.0, self.sample_interval * (2 ** min(consecutive_timeouts, 5)))
            time.sleep(delay)
    
    def _read_gpu_power(self) -> Optional[PowerSample]:
        """Reads GPU power via nvidia-smi."""
        try:
            # Deliberately short timeout: this is a periodic path, it must never pile up.
            # TimeoutExpired is NOT swallowed here; _sample_loop handles it.
            #
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            
            if result.returncode != 0:
                return None
            
            gpu_powers = {}
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    parts = line.split(",")
                    if len(parts) >= 2:
                        try:
                            gpu_idx = int(parts[0].strip())
                            power_str = parts[1].strip()
                            # nvidia-smi returns "[N/A]", "[Not Supported]" or "ERR!"
                            # for GPUs without a power sensor
                            if power_str.startswith("[") or power_str == "ERR!" or not power_str:
                                continue
                            power = float(power_str)
                            if power >= 0:  # Negative values = sensor error
                                gpu_powers[gpu_idx] = power
                        except (ValueError, IndexError):
                            continue
            
            if not gpu_powers:
                return None
            
            return PowerSample(
                timestamp=datetime.now(),
                gpu_powers=gpu_powers,
                total_power=sum(gpu_powers.values())
            )
        
        except subprocess.TimeoutExpired:
            # Do NOT swallow it here - _sample_loop needs the signal to throttle
            # the sampling instead of running straight back into the same timeout
            # on the same path.
            raise
        except FileNotFoundError:
            return None
        except Exception as e:
            # Log once only, not on every sample
            if not hasattr(self, '_power_error_logged'):
                print(f"⚠️  GPU-Power nicht lesbar: {e}")
                self._power_error_logged = True
            return None
    
    def _read_token_counts(self) -> Optional[TokenSample]:
        """Reads token counts from all running vLLM containers (replicas included)."""
        # Docker client lazy init + reconnect on error
        if not self._docker_client:
            try:
                self._docker_client = docker.from_env(timeout=10)
            except Exception:
                return None
        
        model_tokens = {}
        
        for model in self.config_mgr.get_all_models():
            if model.status != "running":
                continue
            
            # Replica-aware: collect all container names
            replicas = max(1, getattr(model, "replicas", 1))
            container_names = [vllm_container_name(rn)  #
                               for rn in get_replica_names(model.name, replicas)]
            
            total_prompt = 0
            total_generation = 0
            
            for container_name in container_names:
                try:
                    container = self._docker_client.containers.get(container_name)
                    if container.status != "running":
                        continue
                    
                    networks = container.attrs.get('NetworkSettings', {}).get('Networks', {})
                    container_ip = None
                    for net_name, net_info in networks.items():
                        if net_info.get('IPAddress'):
                            container_ip = net_info['IPAddress']
                            break
                    
                    if not container_ip:
                        continue
                    
                    url = f"http://{container_ip}:8000/metrics"
                    req = urllib.request.Request(url, method='GET')
                    
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        metrics_text = resp.read().decode('utf-8')
                    
                    for line in metrics_text.split("\n"):
                        # Skip comment lines and blank lines
                        if not line or line.startswith("#"):
                            continue
                        
                        line_lower = line.lower()
                        parts = line.split()
                        if len(parts) < 2:
                            continue
                        
                        try:
                            value = int(float(parts[-1]))
                        except ValueError:
                            continue
                        
                        # Sum all matching metrics (robust against multiple labels)
                        if any(x in line_lower for x in ["prompt_tokens_total", "num_prompt_tokens"]):
                            total_prompt += value
                        elif any(x in line_lower for x in ["generation_tokens_total", "num_generation_tokens", "completion_tokens"]):
                            total_generation += value
                    
                except docker.errors.NotFound:
                    continue
                except docker.errors.APIError:
                    # Docker client stale - reconnect on the next call
                    self._docker_client = None
                    continue
                except Exception:
                    continue
            
            if total_prompt > 0 or total_generation > 0:
                model_tokens[model.name] = {
                    "prompt": total_prompt,
                    "generation": total_generation
                }
        
        if model_tokens:
            return TokenSample(timestamp=datetime.now(), model_tokens=model_tokens)
        return None
    
    def start_session(self, name: str) -> str:
        """Starts a new benchmark session."""
        with self._lock:
            if self.current_session:
                return f"❌ Session '{self.current_session.name}' läuft bereits"
            
            # Read the initial token counts
            token_sample = self._read_token_counts()
            start_tokens = token_sample.model_tokens if token_sample else {}
            
            self.current_session = BenchmarkSession(
                name=name,
                start_time=datetime.now(),
                start_tokens=start_tokens
            )
            
            return f"✅ Session '{name}' gestartet"
    
    def stop_session(self) -> Tuple[str, Optional[BenchmarkSession]]:
        """Stops the current session and returns it."""
        with self._lock:
            if not self.current_session:
                return "❌ Keine aktive Session", None
            
            session = self.current_session
            session.end_time = datetime.now()
            
            # Read the final token counts
            token_sample = self._read_token_counts()
            session.end_tokens = token_sample.model_tokens if token_sample else {}
            
            self.completed_sessions.append(session)
            self.current_session = None
            
            return f"✅ Session '{session.name}' beendet", session
    
    def get_current_power(self) -> Dict[int, float]:
        """Returns the current power draw per GPU."""
        with self._lock:
            if self.power_history:
                return self.power_history[-1].gpu_powers.copy()
            return {}
    
    def get_power_by_model(self) -> Dict[str, Tuple[float, List[int]]]:
        """
        Returns the power draw grouped by model.
        Returns: {model_name: (total_watts, [gpu_ids])}
        """
        current_power = self.get_current_power()
        if not current_power:
            return {}
        
        model_power = {}
        used_gpus = set()
        
        for model in self.config_mgr.get_all_models():
            if model.status == "running":
                model_watts = sum(current_power.get(gpu, 0) for gpu in model.gpu_ids)
                model_power[model.name] = (model_watts, model.gpu_ids)
                used_gpus.update(model.gpu_ids)
        
        # Idle GPUs
        idle_gpus = [i for i in current_power.keys() if i not in used_gpus]
        if idle_gpus:
            idle_watts = sum(current_power.get(gpu, 0) for gpu in idle_gpus)
            model_power["(idle)"] = (idle_watts, idle_gpus)
        
        return model_power
    
    def get_power_history_for_plot(self, minutes: int = 10) -> Tuple[List[str], Dict[int, List[float]]]:
        """
        Returns the power history for plotting.
        Returns: (timestamps, {gpu_id: [power_values]})
        """
        with self._lock:
            cutoff = datetime.now() - timedelta(minutes=minutes)
            
            timestamps = []
            gpu_data: Dict[int, List[float]] = {}
            
            for sample in self.power_history:
                if sample.timestamp >= cutoff:
                    timestamps.append(sample.timestamp.strftime("%H:%M:%S"))
                    for gpu_id, power in sample.gpu_powers.items():
                        if gpu_id not in gpu_data:
                            gpu_data[gpu_id] = []
                        gpu_data[gpu_id].append(power)
            
            return timestamps, gpu_data
    
    def get_current_tokens(self) -> Dict[str, Dict[str, int]]:
        """Returns the current token counts per model."""
        with self._lock:
            if self.token_history:
                return self.token_history[-1].model_tokens.copy()
            return {}
    
    def export_session_csv(self, session: BenchmarkSession) -> str:
        """Exports a session as a CSV string with a summary and token data."""
        lines = []
        
        # === Summary ===
        summary = self.get_session_summary(session)
        lines.append("# ============================================")
        lines.append("# BENCHMARK SESSION SUMMARY")
        lines.append("# ============================================")
        lines.append(f"# Name: {session.name}")
        lines.append(f"# Start: {session.start_time.isoformat()}")
        lines.append(f"# Ende: {session.end_time.isoformat() if session.end_time else 'laufend'}")
        lines.append(f"# Dauer: {summary['duration_min']:.2f} Minuten")
        lines.append("#")
        lines.append(f"# Energie: {summary['total_energy_wh']:.3f} Wh")
        lines.append(f"# Durchschnittliche Leistung: {summary['avg_power_w']:.1f} W")
        lines.append("#")
        lines.append(f"# Prompt-Tokens: {summary['total_prompt_tokens']}")
        lines.append(f"# Generation-Tokens: {summary['total_generation_tokens']}")
        lines.append(f"# Gesamt-Tokens: {summary['total_tokens']}")
        lines.append("#")
        if summary['wh_per_1k_tokens']:
            lines.append(f"# Effizienz: {summary['wh_per_1k_tokens']:.4f} Wh/1k Tokens")
        else:
            lines.append("# Effizienz: N/A (keine Tokens)")
        lines.append("#")
        
        # Token breakdown by model
        lines.append("# --- Tokens nach Modell ---")
        for model, delta in summary['token_delta_by_model'].items():
            total = delta['prompt'] + delta['generation']
            lines.append(f"# {model}: {total} (prompt: {delta['prompt']}, gen: {delta['generation']})")
        lines.append("# ============================================")
        lines.append("")
        
        # === Summary as a parsable CSV row ===
        lines.append("# Zusammenfassung (maschinenlesbar):")
        lines.append("type,name,start_time,end_time,duration_min,energy_wh,avg_power_w,prompt_tokens,generation_tokens,total_tokens,wh_per_1k_tokens")
        wh_per_1k = f"{summary['wh_per_1k_tokens']:.4f}" if summary['wh_per_1k_tokens'] else ""
        lines.append(f"summary,{session.name},{session.start_time.isoformat()},{session.end_time.isoformat() if session.end_time else ''},{summary['duration_min']:.2f},{summary['total_energy_wh']:.3f},{summary['avg_power_w']:.1f},{summary['total_prompt_tokens']},{summary['total_generation_tokens']},{summary['total_tokens']},{wh_per_1k}")
        lines.append("")
        
        # === Token data by model ===
        lines.append("# Token-Daten nach Modell:")
        lines.append("type,model,prompt_tokens,generation_tokens,total_tokens")
        for model, delta in summary['token_delta_by_model'].items():
            total = delta['prompt'] + delta['generation']
            lines.append(f"tokens,{model},{delta['prompt']},{delta['generation']},{total}")
        lines.append("")
        
        # === Power time series ===
        lines.append("# Power-Samples (Zeitreihe):")
        lines.append("type,timestamp,gpu_id,power_w")
        for sample in session.power_samples:
            ts = sample.timestamp.isoformat()
            for gpu_id, power in sample.gpu_powers.items():
                lines.append(f"power,{ts},{gpu_id},{power:.1f}")
        
        return "\n".join(lines)
    
    def get_session_summary(self, session: BenchmarkSession) -> Dict:
        """Builds a summary of a session."""
        token_delta = session.get_token_delta()
        total_prompt = sum(d["prompt"] for d in token_delta.values())
        total_gen = sum(d["generation"] for d in token_delta.values())
        
        return {
            "name": session.name,
            "duration_min": session.duration_seconds / 60,
            "total_energy_wh": session.total_energy_wh,
            "total_prompt_tokens": total_prompt,
            "total_generation_tokens": total_gen,
            "total_tokens": total_prompt + total_gen,
            "wh_per_1k_tokens": session.wh_per_1k_tokens,
            "avg_power_w": session.total_energy_wh * 3600 / session.duration_seconds if session.duration_seconds > 0 else 0,
            "token_delta_by_model": token_delta
        }


# =============================================================================
# LiteLLM config generator
# =============================================================================

def parse_litellm_aliases(raw: str) -> Tuple[List[dict], str]:
    """Parses the ``litellm_aliases`` field.

    Expected format - a YAML list of dicts:

        - name: llm3-med              # full alias name
          params:                     # optional: top-level litellm_params
            temperature: 1.0
          extra_body:                 # optional: complete extra_body dict
            top_k: 20
            chat_template_kwargs:
              enable_thinking: true

    Returns ``(aliases, error_message)``. On error the list is empty.
    """
    text = (raw or "").strip()
    if not text:
        return [], ""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        return [], f"Ungültiges YAML: {e}"
    if data is None:
        return [], ""
    if not isinstance(data, list):
        return [], "Erwartet wird eine YAML-Liste von Alias-Einträgen (Zeilen mit '- name: …')"

    allowed = {"name", "params", "extra_body", "model_info", "watermark"}
    out, seen = [], set()
    for i, entry in enumerate(data, 1):
        if not isinstance(entry, dict):
            return [], f"Eintrag {i}: erwartet wird ein Dict mit dem Schlüssel 'name'"
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            return [], f"Eintrag {i}: Feld 'name' fehlt oder ist leer"
        name = name.strip()
        if name in seen:
            return [], f"Alias '{name}' ist mehrfach definiert"
        seen.add(name)
        unknown = set(entry) - allowed
        if unknown:
            return [], (f"Alias '{name}': unbekannte Schlüssel {sorted(unknown)} "
                        f"(erlaubt: {', '.join(sorted(allowed))})")
        params = entry.get("params") or {}
        if not isinstance(params, dict):
            return [], f"Alias '{name}': 'params' muss ein Dict sein"
        extra_body = entry.get("extra_body")
        if extra_body is not None and not isinstance(extra_body, dict):
            return [], f"Alias '{name}': 'extra_body' muss ein Dict sein"
        model_info = entry.get("model_info")
        if model_info is not None and not isinstance(model_info, dict):
            return [], f"Alias '{name}': 'model_info' muss ein Dict sein"
        watermark = entry.get("watermark", True)
        if not isinstance(watermark, bool):
            return [], f"Alias '{name}': 'watermark' muss true oder false sein"
        out.append({"name": name, "params": dict(params),
                    "extra_body": dict(extra_body) if isinstance(extra_body, dict) else None,
                    "model_info": dict(model_info) if isinstance(model_info, dict) else None,
                    "watermark": watermark})
    return out, ""


def validate_litellm_aliases(raw: str, model_name: str,
                             all_models: List["ModelConfig"]) -> str:
    """Checks alias names for uniqueness. "" = fine.

    Alias names must be unique among themselves, against all model names and
    against the aliases of every other model. An alias with the same name as
    ITS OWN base model is explicitly allowed - it then replaces the base entry
    in the generator (see generate_litellm_config).
    """
    aliases, err = parse_litellm_aliases(raw)
    if err:
        return err
    if not aliases:
        return ""
    names = {a["name"] for a in aliases}

    for other in all_models or []:
        if other.name == model_name:
            continue
        if other.name in names:
            return (f"Alias '{other.name}' kollidiert mit dem Namen des Modells "
                    f"'{other.name}'")
        other_aliases, _ = parse_litellm_aliases(getattr(other, "litellm_aliases", ""))
        clash = names & {a["name"] for a in other_aliases}
        if clash:
            return (f"Alias {', '.join(sorted(clash))} ist bereits bei Modell "
                    f"'{other.name}' vergeben")
    return ""


def generate_litellm_config(models: List[ModelConfig], api_key: str, global_timeout: int = 600,
                            app_config=None) -> str:
    """
    Generates the LiteLLM configuration file.

    Strategy:
    - LiteLLM passes requests through to vLLM WITHOUT aggressive rate limiting
    - vLLM handles queueing, continuous batching and memory management itself
    - Virtual keys via PostgreSQL (LiteLLM /key/generate API)
    - Global model limits are deliberately generous, to avoid 429s
    - The timeout is computed dynamically from max_model_len

    Args:
        models: list of model configurations
        api_key: unused; the master key reaches LiteLLM through the
            LITELLM_MASTER_KEY environment variable and is not written
            to the file. Kept for call compatibility.
        Virtual keys are managed through PostgreSQL (LiteLLM API)
        global_timeout: global timeout fallback in seconds (default: 600)
    """
    model_list = []
    
    for model in models:
        if model.status == "running":
            # Include models with LiteLLM routing only
            type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, MODEL_TYPE_DEFAULTS["chat"])
            if not type_defaults.get("litellm_routing", True):
                continue
            
            replicas = max(1, getattr(model, "replicas", 1))
            replica_names = get_replica_names(model.name, replicas)  #
            
            # Compute the timeout dynamically from the context size
            # Rule of thumb: ~50 tokens/sec generation -> max_model_len / 50 + headroom
            # Minimum 300s, maximum 1800s (30 min)
            estimated_timeout = max(300, min(1800, (model.max_model_len // 50) + 120))
            
            litellm_params = {
                "model": f"hosted_vllm/{model.hf_model_id}",
                "api_base": f"http://placeholder:8000/v1",  # Set per replica below
                # Timeout computed dynamically from max_model_len
                "timeout": estimated_timeout,
                # Do NOT set max_tokens here!
                # - max_tokens = maximum OUTPUT tokens (not the context length)
                # - When set: input_tokens + max_tokens <= max_model_len
                # - Clients should set their own max_tokens per request
                # - Configure it manually in "LiteLLM Extra" when needed
                # No rpm/max_parallel_requests: vLLM queues internally via
                # --max-num-seqs and continuous batching. LiteLLM should let
                # requests through rather than rejecting them with a 429.
            }
            
            # Parse and append the extra LiteLLM parameters
            extra_model_info = {}
            if model.litellm_extra and model.litellm_extra.strip():
                try:
                    extra_params = yaml.safe_load(model.litellm_extra)
                    if isinstance(extra_params, dict):
                        # model_info belongs at model_entry level, not inside litellm_params
                        if "model_info" in extra_params:
                            extra_model_info = extra_params.pop("model_info")
                        litellm_params.update(extra_params)
                except yaml.YAMLError as e:
                    print(f"Warnung: Ungültiges YAML in litellm_extra für {model.name}: {e}")
            
            # Assemble the model entry
            model_info = {}
            litellm_mode = type_defaults.get("litellm_mode")
            if litellm_mode:
                model_info["mode"] = litellm_mode
            if extra_model_info:
                model_info.update(extra_model_info)
            
            # ---------------------------------------------------------
            # LiteLLM aliases
            # One extra entry per alias and per replica. The replica's base params
            # are copied (litellm_extra merge included), then the alias `params`
            # are merged on top; `extra_body` is set as a COMPLETE dict rather than
            # deep-merged - the source specification warns explicitly against flat
            # anchor merge semantics. Since the generator builds dicts, every
            # extra_body is complete by construction.
            # ---------------------------------------------------------
            aliases, alias_err = parse_litellm_aliases(getattr(model, "litellm_aliases", ""))
            if alias_err:
                print(f"Warnung: litellm_aliases für {model.name} ignoriert: {alias_err}")
                aliases = []

            # An alias with the same name as the base model REPLACES the base
            # entry. Otherwise deployments with and without a parameter bundle
            # would sit side by side under the same model_name and the router
            # would switch between them - exactly the inconsistency the alias
            # concept is meant to prevent.
            self_alias = next((a for a in aliases if a["name"] == model.name), None)

            for replica_name in replica_names:
                r_container = vllm_container_name(replica_name)
                r_params = dict(litellm_params)
                r_params["api_base"] = f"http://{r_container}:8000/v1"

                if self_alias is None:
                    model_entry = {
                        "model_name": model.name,
                        "litellm_params": r_params
                    }
                    if model_info:
                        model_entry["model_info"] = dict(model_info)
                    model_list.append(model_entry)

                for alias in aliases:
                    a_params = dict(r_params)
                    if alias["params"]:
                        a_params.update(alias["params"])
                    if alias["extra_body"] is not None:
                        a_params["extra_body"] = dict(alias["extra_body"])
                    # Exempt alias of a managed model: the opt-out is set on the
                    # server side. A client can never set it (the policy
                    # callback strips the field from requests).
                    if (alias.get("watermark") is False and alias["name"] != model.name
                            and model_watermark_active(model, app_config)
                            and watermark_mode(model) == "managed"):
                        body = dict(a_params.get("extra_body") or {})
                        body["watermarking"] = False
                        a_params["extra_body"] = body
                    alias_entry = {
                        "model_name": alias["name"],
                        "litellm_params": a_params
                    }
                    # the base model's model_info is inherited
                    a_info = dict(model_info)
                    if alias["model_info"]:
                        a_info.update(alias["model_info"])
                    if a_info:
                        alias_entry["model_info"] = a_info
                    model_list.append(alias_entry)
    
    # Determine the maximum timeout across all models, for the global settings
    max_timeout = global_timeout
    for model in models:
        if model.status == "running":
            model_timeout = max(300, min(1800, (model.max_model_len // 50) + 120))
            max_timeout = max(max_timeout, model_timeout)
    
    config = {
        "model_list": model_list,
        
        # Router settings for load balancing
        "router_settings": {
            # simple-shuffle: best performance, uses RPM for weighted routing
            "routing_strategy": "least-busy" if any(getattr(m, "replicas", 1) > 1 for m in models if m.status == "running") else "simple-shuffle",
            # Retries on transient errors (e.g. vLLM preemption)
            "num_retries": 3,
            # Timeout for a single request (max across all models)
            "timeout": max_timeout,
            # Cooldown after errors (seconds)
            "cooldown_time": 30,
            # If a model fails X times within a minute it is paused briefly
            "allowed_fails": 5,
            # DISABLED: pre-call checks rejected requests before vLLM could queue
            # them -> unnecessary 429s
            "enable_pre_call_checks": False,
        },
        
        # General settings
        "general_settings": {
            # Resolved from the container environment, so this file (which a
            # non-root LiteLLM container has to be able to read) holds no secret.
            "master_key": "os.environ/LITELLM_MASTER_KEY",
            # Logging for debugging and cost tracking
            "store_model_in_db": False,  # Without a DB
            # Max upload size for audio/file endpoints (in MB)
            "max_file_size_mb": 300,
        },
        
        # LiteLLM settings
        "litellm_settings": {
            # Request timeout (max across all models)
            "request_timeout": max_timeout,
            # No telemetry to LiteLLM
            "telemetry": False,
            # Drop unmapped params (for compatibility)
            "drop_params": True,
        }
    }
    
    # Watermark policy callback: loaded as soon as any text model is marked.
    # The module is mounted next to this config file by start_litellm().
    if app_config is not None and any_text_watermark_configured(models, app_config):
        config["litellm_settings"]["callbacks"] = ["watermark_policy.proxy_handler_instance"]

    # Virtual keys are managed through PostgreSQL (DATABASE_URL as an env var)
    # No keys in the YAML config - LiteLLM uses the database
    
    return yaml.dump(config, default_flow_style=False, allow_unicode=True)


# =============================================================================
# =============================================================================
# Monitoring: Prometheus + Grafana
# =============================================================================

def generate_prometheus_config(models: List[ModelConfig], scrape_litellm: bool = False, gpu_exporter_target: str = "host.docker.internal:9400") -> str:
    targets = []
    for model in models:
        if model.status != "running":
            continue
        replicas = max(1, getattr(model, "replicas", 1))
        replica_names = [model.name] if replicas <= 1 else [f"{model.name}-{i}" for i in range(replicas)]
        for idx, rn in enumerate(replica_names):
            container_name = vllm_container_name(rn)
            labels = [f"          model_name: '{model.name}'", f"          model_type: '{model.model_type}'"]
            if replicas > 1:
                labels.append(f"          replica: '{idx}'")
            targets.append(f"      - targets: ['{container_name}:8000']\n        labels:\n" + "\n".join(labels))
    vllm_block = "\n".join(targets) if targets else "      - targets: []"
    litellm_block = ""
    if scrape_litellm:
        litellm_block = "\n  - job_name: 'litellm'\n    metrics_path: /metrics\n    static_configs:\n      - targets: ['litellm-proxy:4000']"
    return f"""global:
  scrape_interval: 15s
  evaluation_interval: 15s
scrape_configs:
  - job_name: 'vllm-models'
    metrics_path: /metrics
    static_configs:
{vllm_block}
  - job_name: 'nvidia-gpu'
    metrics_path: /metrics
    static_configs:
      - targets: ['{gpu_exporter_target}']
{litellm_block}
  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']
"""


# vLLM-Omni exports its own metric family with the prefix `vllm_omni:`
# (vllm_omni/metrics/definitions.py, checked against 0.34): request gauges,
# an end-to-end latency histogram in seconds (`..._s`), and no
# kv_cache_usage_perc. Panels that should show both model classes are written
# as `standard_name or omni_name`.
# Single place to maintain the Omni names:
OMNI_METRICS = {
    "num_requests_running": "vllm_omni:num_requests_running",
    "num_requests_waiting": "vllm_omni:num_requests_waiting",
    "e2e_request_latency_seconds_bucket": "vllm_omni:e2e_request_latency_s_bucket",
}


def _or_omni(std_expr: str, omni_expr: str) -> str:
    """Joins a standard and an Omni query so that one panel shows both classes."""
    return f"({std_expr}) or ({omni_expr})"


def _grafana_panel(title, ptype, expr, pid, gx=0, gy=0, gw=12, gh=8, unit="", legend="{{model_name}}", stack=False):
    p = {"id": pid, "title": title, "type": ptype,
         "datasource": {"type": "prometheus", "uid": "llm-prometheus"},
         "gridPos": {"h": gh, "w": gw, "x": gx, "y": gy},
         "targets": [{"expr": expr, "legendFormat": legend, "refId": "A"}],
         "fieldConfig": {"defaults": {"unit": unit}, "overrides": []}}
    if ptype == "stat":
        p["options"] = {"reduceOptions": {"calcs": ["lastNotNull"]}, "graphMode": "none"}
    if stack and ptype == "timeseries":
        p["fieldConfig"]["defaults"]["custom"] = {"stacking": {"mode": "normal"}, "fillOpacity": 30}
    return p


def create_grafana_provisioning(config_dir: str) -> None:
    prov = os.path.join(config_dir, "grafana", "provisioning")
    for d in [os.path.join(prov, "datasources"), os.path.join(prov, "dashboards"), os.path.join(prov, "dashboards", "json")]:
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(prov, "datasources", "prometheus.yml"), "w") as f:
        f.write("apiVersion: 1\ndatasources:\n  - name: Prometheus\n    type: prometheus\n    access: proxy\n    url: http://prometheus:9090\n    isDefault: true\n    editable: false\n    uid: llm-prometheus\n")
    with open(os.path.join(prov, "dashboards", "provider.yml"), "w") as f:
        f.write("apiVersion: 1\nproviders:\n  - name: 'LLM Manager'\n    orgId: 1\n    folder: 'LLM Monitoring'\n    type: file\n    disableDeletion: false\n    editable: true\n    updateIntervalSeconds: 60\n    options:\n      path: /etc/grafana/provisioning/dashboards/json\n")
    json_dir = os.path.join(prov, "dashboards", "json")
    m = "$model"
    ms = "$models"
    # Overview
    overview = {"id": None, "uid": "llm-overview", "title": "LLM Overview", "tags": ["llm"], "timezone": "browser", "refresh": "30s", "schemaVersion": 39, "version": 1, "time": {"from": "now-6h", "to": "now"}, "panels": [
        _grafana_panel("Total Input Tokens", "stat", "sum(vllm:prompt_tokens_total)", 1, 0, 0, 6, 4, "short", ""),
        _grafana_panel("Total Output Tokens", "stat", "sum(vllm:generation_tokens_total)", 2, 6, 0, 6, 4, "short", ""),
        _grafana_panel("Active Models", "stat", 'count(up{job="vllm-models"} == 1)', 3, 12, 0, 6, 4, "short", ""),
        _grafana_panel("Requests/s", "stat", "sum(rate(vllm:request_success_total[5m]))", 4, 18, 0, 6, 4, "reqps", ""),
        _grafana_panel("Total Tokens (in range)", "stat", "sum(increase(vllm:prompt_tokens_total[$__range])) + sum(increase(vllm:generation_tokens_total[$__range]))", 11, 0, 4, 12, 4, "short", ""),
        _grafana_panel("Total Requests (in range)", "stat", "sum(increase(vllm:request_success_total[$__range]))", 14, 12, 4, 12, 4, "short", ""),
        _grafana_panel("Requests/s by Model", "timeseries", "sum by (model_name) (rate(vllm:request_success_total[5m]))", 10, 0, 8, 12, 8, "reqps"),
        _grafana_panel("Token Rate by Model", "timeseries", "sum by (model_name) (rate(vllm:prompt_tokens_total[5m]) + rate(vllm:generation_tokens_total[5m]))", 13, 12, 8, 12, 8, "short"),
        _grafana_panel("Token Throughput (Output) by Model", "timeseries", "sum by (model_name) (rate(vllm:generation_tokens_total[5m]))", 5, 0, 16, 12, 8, "short"),
        _grafana_panel("Token Throughput (Input) by Model", "timeseries", "sum by (model_name) (rate(vllm:prompt_tokens_total[5m]))", 6, 12, 16, 12, 8, "short"),
        _grafana_panel("TTFT P95 by Model", "timeseries", "histogram_quantile(0.95, sum by (le, model_name) (rate(vllm:time_to_first_token_seconds_bucket[5m])))", 7, 0, 24, 12, 8, "s"),
        _grafana_panel("KV Cache Usage (nur Standard-Modelle)", "timeseries", "vllm:kv_cache_usage_perc", 8, 12, 24, 12, 8, "percentunit"),
        _grafana_panel("Aktive Requests (Standard + Omni)", "timeseries", _or_omni(
            "sum by (model_name) (vllm:num_requests_running)",
            f'sum by (model_name) ({OMNI_METRICS["num_requests_running"]})'), 15, 0, 40, 12, 8, "short"),
        _grafana_panel("Wartende Requests (Standard + Omni)", "timeseries", _or_omni(
            "sum by (model_name) (vllm:num_requests_waiting)",
            f'sum by (model_name) ({OMNI_METRICS["num_requests_waiting"]})'), 16, 12, 40, 12, 8, "short"),
        _grafana_panel("GPU Power (Total)", "timeseries", "sum(DCGM_FI_DEV_POWER_USAGE)", 9, 0, 32, 12, 8, "watt", "Total"),
    ]}
    with open(os.path.join(json_dir, "overview.json"), "w") as f:
        json.dump(overview, f, indent=2)
    # Per-model
    per_model = {"id": None, "uid": "llm-per-model", "title": "LLM Per-Model Detail", "tags": ["llm"], "timezone": "browser", "refresh": "30s", "schemaVersion": 39, "version": 1, "time": {"from": "now-6h", "to": "now"},
        "templating": {"list": [{"name": "model", "type": "query", "datasource": {"type": "prometheus", "uid": "llm-prometheus"}, "query": "label_values(vllm:prompt_tokens_total, model_name)", "refresh": 2, "sort": 1}]},
        "panels": [
            _grafana_panel("Input Tokens", "stat", f'vllm:prompt_tokens_total{{model_name="{m}"}}', 1, 0, 0, 6, 4, "short", ""),
            _grafana_panel("Output Tokens", "stat", f'vllm:generation_tokens_total{{model_name="{m}"}}', 2, 6, 0, 6, 4, "short", ""),
            _grafana_panel("Total Tokens (in range)", "stat", f'increase(vllm:prompt_tokens_total{{model_name="{m}"}}[$__range]) + increase(vllm:generation_tokens_total{{model_name="{m}"}}[$__range])', 11, 12, 0, 6, 4, "short", ""),
            _grafana_panel("KV Cache", "stat", f'vllm:kv_cache_usage_perc{{model_name="{m}"}}', 4, 18, 0, 6, 4, "percentunit", ""),
            _grafana_panel("Token Rate (In/Out)", "timeseries", f'rate(vllm:prompt_tokens_total{{model_name="{m}"}}[5m])', 12, 0, 4, 24, 8, "short", "Input tok/s"),
            _grafana_panel("Token Throughput", "timeseries", f'rate(vllm:generation_tokens_total{{model_name="{m}"}}[5m])', 5, 0, 12, 12, 8, "short", "Output tok/s"),
            _grafana_panel("TTFT P50/P95/P99", "timeseries", f'histogram_quantile(0.5, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{{model_name="{m}"}}[5m])))', 6, 12, 12, 12, 8, "s", "P50"),
            _grafana_panel("E2E Latency P50/P95/P99", "timeseries", _or_omni(
                f'histogram_quantile(0.5, sum by (le) (rate(vllm:e2e_request_latency_seconds_bucket{{model_name="{m}"}}[5m])))',
                f'histogram_quantile(0.5, sum by (le) (rate({OMNI_METRICS["e2e_request_latency_seconds_bucket"]}{{model_name="{m}"}}[5m])))'),
                7, 0, 20, 12, 8, "s", "P50"),
            _grafana_panel("Active / Waiting", "timeseries", _or_omni(
                f'vllm:num_requests_running{{model_name="{m}"}}',
                f'{OMNI_METRICS["num_requests_running"]}{{model_name="{m}"}}'),
                8, 12, 20, 12, 8, "short", "Running"),
            _grafana_panel("Queue Wait P95", "timeseries", f'histogram_quantile(0.95, sum by (le) (rate(vllm:request_queue_time_seconds_bucket{{model_name="{m}"}}[5m])))', 9, 0, 28, 12, 8, "s", "P95"),
            _grafana_panel("Prefix Cache Hit Rate", "timeseries", f'rate(vllm:prefix_cache_hits_total{{model_name="{m}"}}[5m]) / (rate(vllm:prefix_cache_queries_total{{model_name="{m}"}}[5m]) + 0.001)', 10, 12, 28, 12, 8, "percentunit", "Hit Rate"),
        ]}
    per_model["panels"][4]["targets"].append({"expr": f'rate(vllm:generation_tokens_total{{model_name="{m}"}}[5m])', "legendFormat": "Output tok/s", "refId": "B"})
    per_model["panels"][6]["targets"].extend([
        {"expr": f'histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{{model_name="{m}"}}[5m])))', "legendFormat": "P95", "refId": "B"},
        {"expr": f'histogram_quantile(0.99, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{{model_name="{m}"}}[5m])))', "legendFormat": "P99", "refId": "C"},])
    per_model["panels"][7]["targets"].extend([
        {"expr": _or_omni(
            f'histogram_quantile(0.95, sum by (le) (rate(vllm:e2e_request_latency_seconds_bucket{{model_name="{m}"}}[5m])))',
            f'histogram_quantile(0.95, sum by (le) (rate({OMNI_METRICS["e2e_request_latency_seconds_bucket"]}{{model_name="{m}"}}[5m])))'),
         "legendFormat": "P95", "refId": "B"},
        {"expr": _or_omni(
            f'histogram_quantile(0.99, sum by (le) (rate(vllm:e2e_request_latency_seconds_bucket{{model_name="{m}"}}[5m])))',
            f'histogram_quantile(0.99, sum by (le) (rate({OMNI_METRICS["e2e_request_latency_seconds_bucket"]}{{model_name="{m}"}}[5m])))'),
         "legendFormat": "P99", "refId": "C"},])
    per_model["panels"][8]["targets"].append({"expr": _or_omni(
        f'vllm:num_requests_waiting{{model_name="{m}"}}',
        f'{OMNI_METRICS["num_requests_waiting"]}{{model_name="{m}"}}'),
        "legendFormat": "Waiting", "refId": "B"})
    with open(os.path.join(json_dir, "per-model.json"), "w") as f:
        json.dump(per_model, f, indent=2)
    # Energy
    energy = {"id": None, "uid": "llm-energy", "title": "LLM Energy & GPU", "tags": ["llm", "energy"], "timezone": "browser", "refresh": "30s", "schemaVersion": 39, "version": 1, "time": {"from": "now-6h", "to": "now"}, "panels": [
        _grafana_panel("GPU Power per GPU", "timeseries", "DCGM_FI_DEV_POWER_USAGE", 1, 0, 0, 12, 8, "watt", "GPU {{gpu}}"),
        _grafana_panel("Total Power", "timeseries", "sum(DCGM_FI_DEV_POWER_USAGE)", 2, 12, 0, 12, 8, "watt", "Total"),
        _grafana_panel("GPU Temperature", "timeseries", "DCGM_FI_DEV_GPU_TEMP", 3, 0, 8, 12, 8, "celsius", "GPU {{gpu}}"),
        _grafana_panel("GPU Utilization", "timeseries", "DCGM_FI_DEV_GPU_UTIL", 4, 12, 8, 12, 8, "percent", "GPU {{gpu}}"),
        _grafana_panel("VRAM Usage", "timeseries", "DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)", 5, 0, 16, 12, 8, "percentunit", "GPU {{gpu}}"),
        _grafana_panel("Efficiency (Wh/1k Tokens)", "timeseries", "sum(DCGM_FI_DEV_POWER_USAGE) / (sum(rate(vllm:generation_tokens_total[5m])) * 3.6 + 0.001)", 6, 12, 16, 12, 8, "Wh/1k tok", "Efficiency"),
    ]}
    with open(os.path.join(json_dir, "energy.json"), "w") as f:
        json.dump(energy, f, indent=2)
    # Comparison
    comparison = {"id": None, "uid": "llm-comparison", "title": "LLM Model Comparison", "tags": ["llm"], "timezone": "browser", "refresh": "30s", "schemaVersion": 39, "version": 1, "time": {"from": "now-6h", "to": "now"},
        "templating": {"list": [{"name": "models", "type": "query", "datasource": {"type": "prometheus", "uid": "llm-prometheus"}, "query": "label_values(vllm:prompt_tokens_total, model_name)", "refresh": 2, "sort": 1, "includeAll": False, "multi": True}]},
        "panels": [
            _grafana_panel("TTFT P95", "timeseries", f'histogram_quantile(0.95, sum by (le, model_name) (rate(vllm:time_to_first_token_seconds_bucket{{model_name=~"{ms}"}}[5m])))', 1, 0, 0, 12, 8, "s"),
            _grafana_panel("E2E Latency P95", "timeseries", f'histogram_quantile(0.95, sum by (le, model_name) (rate(vllm:e2e_request_latency_seconds_bucket{{model_name=~"{ms}"}}[5m])))', 2, 12, 0, 12, 8, "s"),
            _grafana_panel("Output Throughput", "timeseries", f'sum by (model_name) (rate(vllm:generation_tokens_total{{model_name=~"{ms}"}}[5m]))', 3, 0, 8, 12, 8, "short"),
            _grafana_panel("Request Throughput", "timeseries", f'sum by (model_name) (rate(vllm:request_success_total{{model_name=~"{ms}"}}[5m]))', 4, 12, 8, 12, 8, "reqps"),
        ]}
    with open(os.path.join(json_dir, "comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)


# =============================================================================
# Caddyfile generator
# =============================================================================

# Only canonical paths are forwarded. Caddy matches on the normalised path but
# forwards the path as sent, so "/x/%2e%2e/v1/models" or "//v1/models" would
# match "/v1/*" and reach the upstream in their original form.
CADDY_PATH_GUARD = """    # Only canonical paths are forwarded (no dot segments, no empty segments)
    @noncanonical expression `{http.request.uri.path}.contains("/../") || {http.request.uri.path}.endsWith("/..") || {http.request.uri.path}.contains("/./") || {http.request.uri.path}.endsWith("/.") || {http.request.uri.path}.contains("//")`
    rewrite @noncanonical /_rejected
"""


def caddy_watermark_settings(app_config) -> Optional[dict]:
    """Argument for generate_caddyfile: the detection keys, or None if detection is not public."""
    if not getattr(app_config, "watermark_detection_public", False):
        return None
    return {"keys": [k.get("key", "") for k in app_config.detection_keys]}


def generate_caddyfile(hostname: str, email: str, admin_ips: List[str] = None, 
                       acme_ca: str = "", models: List[ModelConfig] = None,
                       api_key: str = "", direct_route_keys: List[dict] = None,
                       monitoring_enabled: bool = False,
                       alias_hostnames: List[dict] = None,
                       watermark: Optional[dict] = None) -> str:
    """
    Generates the Caddyfile for HTTPS.

    Routing logic:
    - Chat/embedding/vision -> /v1/* -> LiteLLM proxy (key validation by
      LiteLLM + PostgreSQL)
    - STT/TTS/TTI -> /models/<name>/* -> straight to the vLLM container
      (key validation by Caddy against the master key + direct-route keys)

    Security:
    - Direct routes accept the master key AND all direct-route keys
    - Per-user virtual keys only work for LiteLLM-routed endpoints

    Args:
        hostname: the hostname for HTTPS
        email: e-mail address for ACME
        admin_ips: list of IP addresses that get admin access
        acme_ca: optional custom ACME server (empty = Let's Encrypt)
        models: active models - for the direct Caddy routes (audio, realtime, TTS)
        api_key: master API key for direct-route authentication
    """
    # ACME configuration
    acme_config = ""
    if acme_ca:
        acme_config = f"\n    acme_ca {acme_ca}"
    
    # Base configuration
    base_config = f"""{{{acme_config}
    email {email}
}}

{hostname} {{
    # Security Headers
    header {{
        X-Content-Type-Options nosniff
        X-Frame-Options DENY
        Referrer-Policy strict-origin-when-cross-origin
        -Server
    }}
    
    # Logging
    log {{
        output stdout
        format console
    }}

    # Max upload size (audio files)
    request_body {{
        max_size 300MB
    }}

{CADDY_PATH_GUARD}"""
    
    # Direct routes: every non-LiteLLM model gets /models/<n>/*
    # Auth: master key + all direct-route keys. Only the inference API under
    # /v1 is exposed; metrics, health and the engine control endpoints of
    # vLLM-Omni (/v1/omni/sleep, ...) stay inside the Docker network.
    direct_blocks = ""
    if models:
        # Collect every valid key for the direct routes
        all_direct_keys = [api_key]
        if direct_route_keys:
            all_direct_keys.extend(dk["key"] for dk in direct_route_keys if dk.get("key"))
        
        for model in models:
            if model.status != "running":
                continue
            
            type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, {})
            if type_defaults.get("litellm_routing", True):
                continue
            
            # No direct route when replicas > 1
            if getattr(model, "replicas", 1) > 1:
                continue
            
            container_name = vllm_container_name(model.name)
            safe_name = re.sub(r'[^a-zA-Z0-9_]', '_', model.name.lower())
            
            # Auth matcher: a single key, or an expression with several
            if len(all_direct_keys) == 1:
                auth_line = f'@auth_{safe_name} header Authorization "Bearer {all_direct_keys[0]}"'
            else:
                conditions = " || ".join(
                    f'{{http.request.header.Authorization}} == "Bearer {k}"'
                    for k in all_direct_keys
                )
                auth_line = f'@auth_{safe_name} expression `{conditions}`'
            
            direct_blocks += f"""
    # Model: {model.name} /models/{model.name}/v1/*
    handle_path /models/{model.name}/* {{
        route {{
            @notapi_{safe_name} not path /v1/*
            respond @notapi_{safe_name} "Not found" 404
            @ctl_{safe_name} path /v1/omni/*
            respond @ctl_{safe_name} "Not found" 404
            {auth_line}
            reverse_proxy @auth_{safe_name} {container_name}:8000 {{
                transport http {{
                    read_timeout 600s
                    write_timeout 600s
                }}
            }}
            respond "Unauthorized - invalid or missing API key" 401
        }}
    }}
"""
    
    # Admin block
    admin_block = ""
    if admin_ips:
        ip_list = " ".join(admin_ips)
        admin_block = f"""
    # Admin area restricted to specific IPs
    @admin_allowed remote_ip {ip_list}
    handle @admin_allowed {{
        reverse_proxy litellm-proxy:4000 {{
            transport http {{
                read_timeout 300s
                write_timeout 300s
            }}
        }}
    }}
"""
    
    # Open-access routes: every compatible type goes through LiteLLM with a
    # master-key rewrite, which keeps spend tracking and one set of rules.
    open_blocks = ""
    if models and api_key:
        for model in models:
            if not getattr(model, "open_access", False) or model.status != "running" or not _is_open_access_compatible(model.model_type):
                continue
            safe_name = re.sub(r'[^a-zA-Z0-9_]', '_', model.name.lower())
            # The master key is injected here, so the route must expose the
            # inference endpoints ONLY. Without the path allowlist a client
            # could reach the LiteLLM management API (/key/generate, ...)
            # with admin rights.
            open_blocks += f"""
    handle_path /open/{model.name}/* {{
        route {{
            @open_noauth_{safe_name} not header_regexp Authorization "^Bearer .+"
            respond @open_noauth_{safe_name} "Unauthorized - bearer token required" 401
            @open_paths_{safe_name} path {OPEN_ACCESS_PATHS}
            reverse_proxy @open_paths_{safe_name} litellm-proxy:4000 {{
            header_up Authorization "Bearer {api_key}"
            header_up X-LLM-Manager-Route "open:{model.name}"
            transport http {{
                read_timeout 600s
                write_timeout 600s
            }}
            }}
            respond "Not found" 404
        }}
    }}
"""
    
    # Grafana block
    grafana_block = ""
    if monitoring_enabled:
        if admin_ips:
            ip_list = " ".join(admin_ips)
            grafana_block = f"""
    # Grafana dashboard (admin IPs)
    handle /grafana* {{
        route {{
            @grafana_denied not remote_ip {ip_list} 127.0.0.1
            respond @grafana_denied "Access denied" 403
            reverse_proxy grafana:3000
        }}
    }}
"""
        else:
            grafana_block = ""
    
    # Public watermark detection: /watermark/detect needs the master key or a
    # detection key; /watermark/info tells third parties how to get one.
    watermark_block = ""
    if watermark and api_key:
        wm_keys = [api_key] + [k for k in watermark.get("keys", []) if k]
        wm_conditions = " || ".join(
            f'{{http.request.header.Authorization}} == "Bearer {k}"' for k in wm_keys)
        watermark_block = f"""
    # Watermark detection (detection keys and master key)
    handle /watermark/detect {{
        request_body {{
            max_size 1MB
        }}
        route {{
            @wm_auth expression `{wm_conditions}`
            reverse_proxy @wm_auth {WATERMARK_DETECTOR_CONTAINER}:{WATERMARK_DETECTOR_PORT} {{
                header_up -X-WM-Debug-Secret
            }}
            respond "Unauthorized - invalid or missing detection key" 401
        }}
    }}
    handle /watermark/info {{
        rewrite * /info
        reverse_proxy {WATERMARK_DETECTOR_CONTAINER}:{WATERMARK_DETECTOR_PORT}
    }}
"""

    # Caddy sorts handle/handle_path by specificity:
    # /models/<name>/* (specific) BEFORE /v1/* (generic)
    base_config += f"""{grafana_block}{watermark_block}{open_blocks}{direct_blocks}
    # API endpoints (chat, embeddings, etc. via LiteLLM)
    handle /v1/* {{
        reverse_proxy litellm-proxy:4000 {{
            header_up -X-LLM-Manager-Route
            transport http {{
                read_timeout 300s
                write_timeout 300s
            }}
        }}
    }}

    # Cohere-style rerank path, served by LiteLLM next to /v1/rerank
    handle /v2/rerank {{
        reverse_proxy litellm-proxy:4000 {{
            header_up -X-LLM-Manager-Route
            transport http {{
                read_timeout 300s
                write_timeout 300s
            }}
        }}
    }}

    handle /health/* {{
        reverse_proxy litellm-proxy:4000
    }}
{admin_block}
    # Block everything else
    handle {{
        respond "Access denied" 403
    }}
}}
"""
    
    # Alias hostnames: separate server blocks, routed via LiteLLM with a
    # virtual key (spend tracking, RPM limits) for every model type.
    if alias_hostnames and models:
        for alias in alias_hostnames:
            ah = alias.get("hostname", "")
            if not is_valid_hostname(ah) or ah == hostname:
                continue
            alias_model = alias.get("model", "")

            tls_block = ""
            # Only emit a TLS block when NO global acme_ca is configured
            # (with a global config the alias inherits the settings automatically)
            if email and not acme_ca:
                tls_block = f"\n    tls {email}"

            # Routed via LiteLLM with a virtual key that is restricted to the model
            vk = alias.get("virtual_key", "")
            if not vk:
                continue
            base_config += f"""

# Alias: {ah} -> model: {alias_model}
{ah} {{{tls_block}
{CADDY_PATH_GUARD}
    handle /v1/* {{
        reverse_proxy litellm-proxy:4000 {{
            header_up Authorization "Bearer {vk}"
            header_up -X-LLM-Manager-Route
            transport http {{
                read_timeout 600s
                write_timeout 600s
            }}
        }}
    }}
    handle /v2/rerank {{
        reverse_proxy litellm-proxy:4000 {{
            header_up Authorization "Bearer {vk}"
            header_up -X-LLM-Manager-Route
            transport http {{
                read_timeout 600s
                write_timeout 600s
            }}
        }}
    }}
    handle {{
        respond "Not found" 404
    }}
}}
"""
    
    return base_config


# =============================================================================
# Gradio UI
# =============================================================================

# =====================================================================
# GPU calculator - scenario explorer
# Data taken from the safetensors index (real parameter count instead of a
# formula), computed with MoE/EP, GQA floor, KV architecture band, TP/EP/DP/replicas.
# =====================================================================

# Fixed VRAM values per GPU type (real fleet)
GPU_VRAM = {"A100": 80, "H100": 94, "B200": 180}  # GB per GPU

# safetensors dtype -> bytes per element
_ST_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8E4M3": 1, "F8E5M2": 1,
    "I4": 0.5, "U4": 0.5,
}

# torch_dtype (config.json) -> bytes per parameter
_TORCH_DTYPE_BYTES = {
    "float32": 4, "float16": 2, "bfloat16": 2,
    "float8_e4m3fn": 1, "float8_e5m2": 1, "int8": 1,
}

# Tensor name patterns that mark expert weights (MoE)
_EXPERT_PATTERNS = ("experts.", ".expert.", "block_sparse_moe.experts",
                    "mlp.experts", ".w1.", ".w2.", ".w3.")  # conservative


@dataclass
class ArchSpec:
    """Architecture and weight specification of a model (for the calculator)."""
    name: str = ""
    # measured (safetensors)
    param_count: int = 0
    dense_bytes: int = 0
    expert_bytes: int = 0
    stored_dtype_bytes: float = 2.0
    # Architecture shape (config.json)
    num_layers: int = 0
    hidden_dim: int = 0
    num_heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    is_moe: bool = False
    num_experts: int = 0
    experts_per_tok: int = 0
    sliding_window: int = 0
    has_linear_layers: bool = False
    mla_kv_lora_rank: int = 0
    # Serving assumptions
    serving_bytes_per_param: float = 0.0  # 0 = same as the checkpoint
    kv_bytes: int = 2
    # Provenance / quality
    source: str = "unknown"
    uncertain_fields: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def total_weight_bytes(self) -> int:
        return int(self.dense_bytes + self.expert_bytes)


@dataclass
class GPUTarget:
    gpu_type: str = "B200"          # "A100" | "H100" | "B200"
    gpu_count: int = 1              # hard bound TP x DP x replicas <= gpu_count

    @property
    def vram_gb(self) -> int:
        return GPU_VRAM.get(self.gpu_type, 80)


def _hf_url(model_id: str, filename: str, raw: bool = True) -> str:
    mid = model_id.replace("https://huggingface.co/", "").strip("/")
    kind = "raw" if raw else "resolve"
    return f"https://huggingface.co/{mid}/{kind}/main/{filename}"


def _http_json(url: str, timeout: int = 15) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "GPU-LLM-Manager/4.5"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _fetch_st_header(url: str, timeout: int = 15) -> dict:
    """Loads only the header of a safetensors file via a range request."""
    req = urllib.request.Request(url, headers={"User-Agent": "GPU-LLM-Manager/4.5",
                                               "Range": "bytes=0-7"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        n = int.from_bytes(r.read(8), "little")
    if n <= 0 or n > 100 * 1024 * 1024:  # Sanity: header < 100 MB
        raise ValueError("Unplausible safetensors-Header-Länge")
    req2 = urllib.request.Request(url, headers={"User-Agent": "GPU-LLM-Manager/4.5",
                                                "Range": f"bytes=8-{8 + n - 1}"})
    with urllib.request.urlopen(req2, timeout=timeout) as r:
        return json.loads(r.read(n).decode("utf-8"))


def _classify_tensor_name(name: str) -> bool:
    """True if the tensor belongs to an MoE expert."""
    return any(p in name for p in _EXPERT_PATTERNS)


def _accumulate_st_header(header: dict, acc: dict) -> None:
    """Sums parameter count and bytes (dense/expert) from a safetensors header."""
    for tname, meta in header.items():
        if tname == "__metadata__" or not isinstance(meta, dict):
            continue
        shape = meta.get("shape") or []
        offs = meta.get("data_offsets") or [0, 0]
        dtype = (meta.get("dtype") or "").upper()
        nparams = 1
        for d in shape:
            nparams *= int(d)
        nbytes = int(offs[1]) - int(offs[0]) if len(offs) == 2 else 0
        acc["param_count"] += nparams
        acc["total_bytes"] += nbytes
        if _classify_tensor_name(tname):
            acc["expert_bytes"] += nbytes
        else:
            acc["dense_bytes"] += nbytes
        if dtype in _ST_DTYPE_BYTES:
            acc.setdefault("_dtypes", set()).add(dtype)


def _read_architecture(config: dict, spec: ArchSpec) -> None:
    """Reads the architecture shape from config.json into spec (for KV/sharding)."""
    spec.hidden_dim = (config.get("hidden_size") or config.get("d_model")
                       or config.get("n_embd") or 0)
    spec.num_layers = (config.get("num_hidden_layers") or config.get("n_layer")
                       or config.get("num_layers") or 0)
    spec.num_heads = (config.get("num_attention_heads") or config.get("n_head")
                      or config.get("num_heads") or 0)
    spec.kv_heads = (config.get("num_key_value_heads") or config.get("num_kv_heads")
                     or spec.num_heads or 0)
    spec.head_dim = config.get("head_dim") or (
        (spec.hidden_dim // spec.num_heads) if spec.num_heads else 0)
    # MoE
    n_exp = (config.get("num_experts") or config.get("n_routed_experts")
             or config.get("num_local_experts") or 0)
    if n_exp:
        spec.is_moe = True
        spec.num_experts = n_exp
        spec.experts_per_tok = (config.get("num_experts_per_tok")
                                or config.get("moe_topk") or 0)
    # Sliding window
    sw = config.get("sliding_window")
    if sw and config.get("use_sliding_window", True):
        spec.sliding_window = int(sw)
    # MLA (DeepSeek style)
    if config.get("kv_lora_rank"):
        spec.mla_kv_lora_rank = int(config["kv_lora_rank"])
    # Hybrid/SSM indicators
    lt = config.get("layer_types") or []
    if any("linear" in str(x).lower() or "mamba" in str(x).lower() for x in lt):
        spec.has_linear_layers = True
    if config.get("torch_dtype") in _TORCH_DTYPE_BYTES:
        spec.stored_dtype_bytes = _TORCH_DTYPE_BYTES[config["torch_dtype"]]


def fetch_model_spec(model_id: str, max_shards: int = 40) -> Tuple[ArchSpec, str]:
    """
    Builds an ArchSpec from HuggingFace metadata.
    Source priority: safetensors index/header (real params + dense/expert
    split) -> bin index -> analytical estimate. config.json is always used for
    the architecture shape.
    Returns (spec, status_text).
    """
    spec = ArchSpec(name=model_id.replace("https://huggingface.co/", "").strip("/"))
    msgs = []

    # --- config.json (architecture shape; not for the parameter count) ---
    config = {}
    try:
        config = _http_json(_hf_url(spec.name, "config.json"))
        _read_architecture(config, spec)
    except Exception as e:
        spec.uncertain_fields.append("architecture")
        msgs.append(f"⚠️ config.json nicht lesbar: {e}")

    # --- Weights: safetensors index ---
    weights_done = False
    try:
        idx = _http_json(_hf_url(spec.name, "model.safetensors.index.json"))
        weight_map = idx.get("weight_map", {})
        shards = sorted(set(weight_map.values()))
        if shards and len(shards) <= max_shards:
            acc = {"param_count": 0, "total_bytes": 0, "dense_bytes": 0, "expert_bytes": 0}
            for shard in shards:
                hdr = _fetch_st_header(_hf_url(spec.name, shard, raw=False))
                _accumulate_st_header(hdr, acc)
            spec.param_count = acc["param_count"]
            spec.dense_bytes = acc["dense_bytes"]
            spec.expert_bytes = acc["expert_bytes"]
            dtypes = acc.get("_dtypes", set())
            if dtypes:
                spec.stored_dtype_bytes = max(_ST_DTYPE_BYTES.get(d, 2) for d in dtypes)
            spec.source = "safetensors_index"
            weights_done = True
            msgs.append(f"✅ {len(shards)} Shard(s) gelesen, exakte Parameterzahl.")
        elif shards:
            # Too many shards: total size from the index + torch_dtype only
            total = idx.get("metadata", {}).get("total_size", 0)
            if total:
                spec.dense_bytes = int(total)  # no split
                spec.expert_bytes = 0
                spec.param_count = int(total / spec.stored_dtype_bytes)
                spec.source = "safetensors_index_total"
                spec.uncertain_fields.append("dense_expert_split")
                weights_done = True
                msgs.append(f"✅ {len(shards)} Shards (>{max_shards}): Gesamtgröße aus Index, "
                            f"Split unsicher.")
    except urllib.error.HTTPError:
        pass
    except Exception as e:
        msgs.append(f"⚠️ safetensors-Index: {e}")

    # --- Fallback: a single model.safetensors ---
    if not weights_done:
        try:
            hdr = _fetch_st_header(_hf_url(spec.name, "model.safetensors", raw=False))
            acc = {"param_count": 0, "total_bytes": 0, "dense_bytes": 0, "expert_bytes": 0}
            _accumulate_st_header(hdr, acc)
            spec.param_count = acc["param_count"]
            spec.dense_bytes = acc["dense_bytes"]
            spec.expert_bytes = acc["expert_bytes"]
            dtypes = acc.get("_dtypes", set())
            if dtypes:
                spec.stored_dtype_bytes = max(_ST_DTYPE_BYTES.get(d, 2) for d in dtypes)
            spec.source = "safetensors_header"
            weights_done = True
            msgs.append("✅ Einzel-safetensors gelesen, exakte Parameterzahl.")
        except Exception:
            pass

    # --- Fallback: pytorch_model.bin.index.json ---
    if not weights_done:
        try:
            idx = _http_json(_hf_url(spec.name, "pytorch_model.bin.index.json"))
            total = idx.get("metadata", {}).get("total_size", 0)
            if total:
                spec.dense_bytes = int(total)
                spec.param_count = int(total / spec.stored_dtype_bytes)
                spec.source = "bin_index"
                spec.uncertain_fields.append("dense_expert_split")
                weights_done = True
                msgs.append("✅ bin-Index: Gesamtgröße gelesen, Split unsicher.")
        except Exception:
            pass

    # --- Last fallback: analytical estimate (MoE-correct!) ---
    if not weights_done:
        spec.source = "config_estimate"
        spec.uncertain_fields.append("param_count")
        h, L = spec.hidden_dim, spec.num_layers
        inter = config.get("intermediate_size") or (h * 4 if h else 0)
        vocab = config.get("vocab_size") or 0
        if h and L:
            kv_dim = (h // spec.num_heads) * spec.kv_heads if spec.num_heads else h
            attn = (2 * h * h + 2 * h * kv_dim) * L
            if spec.is_moe and spec.num_experts:
                moe_inter = config.get("moe_intermediate_size") or inter
                mlp = 3 * h * moe_inter * spec.num_experts * L  # ALL experts
            else:
                mlp = 3 * h * inter * L
            emb = 2 * vocab * h
            total_params = attn + mlp + emb
            spec.param_count = int(total_params)
            spec.dense_bytes = int(total_params * spec.stored_dtype_bytes)
            msgs.append("⚠️ Keine Gewichts-Metadaten erreichbar — analytische Schätzung "
                        "(MoE berücksichtigt), als unsicher markiert.")
        else:
            msgs.append("❌ Weder Gewichts-Metadaten noch genügend config.json-Felder.")

    # Plausibility hints
    if spec.is_moe and spec.expert_bytes == 0 and "dense_expert_split" not in spec.uncertain_fields:
        spec.notes.append("MoE erkannt, aber keine Experten-Tensoren klassifiziert — "
                          "Tensornamen-Muster prüfen.")

    status = "\n".join(msgs) if msgs else "Keine Daten."
    return spec, status


def estimate_weights_per_gpu(spec: ArchSpec, tp: int, ep: int) -> float:
    """Weight VRAM per GPU in GB. MoE: dense / TP, experts / EP."""
    bpp_factor = 1.0
    if spec.serving_bytes_per_param > 0 and spec.stored_dtype_bytes > 0:
        bpp_factor = spec.serving_bytes_per_param / spec.stored_dtype_bytes
    dense = spec.dense_bytes * bpp_factor
    expert = spec.expert_bytes * bpp_factor
    per_gpu = dense / max(1, tp) + expert / max(1, ep)
    return per_gpu / (1024 ** 3)


def estimate_kv_per_gpu(spec: ArchSpec, tp: int, seq: int, batch: int) -> Tuple[float, float]:
    """KV cache per GPU in GB, as a band (low, high). GQA floor + architecture correction."""
    if not (spec.num_layers and spec.head_dim and spec.kv_heads):
        return (0.0, 0.0)
    kv_heads_per_rank = spec.kv_heads / max(1, min(tp, spec.kv_heads))  # GQA floor
    per_tok_layer = 2 * spec.head_dim * kv_heads_per_rank * spec.kv_bytes

    # Upper bound: every layer full attention, full sequence
    high = per_tok_layer * seq * batch * spec.num_layers

    # Lower bound: architecture features fully effective
    low_seq = seq
    if spec.sliding_window and seq > spec.sliding_window:
        low_seq = spec.sliding_window
    low = per_tok_layer * low_seq * batch * spec.num_layers

    if spec.mla_kv_lora_rank:
        # MLA: compressed latent KV instead of kv_heads x head_dim
        mla_per_tok_layer = 2 * spec.mla_kv_lora_rank * spec.kv_bytes / max(1, min(tp, spec.kv_heads or 1))
        mla = mla_per_tok_layer * seq * batch * spec.num_layers
        low = min(low, mla)
        high = min(high, mla * 1.3)

    gb = 1024 ** 3
    return (low / gb, high / gb)


def enumerate_scenarios(spec: ArchSpec, target: GPUTarget) -> List[dict]:
    """Plausible (tp, ep, dp, replicas) combinations under TP x DP x replicas <= gpu_count."""
    n = max(1, target.gpu_count)
    tp_options = [t for t in (1, 2, 4, 8) if t <= n]
    # TP divisibility (with GQA replication: do NOT enforce kv_heads divisibility)
    valid_tp = []
    for t in tp_options:
        if spec.num_heads and spec.num_heads % t != 0:
            continue
        if spec.hidden_dim and spec.hidden_dim % t != 0:
            continue
        valid_tp.append(t)
    if not valid_tp:
        valid_tp = [1]

    scenarios = []
    for tp in valid_tp:
        for dp in (1, 2, 4):
            for rep in (1, 2, 3, 4):
                total = tp * dp * rep
                if total > n:
                    continue
                # EP: only meaningful for MoE; experts spread across the TP x DP ranks
                ep = (tp * dp) if spec.is_moe else 1
                scenarios.append({"tp": tp, "ep": ep, "dp": dp, "replicas": rep,
                                  "gpus_total": total})
    # Thin out duplicates (same balance): unique by (tp,ep,dp,replicas)
    seen = set()
    uniq = []
    for s in scenarios:
        key = (s["tp"], s["ep"], s["dp"], s["replicas"])
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    return uniq


def estimate_scenario(spec: ArchSpec, scenario: dict, target: GPUTarget,
                      seq: int, batch: int) -> dict:
    """VRAM/GPU, fits-on-hardware and utilisation for one scenario."""
    w = estimate_weights_per_gpu(spec, scenario["tp"], scenario["ep"])
    kv_low, kv_high = estimate_kv_per_gpu(spec, scenario["tp"], seq, batch)
    overhead_low = (w + kv_low) * 0.10
    overhead_high = (w + kv_high) * 0.10
    total_low = w + kv_low + overhead_low
    total_high = w + kv_high + overhead_high
    vram = target.vram_gb
    fits = total_high <= vram * 0.95
    util_high = (total_high / vram * 100) if vram else 0
    return {**scenario,
            "weights_gb": w,
            "kv_low_gb": kv_low, "kv_high_gb": kv_high,
            "total_low_gb": total_low, "total_high_gb": total_high,
            "fits": fits, "util_pct": util_high}


def _throughput_hint(scenario: dict) -> str:
    parts = []
    if scenario["tp"] > 1:
        parts.append(f"TP{scenario['tp']}↓Latenz/+Komm")
    if scenario["dp"] > 1:
        parts.append(f"DP{scenario['dp']}×Durchsatz")
    if scenario["replicas"] > 1:
        parts.append(f"{scenario['replicas']}×Replicas")
    if scenario.get("ep", 1) > 1:
        parts.append(f"EP{scenario['ep']}")
    return ", ".join(parts) if parts else "Einzel-GPU"


def build_scenario_table(spec: ArchSpec, target: GPUTarget,
                         seq: int, batch: int) -> List[List]:
    """Returns table rows for gr.Dataframe (header logic lives in the handler)."""
    rows = []
    for sc in enumerate_scenarios(spec, target):
        r = estimate_scenario(spec, sc, target, seq, batch)
        kv = (f"{r['kv_low_gb']:.0f}–{r['kv_high_gb']:.0f}"
              if r['kv_high_gb'] > 0 else "n/a")
        total = f"{r['total_low_gb']:.0f}–{r['total_high_gb']:.0f}"
        rows.append([
            r["tp"],
            r["ep"] if spec.is_moe else "—",
            r["dp"],
            r["replicas"],
            r["gpus_total"],
            f"{r['weights_gb']:.1f}",
            kv,
            total,
            "✅" if r["fits"] else "❌",
            f"{r['util_pct']:.0f}%",
            _throughput_hint(r),
        ])
    # Ordering: fitting scenarios first, then by GPU count, then by utilisation
    rows.sort(key=lambda x: (x[8] != "✅", x[4], x[9]))
    return rows



# ============================================================================
# I18N - bilingual user interface (German/English)
# German is the source language in the code; the dictionary maps it exactly
# onto English. Unknown strings pass through unchanged (fail-safe).
# Diagnostics: LLM_MANAGER_I18N_DEBUG=1 logs untranslated strings.
# ============================================================================
_GRADIO_MODULE = gr
_STARTUP_RESTORE_DONE = False  # Auto-restore runs exactly once per process
_I18N_DEBUG = os.environ.get("LLM_MANAGER_I18N_DEBUG", "") == "1"
_I18N_MISSING: set = set()
_I18N_DYNAMIC_OK: set = set()  # already-translated output produced by _tf

def _i18n_load_dictionary() -> dict:
    """Loads the EN dictionary from i18n/en.json.

    Search order: the LLM_MANAGER_I18N_FILE environment variable, otherwise
    i18n/en.json next to manager.py. If the file is missing or broken the
    application keeps running unchanged - the English UI then shows German
    text (passthrough), there is no startup failure."""
    candidates = []
    env_path = os.environ.get("LLM_MANAGER_I18N_FILE")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path(__file__).resolve().parent / "i18n" / "en.json")
    for path in candidates:
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
                print(f"⚠️  I18N: {path} enthält kein Objekt — Oberfläche bleibt deutsch.")
                return {}
        except Exception as exc:
            print(f"⚠️  I18N: {path} nicht ladbar ({exc}) — Oberfläche bleibt deutsch.")
            return {}
    print("⚠️  I18N: i18n/en.json nicht gefunden — englische Oberfläche zeigt deutsche Texte.")
    return {}


_I18N_EN = _i18n_load_dictionary()


_I18N_TRANSLATABLE_KWARGS = ("label", "info", "placeholder", "title")
_I18N_POSITIONAL_CLASSES = {"Markdown", "Button", "Tab", "TabItem", "Accordion", "HTML", "Checkbox"}
_I18N_VALUE_CLASSES = {"Button", "Markdown", "HTML"}



_I18N_IDENTICAL = {
    '2. sudo reboot',
    '          LLM Manager - Status',
    '- Concurrency: {concurrency}',
    'Native Code / FFI',
    '  GPU {gpu.index}: {gpu.short_name} ({gpu.memory_gb} GB) [MIG ✅]',
    '/v1 (via LiteLLM)',
    '## Time Per Output Token (TPOT)',
    'Layers {spec.num_layers}, hidden {spec.hidden_dim}, heads {spec.num_heads}, kv_heads {spec.kv_heads}, head_dim {spec.head_dim}',
    '### auto_map in config.json',
    'Chat (Standard-LLM)',
    'Embedding',
    'Reranker / Scoring',
    'Speech-to-Text (Batch)',
    'Realtime STT (Streaming)',
    'Vision-Language',
    'Text-to-Speech',
    'Qwen3 TTS',
    'Voxtral TTS',
    'FishSpeech / Fish-S2-Pro',
    'CosyVoice 3',
    'Qwen2.5 Omni',
    'Qwen3 Omni MoE',
    'MIMO Audio',
    'Bagel',
    'Bagel Think',
    'GLM Image',
    'MingFlash Omni TTS',
    'MOSS TTS (v1.5 / 8B)',
    'MOSS TTSD (Dialog)',
    'MOSS TTS Realtime',
    'MOSS TTS Nano',
    '192.168.1.0/24, 10.0.0.0/8',
    '32768',
    '🔄',
    '---',  # deliberately untranslated technical strings - keeps the debug log quiet
    '',
    '\n        <style>\n        .container { max-width: 1400px; margin: auto; }\n        footer { display: none !important; }\n        </style>\n        ',
    '- name: llm3-med\n  params:\n    temperature: 1.0\n  extra_body:\n    chat_template_kwargs:\n      enable_thinking: true',
    '- name: llm3-med\n  params:\n    temperature: 1.0\n  extra_body:\n    chat_template_kwargs:\n      enable_thinking: true\n      reasoning_effort: medium',
    '--kv-cache-dtype fp8',
    '?',
    'API Base URL',
    'Concurrency',
    'DP',
    'Download',
    'EP',
    'LLM Manager',
    'GPUs',
    'Hostname',
    'Hostname (FQDN)',
    'KV/GPU',
    'Key',
    'Logs',
    'Model ID',
    'Name',
    'Prompt',
    'RPM',
    'Rep',
    'Replicas',
    'Spend',
    'Start',
    'Status',
    'TP',
    'Temperature',
    'Tokens',
    'Top-K',
    'Top-P',
    'Total/GPU',
    'VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8=1\nVLLM_MOE_DP_CHUNK_SIZE=512',
    'admin@example.com',
    'extra_body:\n  thinking:\n    type: disabled',
    'hf_...',
    'llm.example.com',
    'vLLM',
    '{_v0:.0f} ms',
    '{_v0} {msg}',
    '{val:.2f} s',
    '—',
    '❌ {msg}',
    '🌐 LiteLLM & HTTPS',
    '🏎️ Benchmark',
    '💬 Chat',
    '📈 Monitoring',
    '📊 Status',
    '🔄 Updates',
    '🔲 MIG',
    '🟢 PostgreSQL: {c.status}',
}


def _i18n_pick_lang(header) -> str:
    """Language choice from Accept-Language: q-weighted, first best de/en tag.
    Without a header, or without a match, German wins (the source language)."""
    if not header:
        return "/de/"
    best_lang, best_q = "de", -1.0
    for part in str(header).split(","):
        tag, _sep, params = part.strip().partition(";")
        q = 1.0
        for p in params.split(";"):
            p = p.strip()
            if p.startswith("q="):
                try:
                    q = float(p[2:])
                except ValueError:
                    q = 0.0
        t = tag.strip().lower()
        lang = "de" if t.startswith("de") else ("en" if t.startswith("en") else None)
        if lang is not None and q > 0 and q > best_q:  # q=0 = explicitly excluded
            best_lang, best_q = lang, q
    return f"/{best_lang}/"


def _i18n_tr(lang: str, s):
    """Exact translation; unknown or non-en -> unchanged."""
    if lang == "en" and isinstance(s, str):
        if s in _I18N_EN:
            return _I18N_EN[s]
        if _I18N_DEBUG and s.strip() and s not in _I18N_IDENTICAL and s not in _I18N_DYNAMIC_OK and s not in _I18N_MISSING:
            _I18N_MISSING.add(s)
            print(f"[i18n] ohne Uebersetzung: {s!r}")
    return s


def _i18n_trf(lang: str, template: str, **kw) -> str:
    """Template translation for dynamic messages; tolerant of format errors."""
    tpl = _i18n_tr(lang, template)
    try:
        out = tpl.format(**kw)
    except Exception:
        try:
            out = template.format(**kw)
        except Exception:
            out = template
    if _I18N_DEBUG and len(_I18N_DYNAMIC_OK) < 2000:
        _I18N_DYNAMIC_OK.add(out)   # debug mode only: noise suppression
    return out



_I18N_TEMPLATES: list = []  # compiled from en.json: (pattern, EN with positional groups)
_I18N_PLACEHOLDER = re.compile(r"\{[^{}]+\}")


def _i18n_compile_templates(dictionary: dict) -> list:
    """Compiles dictionary entries containing placeholders into line matchers.

    An entry such as  "Modell '{_v0}' gelöscht ({_v1} freigegeben)"  becomes a
    regex over the German text; the groups are substituted position-for-position
    into the English translation. This keeps the translations of dynamic
    messages entirely inside i18n/en.json."""
    compiled = []
    for de, en in dictionary.items():
        names = _I18N_PLACEHOLDER.findall(de)
        if not names or "\n" in de:
            continue
        parts = _I18N_PLACEHOLDER.split(de)
        if len("".join(parts).strip()) < 4:
            continue  # too unspecific - would match arbitrary lines
        pattern = re.compile("^" + "(.*?)".join(re.escape(p) for p in parts) + "$")
        en_pos = en
        for i, name in enumerate(names):
            en_pos = en_pos.replace(name, "{" + str(i) + "}", 1)
        compiled.append((len("".join(parts)), pattern, en_pos))
    compiled.sort(key=lambda x: -x[0])  # most specific first
    return [(p, e) for _l, p, e in compiled]


def _i18n_trl(lang: str, text):
    """Line-by-line translation for text assembled outside the UI layer:
    exact match, then indentation-normalised match, then template pattern -
    otherwise unchanged."""
    if lang != "en" or not isinstance(text, str):
        return text
    out = []
    for line in text.split("\n"):
        t = _I18N_EN.get(line)
        if t is None:
            stripped = line.strip()
            if stripped:
                indent = line[: len(line) - len(line.lstrip())]
                hit = _I18N_EN.get(stripped)
                if hit is not None:
                    t = indent + hit
                else:
                    for pat, en in _I18N_TEMPLATES:
                        m = pat.match(stripped)
                        if m:
                            t = indent + en.format(*m.groups())
                            break
        out.append(t if t is not None else line)
    return "\n".join(out)


_I18N_TEMPLATES = _i18n_compile_templates(_I18N_EN)


class _I18nCallable:
    """Wraps a gr attribute; translates text kwargs on call, then passes through."""
    __slots__ = ("_fn", "_name", "_lang")

    def __init__(self, fn, name, lang):
        self._fn, self._name, self._lang = fn, name, lang

    def __call__(self, *args, **kwargs):
        if self._lang == "en":
            if args and self._name in _I18N_POSITIONAL_CLASSES and isinstance(args[0], str):
                args = (_i18n_tr("en", args[0]),) + args[1:]
            for k in _I18N_TRANSLATABLE_KWARGS:
                if isinstance(kwargs.get(k), str):
                    kwargs[k] = _i18n_tr("en", kwargs[k])
            if self._name in _I18N_VALUE_CLASSES and isinstance(kwargs.get("value"), str):
                kwargs["value"] = _i18n_tr("en", kwargs["value"])
            hd = kwargs.get("headers")
            if isinstance(hd, list):
                kwargs["headers"] = [_i18n_tr("en", h) if isinstance(h, str) else h for h in hd]
        return self._fn(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self._fn, item)


class _I18nGradio:
    """Transparent gr facade: calls run through _I18nCallable, everything else raw."""
    __slots__ = ("_m", "_lang")

    def __init__(self, module, lang):
        self._m, self._lang = module, lang

    def __getattr__(self, name):
        obj = getattr(self._m, name)
        if callable(obj):
            return _I18nCallable(obj, name, self._lang)
        return obj


def _i18n_lang_switch_html(lang: str) -> str:
    de = "<b>DE</b>" if lang == "de" else "<a href='../de/' target='_top'>DE</a>"
    en = "<b>EN</b>" if lang == "en" else "<a href='../en/' target='_top'>EN</a>"
    return ("<div style='text-align:right;font-size:0.85em;opacity:0.8;'>"
            f"\U0001F310 {de} \u00b7 {en}</div>")


def create_app(config_mgr: ConfigManager, docker_mgr: DockerManager, cache_mgr: CacheManager, energy_mgr: EnergyMonitor, lang: str = "de") -> gr.Blocks:
    """Creates the Gradio application (one instance per language)."""
    global _STARTUP_RESTORE_DONE
    # --- I18N context of this app instance ---------------------------------
    _t = lambda s: _i18n_tr(lang, s)          # static/constant texts
    _tf = lambda template, **kw: _i18n_trf(lang, template, **kw)  # messages
    gr = _I18nGradio(_GRADIO_MODULE, lang)    # translates component kwargs
    _tl = lambda text: _i18n_trl(lang, text)  # backend display texts (line by line)
    
    # Disable analytics (GDPR-friendly) - must be set before Blocks is created
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    
    # Start the energy monitor
    energy_mgr.start()
    
    # ==========================================================================
    # Helper functions
    # ==========================================================================
    
    def refresh_status(reveal_secrets: bool = False) -> str:
        """Refreshes the system status.

        reveal_secrets: when True, secrets (API key, Grafana password) are
        shown in clear text (global reveal toggle).
        """
        lines = ["═" * 60]
        lines.append(_tf('          LLM Manager - Status'))
        lines.append("═" * 60)
        
        # System info
        lines.append(f"\n🖥️  System: {gpu_discovery.get_system_summary()}")
        if gpu_discovery.has_nvlink:
            lines.append(_t("   🔗 NVLink-Verbindungen erkannt"))
        
        # GPU status
        lines.append(_t("\n📊 GPU-Belegung:"))
        lines.append("─" * 40)
        used_gpus = config_mgr.get_used_gpus()
        for gpu in gpu_discovery.gpus:
            mig_status = mig_mgr.get_mig_status(gpu.index)
            
            if mig_status["enabled"]:
                lines.append(_tf('  GPU {gpu.index}: {gpu.short_name} ({gpu.memory_gb} GB) [MIG ✅]', gpu=gpu))
                # Show the MIG instances
                assigned = {}
                for model in config_mgr.get_all_models():
                    if model.mig_device:
                        assigned[model.mig_device] = model.name
                
                for inst in mig_status["instances"]:
                    model_name = assigned.get(inst.device_id, "")
                    if model_name:
                        running = docker_mgr.get_container_status(model_name) == "running"
                        icon = "🟢" if running else "🟡"
                        lines.append(f"    {icon} MIG {inst.device_id} ({inst.profile}, {inst.memory_gb} GB) → {model_name}")
                    else:
                        lines.append(_tf('    🔵 MIG {inst.device_id} ({inst.profile}, {inst.memory_gb} GB) → frei', inst=inst))
            else:
                assigned = ""
                assigned_model = None
                for model in config_mgr.get_all_models():
                    if gpu.index in model.gpu_ids and not model.mig_device:
                        assigned_model = model
                        break
                
                if assigned_model:
                    # The GPU is assigned to a model
                    replicas = max(1, getattr(assigned_model, "replicas", 1))
                    is_running = False
                    if replicas > 1:
                        running_count = sum(1 for ri in range(replicas) 
                                          if docker_mgr.get_container_status(f"{assigned_model.name}-{ri}") == "running")
                        is_running = running_count > 0
                        replica_info = f" ({replicas}R)"
                    else:
                        is_running = docker_mgr.get_container_status(assigned_model.name) == "running"
                        replica_info = ""
                    
                    if is_running:
                        status_icon = "🟢"
                        assigned = f"{assigned_model.name}{replica_info}"
                    else:
                        status_icon = "🟡"
                        assigned = _tf('{assigned_model.name} (gestoppt)', assigned_model=assigned_model)
                else:
                    # The GPU is free
                    status_icon = "🔵"
                    assigned = _t("Frei")
                
                lines.append(f"  {status_icon} GPU {gpu.index}: {assigned} ({gpu.short_name}, {gpu.memory_gb} GB)")
        
        # Models
        lines.append(_t("\n📦 Konfigurierte Modelle:"))
        lines.append("─" * 40)
        models = config_mgr.get_all_models()
        if not models:
            lines.append(_t("  Keine Modelle konfiguriert"))
        else:
            for model in models:
                # With replicas: check whether at least one container is running
                replicas = max(1, getattr(model, "replicas", 1))
                if replicas > 1:
                    running_count = sum(1 for ri in range(replicas) 
                                      if docker_mgr.get_container_status(f"{model.name}-{ri}") == "running")
                    if running_count == replicas:
                        icon = "🟢"
                        status = _tf('Läuft ({replicas} Replicas)', replicas=replicas)
                    elif running_count > 0:
                        icon = "🟡"
                        status = f"Teilweise ({running_count}/{replicas} Replicas)"
                    else:
                        icon = "🔴"
                        status = _t("Gestoppt")
                else:
                    actual_status = docker_mgr.get_container_status(model.name)
                    if actual_status == "running":
                        icon = "🟢"
                        status = _t("Läuft")
                    elif actual_status == "exited":
                        icon = "🟡"
                        status = _t("Gestoppt")
                    else:
                        icon = "🔴"
                        status = _t("Nicht gestartet")
                
                lines.append(f"  {icon} {model.name}")
                lines.append(f"      Model: {model.hf_model_id}")
                type_label = MODEL_TYPES.get(model.model_type, model.model_type)
                if model.mig_device:
                    lines.append(_tf('      Typ: {type_label} | MIG {model.mig_device} | Quant: {model.quantization}', type_label=type_label, model=model))
                else:
                    lines.append(_tf('      Typ: {type_label} | GPUs: {model.gpu_ids} | Quant: {model.quantization}', type_label=type_label, model=model))
                
                # Endpoint info, depending on the routing type
                type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, {})
                litellm_mode = type_defaults.get("litellm_mode")
                hostname = config_mgr.config.https_hostname
                if type_defaults.get("litellm_routing", True):
                    if litellm_mode == "embedding":
                        lines.append(_tf('      Endpunkt: /v1/embeddings (via LiteLLM)'))
                    elif litellm_mode == "rerank":
                        lines.append(_tf('      Endpunkt: /v1/rerank (via LiteLLM)'))
                    else:
                        lines.append(_tf('      Endpunkt: /v1 (via LiteLLM, model={model.name})', model=model))
                elif hostname:
                    lines.append(f"      Endpunkt: https://{hostname}/models/{model.name}/v1")
                else:
                    lines.append(f"      Endpunkt: /models/{model.name}/v1")
                
                lines.append(f"      Status: {status}")
        
        lines.append("\n" + "═" * 60)
        return "\n".join(lines)
    
    def get_infra_status(reveal_secrets: bool = False) -> str:
        """Returns the infrastructure status.

        reveal_secrets: when True, secrets (API key, Grafana password) are
        shown in clear text (global reveal toggle).
        """
        lines = []
        
        # Docker network
        lines.append(_t("🐳 Docker-Netzwerk:"))
        lines.append("─" * 40)
        try:
            network = docker_mgr.client.networks.get(DOCKER_NETWORK)
            subnet = ""
            for cfg in network.attrs.get("IPAM", {}).get("Config", []):
                subnet = cfg.get("Subnet", "")
            gateway = ""
            for cfg in network.attrs.get("IPAM", {}).get("Config", []):
                gateway = cfg.get("Gateway", "")
            lines.append(_tf('  Netzwerk: {_v0}', _v0=DOCKER_NETWORK))
            lines.append(f"  Subnet:   {subnet}")
            lines.append(f"  Gateway:  {gateway}")
        except Exception as e:
            lines.append(_tf("  ❌ Netzwerk '{DOCKER_NETWORK}' nicht gefunden", DOCKER_NETWORK=DOCKER_NETWORK))
        
        # Infrastructure containers
        lines.append(_t("\n🔧 Infrastruktur-Container:"))
        lines.append("─" * 40)
        infra_containers = [
            ("caddy-proxy", "Caddy HTTPS"),
            ("litellm-proxy", "LiteLLM Proxy"),
            ("litellm-db", "PostgreSQL"),
            ("prometheus", "Prometheus"),
            ("grafana", "Grafana"),
            ("nvidia-gpu-exporter", "DCGM Exporter"),
        ]
        for container_name, label in infra_containers:
            try:
                container = docker_mgr.client.containers.get(container_name)
                if container.status == "running":
                    # IP address
                    networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
                    ip = ""
                    for net_name, net_info in networks.items():
                        if net_info.get("IPAddress"):
                            ip = net_info["IPAddress"]
                            break
                    # Uptime
                    started = container.attrs.get("State", {}).get("StartedAt", "")
                    uptime = ""
                    if started:
                        try:
                            start_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
                            delta = datetime.now(start_dt.tzinfo) - start_dt
                            hours = delta.total_seconds() / 3600
                            if hours < 1:
                                uptime = f"{delta.total_seconds()/60:.0f}m"
                            elif hours < 24:
                                uptime = f"{hours:.0f}h"
                            else:
                                uptime = f"{hours/24:.0f}d {hours%24:.0f}h"
                        except Exception:
                            pass
                    
                    net_mode = "host" if container_name == "nvidia-gpu-exporter" else ""
                    ip_display = ip if ip else "(host-network)" if net_mode == "host" else "?"
                    lines.append(f"  🟢 {label:18s} {ip_display:18s} Up {uptime}")
                else:
                    lines.append(f"  🟡 {label:18s} {container.status}")
            except docker.errors.NotFound:
                lines.append(_tf('  🔴 {label:18s} Nicht gestartet', label=label))
        
        # Model containers
        lines.append(_t("\n📦 Modell-Container:"))
        lines.append("─" * 40)
        models = config_mgr.get_all_models()
        for model in models:
            replicas = max(1, getattr(model, "replicas", 1))
            names = _get_replica_names(model.name, replicas)
            for rname in names:
                cname = vllm_container_name(rname)
                try:
                    container = docker_mgr.client.containers.get(cname)
                    if container.status == "running":
                        networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
                        ip = ""
                        for _, net_info in networks.items():
                            if net_info.get("IPAddress"):
                                ip = net_info["IPAddress"]
                                break
                        lines.append(f"  🟢 {cname:30s} {ip:18s}")
                    else:
                        lines.append(f"  🟡 {cname:30s} {container.status}")
                except docker.errors.NotFound:
                    lines.append(_tf('  🔴 {cname:30s} Nicht gestartet', cname=cname))
        
        # HTTPS & API
        lines.append("\n🌐 HTTPS & API:")
        lines.append("─" * 40)
        if config_mgr.config.https_hostname:
            lines.append(f"  Hostname: {config_mgr.config.https_hostname}")
            lines.append(f"  ACME CA:  {config_mgr.config.acme_ca or _t('(nicht konfiguriert)')}")
            lines.append(f"  Endpoint: https://{config_mgr.config.https_hostname}/v1")
        else:
            lines.append(_t("  HTTPS nicht konfiguriert"))
            lines.append(_t("  Endpoint: http://localhost:4000/v1 (intern)"))
        lines.append(f"  API Key:  {_mask_secret(config_mgr.config.litellm_api_key, reveal=reveal_secrets)}")
        admin_ips = config_mgr.config.https_admin_ips
        lines.append(f"  Admin-IPs: {admin_ips if admin_ips else _t('(keine — /v1 gesperrt!)')}")
        
        # Alias hostnames
        aliases = config_mgr.config.alias_hostnames
        if aliases:
            lines.append(f"\n🏷️  Alias-Hostnames:")
            lines.append("─" * 40)
            for alias in aliases:
                lines.append(f"  {alias.get('hostname', '?')} → {alias.get('model', '?')}")
        
        # Monitoring
        if config_mgr.config.monitoring_enabled:
            lines.append(f"\n📈 Monitoring:")
            lines.append("─" * 40)
            if config_mgr.config.https_hostname:
                lines.append(f"  Grafana: https://{config_mgr.config.https_hostname}/grafana/")
            else:
                lines.append(f"  Grafana: http://localhost:3000")
            lines.append(f"  Grafana-PW: {_mask_secret(config_mgr.config.grafana_password, reveal=reveal_secrets)}")
            lines.append(_tf('  Retention: {_v0} Tage', _v0=config_mgr.config.monitoring_retention_days))
        
        return "\n".join(lines)
    
    def get_models_table() -> List[List]:
        """Returns the model data for the table."""
        hostname = config_mgr.config.https_hostname
        rows = []
        for model in config_mgr.get_all_models():
            replicas = max(1, getattr(model, "replicas", 1))
            if replicas <= 1:
                actual_status = docker_mgr.get_container_status(model.name)
                status_display = _t("🟢 Läuft") if actual_status == "running" else _t("🔴 Gestoppt")
            else:
                running = sum(1 for rn in _get_replica_names(model.name, replicas) if docker_mgr.get_container_status(rn) == "running")
                if running == replicas:
                    status_display = f"🟢 {running}/{replicas}"
                elif running > 0:
                    status_display = f"🟡 {running}/{replicas}"
                else:
                    status_display = f"🔴 0/{replicas}"
            
            # Type label
            type_label = MODEL_TYPES.get(model.model_type, model.model_type)
            
            # GPU/MIG display
            if model.mig_device:
                gpu_display = f"MIG {model.mig_device}"
            else:
                gpu_display = ", ".join(map(str, model.gpu_ids))
            
            # Endpoint/base URL
            type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, {})
            if type_defaults.get("litellm_routing", True):
                # Via LiteLLM - standard /v1 endpoint
                if hostname:
                    endpoint = f"https://{hostname}/v1"
                else:
                    endpoint = _t("/v1 (via LiteLLM)")
            else:
                # Direct - its own namespace
                if hostname:
                    endpoint = f"https://{hostname}/models/{model.name}/v1"
                else:
                    endpoint = f"/models/{model.name}/v1"
            
            # Open-access URL
            if getattr(model, "open_access", False) and _is_open_access_compatible(model.model_type):
                if hostname:
                    endpoint += f"\n🔓 https://{hostname}/open/{model.name}/v1"
                else:
                    endpoint += f"\n🔓 /open/{model.name}/v1"
            
            # Make the alias names visible on the base model
            aliases, _ = parse_litellm_aliases(getattr(model, "litellm_aliases", ""))
            if aliases:
                endpoint += "\n🔀 Aliase: " + ", ".join(a["name"] for a in aliases)

            # Target version (from the central image resolution) and, where it
            # differs, the actual version of the running container.
            rows.append([
                model.name,
                model.hf_model_id[:40] + "..." if len(model.hf_model_id) > 40 else model.hf_model_id,
                type_label,
                gpu_display,
                _vllm_version_cell(model),
                status_display,
                endpoint,
            ])
        return rows

    def _vllm_version_cell(model) -> str:
        """Content of the "vLLM" column: target version, plus the actual version when they differ."""
        try:
            resolved = docker_mgr.resolve_model_image(model)
        except Exception:
            return _t("?")
        soll = resolved.version or "?"
        if resolved.source == "override":
            soll += " (Override)"
        elif resolved.source == "model":
            soll += " 📌"

        # Determine the actual version of the running container (shown only when it differs)
        try:
            container = docker_mgr.get_container(
                model.name if max(1, getattr(model, "replicas", 1)) <= 1 else f"{model.name}-0")
            if container is None:
                return soll
            actual_image = ((container.attrs or {}).get("Config", {}) or {}).get("Image", "")
            if not actual_image or actual_image == resolved.image:
                return soll
            ist = _image_tag(actual_image)
            try:
                img = docker_mgr.client.images.get(actual_image)
                ist = docker_mgr._resolve_image_version(img) or ist
            except Exception:
                pass
            return _tf('{soll}\n⚠️ Ist: {ist}', soll=soll, ist=ist)
        except Exception:
            return soll
    
    def get_model_choices() -> List[str]:
        """Returns the list of model names."""
        return [m.name for m in config_mgr.get_all_models()]
    
    def add_model(name: str, hf_model: str, gpu_selection: List[str], 
                  mig_selection: str,
                  quantization: str, max_len: int, extra_args: str, chat_template: str = "", 
                  litellm_extra: str = "", model_type_label: str = "", 
                  image_override: str = "", host_port: int = 0,
                  extra_env: str = "", replicas: int = 1, open_access: bool = False, deploy_config_label: str = "", trust_remote_code: bool = False,
                  vllm_version: str = "", litellm_aliases: str = "") -> Tuple[str, List[List], str]:
        """Adds a new model."""
        # Validation
        if not name or not name.strip():
            return _t("❌ Modellname ist erforderlich"), get_models_table(), refresh_status()
        
        name = name.strip().lower().replace(" ", "-")
        name = re.sub(r'[^a-z0-9_-]', '', name)
        name = re.sub(r'-+', '-', name).strip('-')
        
        if not name:
            return _t("❌ Ungültiger Modellname"), get_models_table(), refresh_status()
        if name in ("open", "models", "v1"):
            return f"❌ Reservierter Modellname '{name}'", get_models_table(), refresh_status()
        if config_mgr.get_model(name):
            return _tf("❌ Modell '{name}' existiert bereits", name=name), get_models_table(), refresh_status()
        
        if not hf_model or not hf_model.strip():
            return _t("❌ HuggingFace Model ID ist erforderlich"), get_models_table(), refresh_status()
        
        # MIG or GPU assignment
        mig_device = ""
        gpu_ids = []
        
        if mig_selection and mig_selection.startswith("MIG "):
            # Extract the MIG device ID: "MIG 0:2 - 1g.23gb (23 GB)" -> "0:2"
            mig_match = re.match(r'MIG (\d+:\d+)', mig_selection)
            if mig_match:
                mig_device = mig_match.group(1)
                gpu_ids = []  # No whole GPUs when using MIG
            else:
                return _t("❌ Ungültige MIG-Auswahl"), get_models_table(), refresh_status()
        else:
            # Standard GPU assignment
            if not gpu_selection:
                return _t("❌ Mindestens eine GPU oder MIG-Instanz auswählen"), get_models_table(), refresh_status()
            
            gpu_ids = sorted([int(g) for g in gpu_selection])
            
            # Check whether the GPUs are free
            used = config_mgr.get_used_gpus()
            conflicts = set(gpu_ids) & used
            if conflicts:
                return _tf('❌ GPUs {conflicts} sind bereits belegt', conflicts=conflicts), get_models_table(), refresh_status()
            
            # Check whether the GPUs are in MIG mode
            for gid in gpu_ids:
                mig_status = mig_mgr.get_mig_status(gid)
                if mig_status["enabled"]:
                    return _tf('❌ GPU {gid} ist im MIG-Modus. Bitte MIG-Instanz verwenden oder MIG deaktivieren.', gid=gid), get_models_table(), refresh_status()
        
        # Resolve model_type from the label
        model_type = "chat"
        for key, label in MODEL_TYPES.items():
            if label == model_type_label:
                model_type = key
                break
        
        # Validate the LiteLLM extra field
        litellm_extra_clean = litellm_extra.strip() if litellm_extra else ""
        if litellm_extra_clean:
            try:
                yaml.safe_load(litellm_extra_clean)
            except yaml.YAMLError as e:
                return _tf('❌ Ungültiges YAML in LiteLLM Extra: {e}', e=e), get_models_table(), refresh_status()
        
        # Validate the LiteLLM aliases (saving is rejected on violation)
        aliases_clean = litellm_aliases.strip() if litellm_aliases else ""
        alias_err = validate_litellm_aliases(aliases_clean, name, config_mgr.get_all_models())
        if alias_err:
            return _tf('❌ LiteLLM-Aliase: {_v0}', _v0=_tl(alias_err)), get_models_table(), refresh_status()
        wm_probe = ModelConfig(name=name, hf_model_id="-", gpu_ids=[], model_type=model_type,
                               extra_args=extra_args or "", litellm_extra=litellm_extra_clean,
                               litellm_aliases=aliases_clean, watermark_mode="off")
        wm_err = validate_watermark_settings(wm_probe, config_mgr.config)
        if wm_err:
            return _tf('❌ Kennzeichnung: {_v0}', _v0=_tl(wm_err)), get_models_table(), refresh_status()
        
        # Create the model
        model = ModelConfig(
            name=name,
            hf_model_id=hf_model.strip(),
            gpu_ids=gpu_ids,
            mig_device=mig_device,
            model_type=model_type,
            quantization=quantization,
            max_model_len=int(max_len) if max_len else 32768,
            extra_args=extra_args.strip() if extra_args else "",
            chat_template=chat_template.strip() if chat_template else "",
            litellm_extra=litellm_extra_clean,
            image_override=image_override.strip() if image_override else "",
            host_port=int(host_port) if host_port else 0,
            extra_env=extra_env.strip() if extra_env else "",
            replicas=max(1, int(replicas) if replicas else 1),
            open_access=open_access if _is_open_access_compatible(model_type) else False,
            deploy_config=_deploy_config_key(deploy_config_label) if deploy_config_label else "",
            trust_remote_code=trust_remote_code,
            vllm_version=(vllm_version or "").strip(),
            litellm_aliases=aliases_clean,
        )
        
        config_mgr.add_model(model)
        type_label = MODEL_TYPES.get(model_type, model_type)
        location = f"MIG {mig_device}" if mig_device else f"GPU {gpu_ids}"
        replica_info = f", {replicas} Replicas" if int(replicas or 1) > 1 else ""
        msg = _tf("✅ Modell '{name}' hinzugefügt ({type_label}, {location}{replica_info})", name=name, type_label=type_label, location=location, replica_info=replica_info)
        return msg + _model_save_notes(model), get_models_table(), refresh_status()
    
    def _model_save_notes(model) -> str:
        """Non-blocking hints shown after a model has been saved.

        Bundles: the resolved target image, the minor-line hint, validation
        warnings from VERSION_RULES and the generated LiteLLM aliases.
        """
        notes = []
        try:
            resolved = docker_mgr.resolve_model_image(model)
        except Exception:
            resolved = None

        if resolved:
            notes.append(_tf('🐳 Ziel-Image: {resolved.image}', resolved=resolved))
            if resolved.needs_build:
                notes.append(_tf("   (Rezept '{resolved.recipe}' — wird beim Start gebaut, Basis {resolved.base_image})", resolved=resolved))

        # Info (not an error) when the per-model and the global version sit on
        # different minor lines.
        per_model = (getattr(model, "vllm_version", "") or "").strip()
        if per_model:
            if model_uses_omni_runtime(model):
                global_ver = (config_mgr.config.vllm_omni_version or
                              _image_tag(DEFAULT_VLLM_OMNI_IMAGE))
            else:
                global_ver = (config_mgr.config.vllm_version or
                              _image_tag(DEFAULT_VLLM_IMAGE))
            a, b = _minor_line(per_model), _minor_line(global_ver)
            if a and b and a != b:
                notes.append(_tf('ℹ️ Per-Modell-Version {per_model} und globale Version {global_ver} liegen auf verschiedenen Minor-Linien ({a} ↔ {b}). Das ist zulässig — Mischbetrieb ist gewollt.', per_model=per_model, global_ver=global_ver, a=a, b=b))

        # Validation warnings (non-blocking)
        for w in map(_tl, evaluate_version_rules(model, resolved.version if resolved else "")):
            notes.append(f"⚠️ {w}")

        # Name the generated aliases
        aliases, _ = parse_litellm_aliases(getattr(model, "litellm_aliases", ""))
        if aliases:
            notes.append(f"🔀 LiteLLM-Aliase: {', '.join(a['name'] for a in aliases)}")

        return ("\n" + "\n".join(notes)) if notes else ""

    def restore_after_reboot() -> Tuple[str, List[List], str]:
        """
        Restores the state after a reboot:
        1. Restore the MIG partitions
        2. Start PostgreSQL (for virtual keys)
        3. Start every model that was running before (status=running)
        4. Start LiteLLM
        5. Refresh the Caddy configuration
        """
        log = [_t("🔄 Wiederherstellung nach Reboot...\n")]
        
        # 1. Restore the MIG configuration
        log.append(_t("1️⃣  MIG-Konfiguration..."))
        try:
            ok, msg = mig_mgr.restore_mig_config(CONFIG_DIR)
            log.append(f"   {'✅' if ok else '❌'} {_tl(msg)}")
        except Exception as e:
            log.append(_tf('   ❌ MIG-Fehler: {e}', e=e))
        
        # 2. Start PostgreSQL
        log.append("\n2️⃣  PostgreSQL...")
        if config_mgr.config.db_password:
            try:
                ok, msg = docker_mgr.start_postgres(config_mgr.config.db_password)
                msg = _tl(msg)
                log.append(f"   {'✅' if ok else '❌'} {_tl(msg)}")
            except Exception as e:
                log.append(_tf('   ❌ PostgreSQL-Fehler: {e}', e=e))
        else:
            log.append(_t("   ℹ️  Kein DB-Passwort konfiguriert, übersprungen"))
        
        # 3. Start the models that were running before
        models = config_mgr.get_all_models()
        models_to_start = [m for m in models if m.status == "running"]
        
        if not models_to_start:
            log.append(_t("\n3️⃣  Keine Modelle zum Starten (keines hatte Status 'running')"))
        else:
            log.append(_tf('\n3️⃣  Starte {_v0} Modell(e)...', _v0=len(models_to_start)))
            
            for model in models_to_start:
                log.append(f"\n   📦 {model.name}...")
                
                replicas = max(1, getattr(model, "replicas", 1))
                if replicas <= 1:
                    already = docker_mgr.get_container_status(model.name) == "running"
                else:
                    already = sum(1 for rn in _get_replica_names(model.name, replicas) if docker_mgr.get_container_status(rn) == "running") == replicas
                if already:
                    log.append(_tf('      ℹ️  Läuft bereits'))
                    continue
                try:
                    result_msg, _, _ = start_model(model.name)
                    log.append(f"      {result_msg}")
                except Exception as e:
                    config_mgr.update_model(model.name, status="stopped")
                    log.append(f"      ❌ Exception: {e}")
        
        # 4. Start/refresh LiteLLM
        log.append("\n4️⃣  LiteLLM...")
        try:
            update_litellm_config()
            result = start_litellm()
            log.append(f"   {result}")
        except Exception as e:
            log.append(_tf('   ❌ LiteLLM-Fehler: {e}', e=e))
        
        # 5. Refresh Caddy and make sure it is running
        log.append("\n5️⃣  Caddy/HTTPS...")
        try:
            update_caddy_config()
            # Start Caddy if it is not running
            try:
                container = docker_mgr.client.containers.get("caddy-proxy")
                if container.status != "running":
                    try:
                        container.start()
                    except docker.errors.APIError:
                        # Remove the old container (e.g. wrong network) and recreate it
                        container.remove(force=True)
                        docker_mgr.start_caddy(CADDYFILE)
                log.append(_t("   ✅ Caddy läuft"))
            except docker.errors.NotFound:
                docker_mgr.start_caddy(CADDYFILE)
                log.append(_t("   ✅ Caddy gestartet"))
        except Exception as e:
            log.append(_tf('   ❌ Caddy-Fehler: {e}', e=e))
        
        if config_mgr.config.monitoring_enabled:
            log.append("\n6️⃣  Monitoring...")
            try:
                result = start_monitoring()
                for line in result.split("\n"):
                    log.append(f"   {line}")
            except Exception as e:
                log.append(_tf('   ❌ Monitoring-Fehler: {e}', e=e))
        
        log.append("\n" + "═" * 40)
        log.append(_t("✅ Wiederherstellung abgeschlossen"))
        
        return "\n".join(log), get_models_table(), refresh_status()
    
    # Delegates to the module-level helpers - there is only ONE definition.
    def _get_replica_names(name: str, replicas: int) -> List[str]:
        return get_replica_names(name, replicas)
    
    def _split_gpus_for_replicas(gpu_ids: List[int], replicas: int) -> List[List[int]]:
        return split_gpus_for_replicas(gpu_ids, replicas)
    
    def _note_watermark_start(model) -> None:
        """Records that a model is served with the active key profile.

        The detector tests text against every (model, profile) pair that was
        ever in use, so this list is what keeps old text verifiable.
        """
        if not model_watermark_active(model, config_mgr.config):
            return
        profile = active_watermark_profile(config_mgr.config)
        served = profile.setdefault("models", [])
        if model.name not in served:
            served.append(model.name)
            config_mgr.save()

    def start_model(name: str) -> Tuple[str, List[List], str]:
        """Starts a model (with replicas where configured)."""
        if not name:
            return _t("❌ Kein Modell ausgewählt"), get_models_table(), refresh_status()
        model = config_mgr.get_model(name)
        if not model:
            return _tf("❌ Modell '{name}' nicht gefunden", name=name), get_models_table(), refresh_status()
        replicas = max(1, getattr(model, "replicas", 1))
        type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, {})
        if replicas <= 1 and type_defaults.get("needs_host_port", False) and model.host_port == 0:
            auto_port = docker_mgr._find_free_host_port()
            if auto_port > 0:
                config_mgr.update_model(name, host_port=auto_port)
                model = config_mgr.get_model(name)
        if replicas <= 1:
            success, msg = docker_mgr.start_vllm_container(model)
            msg = _tl(msg)
            if success:
                config_mgr.update_model(name, status="running")
                _note_watermark_start(model)
                update_litellm_config()
                update_caddy_config()
            return f"{'✅' if success else '❌'} {msg}", get_models_table(), refresh_status()
        # The same check the consistency report performs
        layout_err = _tl(validate_replica_layout(model))
        if layout_err:
            return f"❌ {layout_err}", get_models_table(), refresh_status()
        results = []
        all_ok = True
        for i in range(replicas):
            # Replica slicing via the shared helper - exactly the shape the
            # consistency report uses for its target state.
            replica_model = build_replica_model(model, i, replicas)
            success, msg = docker_mgr.start_vllm_container(replica_model)
            msg = _tl(msg)
            results.append(f"  Replica {i}: {'✅' if success else '❌'} {msg}")
            if not success:
                all_ok = False
        if all_ok:
            config_mgr.update_model(name, status="running")
            _note_watermark_start(model)
        update_litellm_config()
        update_caddy_config()
        header = f"{'✅' if all_ok else '⚠️'} {name}: {replicas} Replicas"
        return header + "\n" + "\n".join(results), get_models_table(), refresh_status()
    
    def stop_model(name: str) -> Tuple[str, List[List], str]:
        """Stops a model (including all replicas)."""
        if not name:
            return _t("❌ Kein Modell ausgewählt"), get_models_table(), refresh_status()
        model = config_mgr.get_model(name)
        replicas = max(1, getattr(model, "replicas", 1)) if model else 1
        for rn in _get_replica_names(name, replicas):
            docker_mgr.stop_container(rn)
        config_mgr.update_model(name, status="stopped")
        update_litellm_config()
        update_caddy_config()
        return _tf('✅ {name} gestoppt', name=name) + (_tf(' ({replicas} Replicas)', replicas=replicas) if replicas > 1 else ""), get_models_table(), refresh_status()
    
    def delete_model(name: str) -> Tuple[str, List[List], str, gr.update]:
        """Deletes a model (including all replicas)."""
        if not name:
            return _t("❌ Kein Modell ausgewählt"), get_models_table(), refresh_status(), gr.update()
        model = config_mgr.get_model(name)
        replicas = max(1, getattr(model, "replicas", 1)) if model else 1
        for rn in _get_replica_names(name, replicas):
            docker_mgr.stop_container(rn)
        config_mgr.remove_model(name)
        update_litellm_config()
        update_caddy_config()
        
        return _tf("✅ Modell '{name}' gelöscht", name=name), get_models_table(), refresh_status(), gr.update(choices=get_model_choices(), value=None)
    
    def load_model_params(name: str):
        _empty = ("", "", "", "", "", MODEL_TYPES["chat"], "", 1, False,
                  "(Keine — manuell in Extra Args)", True, "", "")
        if not name:
            return _empty
        model = config_mgr.get_model(name)
        if not model:
            return _empty
        return (
            str(model.max_model_len) if model.max_model_len else "32768",
            model.extra_args or "",
            model.extra_env or "",
            model.chat_template or "",
            model.litellm_extra or "",
            MODEL_TYPES.get(model.model_type, MODEL_TYPES["chat"]),
            model.image_override or "",
            getattr(model, "replicas", 1),
            getattr(model, "open_access", False),
            _deploy_config_label(getattr(model, "deploy_config", "")),
            getattr(model, "trust_remote_code", False),
            getattr(model, "vllm_version", "") or "",
            getattr(model, "litellm_aliases", "") or "",
        )
    
    def update_model_params(name: str, max_len: str, extra_args: str, extra_env: str,
                            chat_template: str,
                            litellm_extra: str, model_type_label: str, image_override: str,
                            replicas: int = 1, open_access: bool = False, deploy_config_label: str = "", trust_remote_code: bool = False,
                            vllm_version: str = "", litellm_aliases: str = "") -> Tuple[str, List[List], str]:
        """Updates the parameters of a model and restarts it."""
        if not name:
            return _t("❌ Kein Modell ausgewählt"), get_models_table(), refresh_status()
        
        model = config_mgr.get_model(name)
        if not model:
            return _tf("❌ Modell '{name}' nicht gefunden", name=name), get_models_table(), refresh_status()
        
        # Resolve model_type from the label
        model_type = model.model_type  # Default: keep the current one
        for key, label in MODEL_TYPES.items():
            if label == model_type_label:
                model_type = key
                break
        
        # Validate the parameters
        try:
            new_max_len = int(max_len) if max_len else 32768
            if new_max_len < 1024:
                return _t("❌ Max Model Length muss mindestens 1024 sein"), get_models_table(), refresh_status()
        except ValueError:
            return _t("❌ Ungültige Max Model Length"), get_models_table(), refresh_status()
        
        # Validate the LiteLLM extra field
        litellm_extra_clean = litellm_extra.strip() if litellm_extra else ""
        if litellm_extra_clean:
            try:
                yaml.safe_load(litellm_extra_clean)
            except yaml.YAMLError as e:
                return _tf('❌ Ungültiges YAML in LiteLLM Extra: {e}', e=e), get_models_table(), refresh_status()
        
        # Validate the LiteLLM aliases (saving is rejected on violation)
        aliases_clean = litellm_aliases.strip() if litellm_aliases else ""
        alias_err = validate_litellm_aliases(aliases_clean, name, config_mgr.get_all_models())
        if alias_err:
            return _tf('❌ LiteLLM-Aliase: {_v0}', _v0=_tl(alias_err)), get_models_table(), refresh_status()
        wm_probe = ModelConfig(name=name, hf_model_id="-", gpu_ids=[], model_type=model_type,
                               extra_args=extra_args or "", litellm_extra=litellm_extra_clean,
                               litellm_aliases=aliases_clean, watermark_mode=getattr(model, "watermark_mode", "off"))
        wm_err = validate_watermark_settings(wm_probe, config_mgr.config)
        if wm_err:
            return _tf('❌ Kennzeichnung: {_v0}', _v0=_tl(wm_err)), get_models_table(), refresh_status()
        
        # Save the changes
        config_mgr.update_model(
            name,
            max_model_len=new_max_len,
            extra_args=extra_args.strip() if extra_args else "",
            extra_env=extra_env.strip() if extra_env else "",
            chat_template=chat_template.strip() if chat_template else "",
            litellm_extra=litellm_extra_clean,
            model_type=model_type,
            image_override=image_override.strip() if image_override else "",
            replicas=max(1, int(replicas) if replicas else 1),
            open_access=open_access if _is_open_access_compatible(model_type) else False,
            deploy_config=_deploy_config_key(deploy_config_label) if deploy_config_label else "",
            vllm_version=(vllm_version or "").strip(),
            litellm_aliases=aliases_clean,
        )
        
        notes = _model_save_notes(config_mgr.get_model(name))
        
        # Was the model running before?
        was_running = model.status == "running"
        
        if was_running:
            # Stop all replicas (old count)
            old_replicas = max(1, getattr(model, "replicas", 1))
            for rn in _get_replica_names(name, old_replicas):
                docker_mgr.stop_container(rn)
            
            # Start with the new parameters
            result_msg, _, _ = start_model(name)
            return _tf("✅ Modell '{name}' aktualisiert\n{result_msg}{notes}", name=name, result_msg=result_msg, notes=notes), get_models_table(), refresh_status()
        else:
            # Refresh the LiteLLM config if it is running
            update_litellm_config()
            update_caddy_config()
            return _tf("✅ Parameter für '{name}' gespeichert (Modell nicht gestartet){notes}", name=name, notes=notes), get_models_table(), refresh_status()
    
    def get_model_logs(name: str) -> str:
        """Fetches the model logs (including all replicas)."""
        if not name:
            return _t("Kein Modell ausgewählt")
        
        model = config_mgr.get_model(name)
        replicas = max(1, getattr(model, "replicas", 1)) if model else 1
        
        if replicas <= 1:
            return docker_mgr.get_container_logs(name, tail=150)
        
        # Merge the logs of all replicas
        all_logs = []
        for i in range(replicas):
            replica_name = f"{name}-{i}"
            logs = docker_mgr.get_container_logs(replica_name, tail=50)
            all_logs.append(f"═══ Replica {i} ({replica_name}) ═══\n{logs}")
        return "\n\n".join(all_logs)
    
    def get_download_status() -> str:
        """Shows the download status of all containers."""
        lines = ["═" * 60]
        lines.append("          📥 Download-Status Monitor")
        lines.append("═" * 60)
        lines.append("")
        
        # Find all vLLM containers
        try:
            containers = docker_mgr.client.containers.list(
                all=True,
                filters={"label": f"managed-by={MANAGER_LABEL}"}
            )
        except Exception as e:
            return _tf('❌ Fehler beim Abrufen der Container: {e}', e=e)
        
        vllm_containers = [c for c in containers if c.name.startswith("vllm-")]
        
        if not vllm_containers:
            lines.append(_t("ℹ️  Keine Modell-Container gefunden."))
            lines.append("")
            lines.append(_t("Fügen Sie ein Modell hinzu und starten Sie es,"))
            lines.append(_t("um den Download-Fortschritt zu sehen."))
            return "\n".join(lines)
        
        for container in vllm_containers:
            model_name = container.name.replace("vllm-", "")
            status = container.status
            
            lines.append(f"📦 {model_name}")
            lines.append(f"   Status: {status.upper()}")
            
            if status == "running" or status == "created":
                # Fetch the logs and look for download progress
                try:
                    logs = container.logs(tail=50).decode("utf-8", errors="replace")
                    
                    # Look for download indicators
                    download_info = parse_download_progress(logs)
                    
                    if download_info["downloading"]:
                        lines.append(_tf('   ⏳ Download läuft...'))
                        if download_info["current_file"]:
                            lines.append(_tf('   📄 Datei: {_v0}', _v0=download_info['current_file']))
                        if download_info["progress"]:
                            lines.append(f"   📊 Fortschritt: {download_info['progress']}")
                        if download_info["speed"]:
                            lines.append(f"   🚀 Geschwindigkeit: {download_info['speed']}")
                    elif download_info["loading_model"]:
                        lines.append(_tf('   ⏳ Modell wird geladen...'))
                        if download_info["load_progress"]:
                            lines.append(f"   📊 {download_info['load_progress']}")
                    elif download_info["ready"]:
                        lines.append(_t("   ✅ Modell bereit!"))
                    elif download_info["error"]:
                        lines.append(_tf('   ❌ Fehler: {_v0}', _v0=download_info['error'][:100]))
                    else:
                        lines.append(f"   ⏳ Initialisierung...")
                        
                except Exception as e:
                    lines.append(_tf('   ⚠️ Logs nicht verfügbar: {e}', e=e))
            
            elif status == "exited":
                # Check the exit code
                try:
                    exit_code = container.attrs.get("State", {}).get("ExitCode", "?")
                    lines.append(_tf('   ⚠️ Container beendet (Exit Code: {exit_code})', exit_code=exit_code))
                    
                    # Most recent errors from the logs
                    logs = container.logs(tail=10).decode("utf-8", errors="replace")
                    error_lines = [l for l in logs.split("\n") if "error" in l.lower() or "exception" in l.lower()]
                    if error_lines:
                        lines.append(_tf('   ❌ Letzter Fehler: {_v0}', _v0=error_lines[-1][:80]))
                except:
                    pass
            
            lines.append("")
        
        lines.append("─" * 60)
        lines.append(_t("💡 Tipp: Klicken Sie auf 'Aktualisieren' für den neuesten Status"))
        
        return "\n".join(lines)
    
    def parse_download_progress(logs: str) -> dict:
        """Extracts the download progress from the container logs."""
        result = {
            "downloading": False,
            "current_file": None,
            "progress": None,
            "speed": None,
            "loading_model": False,
            "load_progress": None,
            "ready": False,
            "error": None
        }
        
        lines = logs.split("\n")
        
        for line in reversed(lines):  # newest first
            line_lower = line.lower()
            
            # Detect errors
            if "error" in line_lower or "exception" in line_lower or "failed" in line_lower:
                if not result["error"]:
                    result["error"] = line.strip()
            
            # Server ready
            if "uvicorn running" in line_lower or "application startup complete" in line_lower:
                result["ready"] = True
                return result
            
            # Model is loading
            if "loading model" in line_lower or "loading weights" in line_lower:
                result["loading_model"] = True
            
            # vLLM-specific loading messages
            if "loading safetensors" in line_lower or "loaded weights" in line_lower:
                result["loading_model"] = True
                result["load_progress"] = line.strip()[-80:]
            
            # HuggingFace download progress (various formats)
            # Format: "Downloading model.safetensors: 45%|...| 45.2G/100G [12:34<56:78, 1.23GB/s]"
            if "downloading" in line_lower and ("%" in line or "mb" in line_lower or "gb" in line_lower):
                result["downloading"] = True
                
                # Extract the file name
                if "downloading" in line_lower:
                    parts = line.split(":")
                    if len(parts) > 0:
                        filename = parts[0].replace("Downloading", "").strip()
                        if filename:
                            result["current_file"] = filename[:50]
                
                # Extract the percentage
                import re
                percent_match = re.search(r'(\d+(?:\.\d+)?)\s*%', line)
                if percent_match:
                    result["progress"] = f"{percent_match.group(1)}%"
                
                # Extract the speed
                speed_match = re.search(r'(\d+(?:\.\d+)?\s*[GMK]?B/s)', line)
                if speed_match:
                    result["speed"] = speed_match.group(1)
                
                # Extract the size
                size_match = re.search(r'(\d+(?:\.\d+)?[GMK]?)\s*/\s*(\d+(?:\.\d+)?[GMK]?)', line)
                if size_match and not result["progress"]:
                    result["progress"] = f"{size_match.group(1)} / {size_match.group(2)}"
                
                return result
            
            # Alternative: "Fetching X files"
            if "fetching" in line_lower and "files" in line_lower:
                result["downloading"] = True
                result["current_file"] = line.strip()[-60:]
                return result
        
        return result
    
    def update_litellm_config() -> None:
        """Refreshes the LiteLLM configuration."""
        models = config_mgr.get_all_models()
        write_watermark_runtime_files(models, config_mgr.config)
        config_content = generate_litellm_config(
            models, config_mgr.config.litellm_api_key, app_config=config_mgr.config
        )
        
        LITELLM_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        with open(LITELLM_CONFIG, "w") as f:
            f.write(config_content)
    
    def update_caddy_config() -> None:
        """
        Refreshes the Caddyfile with direct routes for audio/realtime models.
        Called on every model start/stop, provided HTTPS is configured.
        """
        if not config_mgr.config.https_hostname:
            return  # No HTTPS configured
        
        # Parse the admin IPs
        admin_ip_list = None
        if config_mgr.config.https_admin_ips:
            admin_ip_list = [ip.strip() for ip in config_mgr.config.https_admin_ips.split(",") if ip.strip()]
        
        # ACME CA: from the config, or migrated from an existing Caddyfile
        acme_ca = config_mgr.config.acme_ca
        if not acme_ca and CADDYFILE.exists():
            try:
                content = CADDYFILE.read_text()
                acme_match = re.search(r'acme_ca\s+(\S+)', content)
                if acme_match:
                    acme_ca = acme_match.group(1)
                    config_mgr.config.acme_ca = acme_ca
                    config_mgr.save()
                    print(f"   ℹ️  ACME CA aus Caddyfile migriert: {acme_ca}")
            except Exception:
                pass
        
        models = config_mgr.get_all_models()
        caddyfile_content = generate_caddyfile(
            config_mgr.config.https_hostname,
            config_mgr.config.https_email,
            admin_ip_list,
            acme_ca=acme_ca,
            models=models,
            api_key=config_mgr.config.litellm_api_key,
            direct_route_keys=config_mgr.config.direct_route_keys,
            monitoring_enabled=config_mgr.config.monitoring_enabled,
            alias_hostnames=config_mgr.config.alias_hostnames,
            watermark=caddy_watermark_settings(config_mgr.config),
        )
        
        CADDYFILE.parent.mkdir(parents=True, exist_ok=True)
        # Written in place (single-file bind mount). The file contains the
        # master key and the route keys; Caddy runs as root in its container
        # and can still read it.
        with open(CADDYFILE, "w") as f:
            f.write(caddyfile_content)
        os.chmod(CADDYFILE, 0o600)
        
        # Reload Caddy (if the container is running)
        try:
            container = docker_mgr.client.containers.get("caddy-proxy")
            if container.status == "running":
                result = container.exec_run("caddy reload --config /etc/caddy/Caddyfile")
                if result.exit_code != 0:
                    # Reload failed - restart the container
                    print(f"⚠️  Caddy-Reload fehlgeschlagen (exit {result.exit_code}), starte Container neu...")
                    print(f"   Stderr: {result.output.decode('utf-8', errors='replace')[:200]}")
                    container.restart(timeout=10)
                else:
                    print("   ✅ Caddy-Config neu geladen")
            else:
                # Container exists but is not running - remove it and start again
                try:
                    container.remove(force=True)
                except Exception:
                    pass
                docker_mgr.start_caddy(CADDYFILE)
                print("   ✅ Caddy neu gestartet")
        except docker.errors.NotFound:
            # Caddy does not exist - start it if HTTPS is configured
            if config_mgr.config.https_hostname:
                docker_mgr.start_caddy(CADDYFILE)
                print("   ✅ Caddy gestartet")
        except Exception as e:
            print(f"⚠️  Caddy-Reload Fehler: {e}")
        update_prometheus_config()
    
    def update_prometheus_config() -> None:
        if not config_mgr.config.monitoring_enabled:
            return
        models = config_mgr.get_all_models()
        litellm_running = False
        try:
            c = docker_mgr.client.containers.get("litellm-proxy")
            litellm_running = c.status == "running"
        except docker.errors.NotFound:
            pass
        # Determine the gateway IP of llm-network (for the DCGM exporter on the host network)
        gpu_target = "host.docker.internal:9400"
        try:
            network = docker_mgr.client.networks.get("llm-network")
            ipam = network.attrs.get("IPAM", {}).get("Config", [])
            if ipam and ipam[0].get("Gateway"):
                gpu_target = f"{ipam[0]['Gateway']}:9400"
        except Exception:
            pass
        content = generate_prometheus_config(models, scrape_litellm=litellm_running, gpu_exporter_target=gpu_target)
        prom_path = Path(CONFIG_DIR) / "prometheus.yml"
        prom_path.parent.mkdir(parents=True, exist_ok=True)
        with open(prom_path, "w") as f:
            f.write(content)
        try:
            container = docker_mgr.client.containers.get("prometheus")
            if container.status == "running":
                ip = container.attrs["NetworkSettings"]["Networks"].get("llm-network", {}).get("IPAddress", "")
                if ip:
                    import urllib.request
                    req = urllib.request.Request(f"http://{ip}:9090/-/reload", method="POST")
                    urllib.request.urlopen(req, timeout=5)
        except Exception:
            pass
    
    def start_litellm() -> str:
        """Starts LiteLLM."""
        update_litellm_config()
        success, msg = docker_mgr.start_litellm(
            LITELLM_CONFIG, 
            config_mgr.config.litellm_api_key,
            config_mgr.config.http_direct_access,
            config_mgr.config.db_password
        )
        return _tf('{_v0} {msg}', _v0='✅' if success else '❌', msg=_tl(msg))
    
    def toggle_http_direct(enabled: bool) -> str:
        """Enables or disables direct HTTP access."""
        config_mgr.config.http_direct_access = enabled
        config_mgr.save()
        
        # Restart LiteLLM if it is active
        try:
            container = docker_mgr.client.containers.get("litellm-proxy")
            if container.status == "running":
                docker_mgr.stop_litellm()
                return start_litellm()  # Restart with the new port settings
        except docker.errors.NotFound:
            pass
        
        status = _t("aktiviert") if enabled else _t("deaktiviert")
        return _tf('✅ HTTP-Direktzugriff {status}', status=status)
    
    def stop_litellm() -> str:
        """Stops LiteLLM."""
        success, msg = docker_mgr.stop_litellm()
        return _tf('{_v0} {msg}', _v0='✅' if success else '❌', msg=_tl(msg))
    
    # ==========================================================================
    # API key management
    # ==========================================================================
    
    # --- Direct-route keys (config.json, Caddy) ---
    
    def get_direct_keys_table(reveal_secrets: bool = False) -> List[List]:
        """Returns the direct-route keys as a table."""
        rows = []
        for dk in config_mgr.config.direct_route_keys or []:
            key = dk.get("key", "")
            key_masked = _mask_token_mid(key, reveal=reveal_secrets)
            created = dk.get("created_at", "")[:10]
            rows.append([dk.get("name", ""), key_masked, created])
        return rows
    
    def add_direct_key(name: str) -> Tuple[str, List[List], str]:
        """Creates a new direct-route key."""
        if not name or not name.strip():
            return _t("❌ Name ist erforderlich"), get_direct_keys_table(), ""
        
        name = name.strip()
        for dk in config_mgr.config.direct_route_keys or []:
            if dk.get("name") == name:
                return _tf("❌ Key '{name}' existiert bereits", name=name), get_direct_keys_table(), ""
        
        new_key = f"sk-dir-{secrets.token_hex(20)}"
        entry = {
            "name": name,
            "key": new_key,
            "created_at": datetime.now().isoformat(),
        }
        
        if config_mgr.config.direct_route_keys is None:
            config_mgr.config.direct_route_keys = []
        config_mgr.config.direct_route_keys.append(entry)
        config_mgr.save()
        
        # Reload Caddy so the new key is accepted
        try:
            update_caddy_config()
        except Exception:
            pass
        
        return _tf("✅ Direkt-Key erstellt für '{name}'", name=name), get_direct_keys_table(), new_key
    
    def delete_direct_key(name: str) -> Tuple[str, List[List]]:
        """Deletes a direct-route key."""
        if not name or not name.strip():
            return _t("❌ Kein Key ausgewählt"), get_direct_keys_table()
        
        name = name.strip()
        before = len(config_mgr.config.direct_route_keys or [])
        config_mgr.config.direct_route_keys = [
            dk for dk in (config_mgr.config.direct_route_keys or []) if dk.get("name") != name
        ]
        
        if len(config_mgr.config.direct_route_keys) == before:
            return _tf("❌ Key '{name}' nicht gefunden", name=name), get_direct_keys_table()
        
        config_mgr.save()
        try:
            update_caddy_config()
        except Exception:
            pass
        
        return _tf("✅ Direkt-Key '{name}' gelöscht", name=name), get_direct_keys_table()
    
    def get_direct_key_choices() -> List[str]:
        return [dk.get("name", "") for dk in config_mgr.config.direct_route_keys or []]
    
    # --- Virtual keys (LiteLLM API, PostgreSQL) ---
    
    def _get_litellm_url() -> str:
        """Determines the reachable LiteLLM URL (container IP or localhost)."""
        # Option 1: direct HTTP access (port 4000 mapped on the host)
        if config_mgr.config.http_direct_access:
            return "http://127.0.0.1:4000"
        
        # Option 2: container IP from the Docker network
        try:
            container = docker_mgr.client.containers.get("litellm-proxy")
            networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
            for net_name, net_info in networks.items():
                ip = net_info.get("IPAddress")
                if ip:
                    return f"http://{ip}:4000"
        except Exception:
            pass
        
        # Fallback
        return "http://127.0.0.1:4000"
    
    def _litellm_api(method: str, endpoint: str, json_data: dict = None) -> dict:
        """Calls the LiteLLM management API."""
        import requests as req
        url = f"{_get_litellm_url()}{endpoint}"
        headers = {"Authorization": f"Bearer {config_mgr.config.litellm_api_key}"}
        try:
            if method == "GET":
                r = req.get(url, headers=headers, timeout=10)
            else:
                r = req.post(url, headers=headers, json=json_data or {}, timeout=10)
            if r.status_code >= 400:
                # Read the detail out of the response body
                try:
                    detail = r.json()
                except Exception:
                    detail = r.text[:200]
                return {"error": f"{r.status_code}: {detail}"}
            return r.json()
        except Exception as e:
            return {"error": str(e)}
    
    def get_virtual_keys_table(reveal_secrets: bool = False) -> List[List]:
        """Lists the virtual keys via the LiteLLM API.

        Note: after creation LiteLLM only returns tokens as a hash, never in
        clear text. reveal_secrets therefore shows the full hash, not the
        original clear-text token (which is by design not retrievable).
        """
        try:
            container = docker_mgr.client.containers.get("litellm-proxy")
            if container.status != "running":
                return [["—", _t("LiteLLM nicht gestartet"), "", "", ""]]
        except docker.errors.NotFound:
            return [["—", _t("LiteLLM nicht gestartet"), "", "", ""]]
        
        result = _litellm_api("GET", "/key/list?return_full_object=true")
        if "error" in result:
            err_short = str(result["error"])[:80]
            return [["—", _tf('API-Fehler: {err_short}', err_short=err_short), "", "", ""]]
        
        rows = []
        keys = result.get("keys", []) if isinstance(result, dict) else []
        
        for k in keys:
            if isinstance(k, str):
                rows.append(["?", k if reveal_secrets else f"{k[:16]}...", "—", "—", "—"])
                continue
            if not isinstance(k, dict):
                continue
            
            alias = k.get("key_alias") or k.get("key_name") or "—"
            token = k.get("token", "")
            token_masked = _mask_token_mid(token, reveal=reveal_secrets)
            rpm = k.get("rpm_limit") or "—"
            models = ", ".join(k.get("models", [])) if k.get("models") else _t("Alle")
            spend = f"${k.get('spend', 0):.4f}" if k.get("spend") is not None else "—"
            rows.append([alias, token_masked, str(rpm), models, spend])
        
        if not rows:
            rows.append(["—", _t("Keine Virtual Keys"), "", "", ""])
        return rows
    
    def _ensure_db_ready() -> str:
        """Makes sure PostgreSQL and the LiteLLM database are ready. Returns an error message, or ''."""
        if not config_mgr.config.db_password:
            # First use: generate the DB password, restart LiteLLM with the DB image
            config_mgr.config.db_password = secrets.token_hex(16)
            config_mgr.save()
            
            # Check whether the -database image is present, otherwise pull it
            db_image = docker_mgr.get_litellm_image()
            try:
                docker_mgr.client.images.get(db_image)
            except docker.errors.ImageNotFound:
                try:
                    print(f"📦 Pulling {db_image}...")
                    docker_mgr.client.images.pull(*db_image.rsplit(":", 1))
                except Exception as e:
                    config_mgr.config.db_password = ""  # Rollback
                    config_mgr.save()
                    return _tf('Image {db_image} nicht verfügbar: {e}. Bitte manuell pullen: docker pull {db_image}', db_image=db_image, e=e)
            
            # Check the PostgreSQL image as well
            try:
                docker_mgr.client.images.get("postgres:16-alpine")
            except docker.errors.ImageNotFound:
                try:
                    docker_mgr.client.images.pull("postgres", "16-alpine")
                except Exception as e:
                    config_mgr.config.db_password = ""
                    config_mgr.save()
                    return _tf('PostgreSQL-Image nicht verfügbar: {e}. Bitte: docker pull postgres:16-alpine', e=e)
            
            # Safe LiteLLM restart (PostgreSQL and Caddy are NOT touched)
            update_litellm_config()
            success, msg = docker_mgr.safe_restart_litellm(
                LITELLM_CONFIG,
                config_mgr.config.litellm_api_key,
                config_mgr.config.http_direct_access,
                config_mgr.config.db_password
            )
            if not success:
                return _tf('LiteLLM-Start fehlgeschlagen: {msg}', msg=msg)
            
            # Wait until LiteLLM is ready (the DB migration takes a while)
            import time
            for _ in range(30):
                time.sleep(2)
                try:
                    result = _litellm_api("GET", "/health")
                    if "error" not in result:
                        return _t("")
                except Exception:
                    pass
            return _t("LiteLLM antwortet nicht nach 60s. Bitte Logs prüfen: docker logs litellm-proxy")
        
        return _t("")
    
    def add_virtual_key(name: str, rpm_limit: str, allowed_models: str) -> Tuple[str, List[List], str]:
        """Creates a virtual key via the LiteLLM API."""
        if not name or not name.strip():
            return _t("❌ Name ist erforderlich"), get_virtual_keys_table(), ""
        
        # Make sure PostgreSQL and the LiteLLM database are up
        err = _ensure_db_ready()
        if err:
            return f"❌ {err}", get_virtual_keys_table(), ""
        
        payload = {"key_alias": name.strip()}
        
        if rpm_limit and rpm_limit.strip():
            try:
                payload["rpm_limit"] = int(rpm_limit.strip())
            except ValueError:
                return _t("❌ RPM-Limit muss eine Zahl sein"), get_virtual_keys_table(), ""
        
        if allowed_models and allowed_models.strip():
            payload["models"] = [m.strip() for m in allowed_models.split(",") if m.strip()]
        
        result = _litellm_api("POST", "/key/generate", payload)
        if "error" in result:
            return f"❌ {result['error']}", get_virtual_keys_table(), ""
        
        new_key = result.get("key", "")
        return _tf("✅ Virtual Key erstellt für '{name}'", name=name), get_virtual_keys_table(), new_key
    
    def _get_virtual_key_map() -> Dict[str, str]:
        """Returns a dict {display_name: token_hash} for all virtual keys."""
        result = _litellm_api("GET", "/key/list?return_full_object=true")
        if "error" in result:
            return {}
        
        key_map = {}
        for k in result.get("keys", []):
            if not isinstance(k, dict):
                continue
            alias = k.get("key_alias") or k.get("key_name") or "unbenannt"
            token = k.get("token", "")
            display = f"{alias} ({token[:12]}...)" if token else alias
            key_map[display] = token
        return key_map
    
    def get_virtual_key_choices() -> List[str]:
        """Returns the display names of the virtual keys for a dropdown."""
        return list(_get_virtual_key_map().keys())
    
    def delete_virtual_key(selected: str) -> Tuple[str, List[List]]:
        """Deletes a virtual key via the LiteLLM API."""
        if not selected or not selected.strip():
            return _t("❌ Kein Key ausgewählt"), get_virtual_keys_table()
        
        # Determine the token hash from the selection
        key_map = _get_virtual_key_map()
        token = key_map.get(selected.strip())
        
        if not token:
            return _tf("❌ Key '{selected}' nicht gefunden", selected=selected), get_virtual_keys_table()
        
        result = _litellm_api("POST", "/key/delete", {"keys": [token]})
        if "error" in result:
            return f"❌ {result['error']}", get_virtual_keys_table()
        
        return _t("✅ Virtual Key gelöscht"), get_virtual_keys_table()
    
    # --- Compatibility: api_keys in config.json -> migration helper ---
    
    def get_api_keys_table() -> List[List]:
        """Compatibility wrapper."""
        return get_virtual_keys_table()
    
    def _reload_litellm_if_running() -> None:
        """Refreshes the LiteLLM config and reloads it if LiteLLM is running."""
        update_litellm_config()
        try:
            container = docker_mgr.client.containers.get("litellm-proxy")
            if container.status == "running":
                container.restart(timeout=10)
        except docker.errors.NotFound:
            pass
    
    def setup_https(hostname: str, email: str, admin_ips: str = "") -> str:
        """Sets up HTTPS with optional IP restriction for the admin area."""
        if not hostname or not email:
            return _t("❌ Hostname und E-Mail sind erforderlich")
        
        hostname = hostname.strip().lower()
        email = email.strip().lower()
        admin_ips = admin_ips.strip() if admin_ips else ""
        
        # Strict validation, to prevent Caddyfile injection
        # Hostname: alphanumerics, dots and hyphens only
        if not re.match(r'^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$', hostname):
            return _t("❌ Ungültiger Hostname (nur Buchstaben, Zahlen, Bindestriche und Punkte erlaubt)")
        
        if len(hostname) > 253:
            return _t("❌ Hostname zu lang (max 253 Zeichen)")
        
        # E-mail: strict validation
        if not re.match(r'^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$', email):
            return _t("❌ Ungültige E-Mail-Adresse")
        
        if len(email) > 254:
            return _t("❌ E-Mail-Adresse zu lang")
        
        # Validate and parse the admin IPs
        admin_ip_list = None
        if admin_ips:
            admin_ip_list = []
            for ip in admin_ips.replace(",", " ").split():
                ip = ip.strip()
                if not ip:
                    continue
                # Validate IPv4 or CIDR
                if not re.match(r'^(\d{1,3}\.){3}\d{1,3}(/\d{1,2})?$', ip):
                    return _tf('❌ Ungültige IP-Adresse: {ip}', ip=ip)
                admin_ip_list.append(ip)
            
            if not admin_ip_list:
                admin_ip_list = None
        
        # Save the config
        config_mgr.config.https_hostname = hostname
        config_mgr.config.https_email = email
        config_mgr.config.https_admin_ips = admin_ips
        config_mgr.save()
        
        # Generate the Caddyfile
        caddyfile_content = generate_caddyfile(
            hostname, email, admin_ip_list, 
            acme_ca=config_mgr.config.acme_ca,
            models=config_mgr.get_all_models(),
            api_key=config_mgr.config.litellm_api_key,
            direct_route_keys=config_mgr.config.direct_route_keys,
            monitoring_enabled=config_mgr.config.monitoring_enabled,
            alias_hostnames=config_mgr.config.alias_hostnames,
            watermark=caddy_watermark_settings(config_mgr.config),
        )
        CADDYFILE.parent.mkdir(parents=True, exist_ok=True)
        # Written in place (single-file bind mount). The file contains the
        # master key and the route keys; Caddy runs as root in its container
        # and can still read it.
        with open(CADDYFILE, "w") as f:
            f.write(caddyfile_content)
        os.chmod(CADDYFILE, 0o600)
        
        # Start/reload Caddy
        success, msg = docker_mgr.start_caddy(CADDYFILE)
        
        if success:
            if admin_ip_list:
                ip_info = _tf('\n\n🔒 Admin-Zugriff beschränkt auf: {_v0}', _v0=', '.join(admin_ip_list))
            else:
                ip_info = _t("\n\n🔒 Admin-UI nur per SSH-Tunnel erreichbar (localhost:4000)")
            return _tf("✅ HTTPS eingerichtet für https://{hostname}\n\nZertifikat wird automatisch bezogen (Let's Encrypt oder Custom ACME).{ip_info}", hostname=hostname, ip_info=ip_info)
        return _tf('❌ {msg}', msg=msg)
    
    def stop_https() -> str:
        """Stops HTTPS."""
        success, msg = docker_mgr.stop_caddy()
        return _tf('{_v0} {msg}', _v0='✅' if success else '❌', msg=_tl(msg))
    
    def reload_caddy() -> str:
        """Reloads the Caddy configuration (refreshes the DNS cache and routing)."""
        try:
            container = docker_mgr.client.containers.get("caddy-proxy")
            if container.status != "running":
                return _t("❌ Caddy läuft nicht")
            result = container.exec_run(["caddy", "reload", "--config", "/etc/caddy/Caddyfile"])
            if result.exit_code == 0:
                return _t("✅ Caddy-Config neu geladen (DNS-Cache aktualisiert)")
            return _tf('❌ Caddy-Reload fehlgeschlagen: {_v0}', _v0=result.output.decode('utf-8', errors='replace')[:200])
        except docker.errors.NotFound:
            return _t("❌ Caddy-Container nicht gefunden")
        except Exception as e:
            return _tf('❌ Fehler: {_v0}', _v0=str(e)[:100])
    
    def start_monitoring() -> str:
        results = []
        config_dir = str(Path(CONFIG_DIR))
        if not config_mgr.config.grafana_password:
            config_mgr.config.grafana_password = secrets.token_hex(16)
        config_mgr.config.monitoring_enabled = True
        config_mgr.save()
        create_grafana_provisioning(config_dir)
        update_prometheus_config()
        docker_mgr._ensure_network()
        # DCGM exporter (host network, connects to the host DCGM)
        try:
            try: docker_mgr.client.containers.get("nvidia-gpu-exporter").remove(force=True)
            except docker.errors.NotFound: pass
            docker_mgr.client.containers.run("nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-distroless",
                name="nvidia-gpu-exporter", network="host", detach=True,
                restart_policy={"Name": "unless-stopped"},
                device_requests=[docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]])],
                command=["-r", "localhost:5555"],
                labels={"managed-by": MANAGER_LABEL})
            results.append("✅ nvidia-gpu-exporter (DCGM)")
        except Exception as e:
            results.append(f"❌ nvidia-gpu-exporter: {str(e)[:80]}")
        # Prometheus
        try:
            try: docker_mgr.client.containers.get("prometheus").remove(force=True)
            except docker.errors.NotFound: pass
            prom_config = os.path.join(config_dir, "prometheus.yml")
            ret = f"{config_mgr.config.monitoring_retention_days}d"
            docker_mgr.client.containers.run(f"prom/prometheus:{config_mgr.config.prometheus_version}",
                name="prometheus", network="llm-network", detach=True,
                restart_policy={"Name": "unless-stopped"},
                command=[f"--config.file=/etc/prometheus/prometheus.yml", f"--storage.tsdb.retention.time={ret}", "--web.enable-lifecycle"],
                volumes={"prometheus-data": {"bind": "/prometheus", "mode": "rw"}, prom_config: {"bind": "/etc/prometheus/prometheus.yml", "mode": "ro"}},
                extra_hosts={"host.docker.internal": "host-gateway"},
                labels={"managed-by": MANAGER_LABEL})
            results.append(f"✅ Prometheus (Retention: {ret})")
        except Exception as e:
            results.append(f"❌ Prometheus: {str(e)[:80]}")
        # Grafana
        try:
            try: docker_mgr.client.containers.get("grafana").remove(force=True)
            except docker.errors.NotFound: pass
            prov_dir = os.path.join(config_dir, "grafana", "provisioning")
            root_url = f"https://{config_mgr.config.https_hostname}/grafana/" if config_mgr.config.https_hostname else "http://localhost:3000/"
            docker_mgr.client.containers.run(f"grafana/grafana:{config_mgr.config.grafana_version}",
                name="grafana", network="llm-network", detach=True,
                restart_policy={"Name": "unless-stopped"},
                ports={"3000/tcp": ("127.0.0.1", 3000)},
                environment={"GF_SERVER_ROOT_URL": root_url, "GF_SERVER_SERVE_FROM_SUB_PATH": "true",
                    "GF_SECURITY_ADMIN_PASSWORD": config_mgr.config.grafana_password,
                    "GF_AUTH_ANONYMOUS_ENABLED": "false", "GF_USERS_ALLOW_SIGN_UP": "false"},
                volumes={"grafana-data": {"bind": "/var/lib/grafana", "mode": "rw"}, prov_dir: {"bind": "/etc/grafana/provisioning", "mode": "ro"}},
                labels={"managed-by": MANAGER_LABEL})
            # Sync the password (GF_SECURITY_ADMIN_PASSWORD only takes effect on the very first start)
            import time as _time
            for _ in range(10):
                _time.sleep(2)
                try:
                    container = docker_mgr.client.containers.get("grafana")
                    if container.status == "running":
                        exit_code, output = container.exec_run(
                            ["grafana", "cli", "admin", "reset-admin-password", config_mgr.config.grafana_password])
                        if exit_code == 0:
                            break
                except Exception:
                    pass
            results.append("✅ Grafana")
        except Exception as e:
            results.append(f"❌ Grafana: {str(e)[:80]}")
        update_caddy_config()
        return "\n".join(results)
    
    def stop_monitoring() -> str:
        results = []
        config_mgr.config.monitoring_enabled = False
        config_mgr.save()
        for name in ["grafana", "prometheus", "nvidia-gpu-exporter"]:
            try:
                container = docker_mgr.client.containers.get(name)
                container.stop(timeout=10)
                container.remove()
                results.append(_tf('✅ {name} gestoppt', name=name))
            except docker.errors.NotFound:
                results.append(_tf('ℹ️ {name} war nicht aktiv', name=name))
            except Exception as e:
                results.append(f"❌ {name}: {str(e)[:60]}")
        update_caddy_config()
        return "\n".join(results)
    
    def get_monitoring_status(reveal_secrets: bool = False) -> str:
        lines = []
        for name in ["prometheus", "grafana", "nvidia-gpu-exporter"]:
            try:
                c = docker_mgr.client.containers.get(name)
                lines.append(f"{'🟢' if c.status == 'running' else '🔴'} {name}: {c.status}")
            except docker.errors.NotFound:
                lines.append(_tf('⚫ {name}: nicht vorhanden', name=name))
        if config_mgr.config.monitoring_enabled:
            running = [m for m in config_mgr.get_all_models() if m.status == "running"]
            lines.append(_tf('\n📊 Scrape-Targets: {_v0} Modelle', _v0=len(running)))
        if config_mgr.config.https_hostname and config_mgr.config.https_admin_ips:
            lines.append(f"\n🔗 Grafana: https://{config_mgr.config.https_hostname}/grafana/")
        else:
            lines.append(_t("\n🔗 Grafana: http://localhost:3000 (SSH-Tunnel)"))
        lines.append(f"👤 Login: admin / {_mask_secret(config_mgr.config.grafana_password, reveal=reveal_secrets) or _t('(nicht gesetzt)')}")
        lines.append(_tf('📅 Retention: {_v0} Tage', _v0=config_mgr.config.monitoring_retention_days))
        return "\n".join(lines)
    
    def predownload_model(model_id: str) -> str:
        if not model_id or not model_id.strip():
            return _t("❌ Bitte HuggingFace Model ID eingeben")
        model_id = model_id.strip()
        hf_token = config_mgr.config.hf_token or os.environ.get("HF_TOKEN", "")
        # Determine the image via the central resolution rather than composing
        # the tag inline: with an empty global version that yields the invalid
        # tag "vllm/vllm-openai:". If the model is already configured its
        # per-model version applies; a plain download needs only the base image.
        vllm_image = docker_mgr.get_vllm_image()
        for _cfg_model in config_mgr.get_all_models():
            if (_cfg_model.hf_model_id or "").strip() == model_id:
                try:
                    vllm_image = docker_mgr.resolve_model_image(_cfg_model).base_image
                except Exception:
                    pass
                break
        safe_name = re.sub(r'[^a-zA-Z0-9_-]', '-', model_id.lower())[:40]
        dl_container = f"hf-download-{safe_name}"
        try:
            old = docker_mgr.client.containers.get(dl_container)
            old.remove(force=True)
        except docker.errors.NotFound:
            pass
        try:
            env = {}
            if hf_token:
                env["HF_TOKEN"] = hf_token
            docker_mgr.client.containers.run(vllm_image, entrypoint=["hf"], command=["download", model_id],
                name=dl_container, detach=True, environment=env,
                volumes={str(cache_mgr.cache_dir): {"bind": "/root/.cache/huggingface", "mode": "rw"}},
                labels={"managed-by": MANAGER_LABEL})
            return _tf('✅ Download gestartet: {model_id}\n📦 Container: {dl_container}', model_id=model_id, dl_container=dl_container)
        except Exception as e:
            return _tf('❌ Fehler: {_v0}', _v0=str(e)[:200])
    
    def predownload_progress(model_id: str) -> str:
        if not model_id or not model_id.strip():
            return _t("❌ Bitte Model ID eingeben")
        model_id = model_id.strip()
        cache_name = f"models--{model_id.replace('/', '--')}"
        cache_path = Path(cache_mgr.cache_dir) / "hub" / cache_name
        if not cache_path.exists():
            return _tf("❌ Kein Cache für '{model_id}' gefunden", model_id=model_id)
        try:
            result = subprocess.run(["du", "-sh", str(cache_path)], capture_output=True, text=True, timeout=10)
            size = result.stdout.split()[0] if result.stdout else "?"
        except Exception:
            size = "?"
        safe_name = re.sub(r'[^a-zA-Z0-9_-]', '-', model_id.lower())[:40]
        dl_container = f"hf-download-{safe_name}"
        status = _t("nicht vorhanden")
        try:
            c = docker_mgr.client.containers.get(dl_container)
            status = c.status
        except docker.errors.NotFound:
            pass
        if status == "running":
            return _tf('📥 Download läuft...\n📦 Aktuelle Größe: {size}\n🐳 Container: {dl_container}', size=size, dl_container=dl_container)
        elif status == "exited":
            return _tf('✅ Download abgeschlossen\n📦 Größe: {size}', size=size)
        else:
            return _tf('📦 Cache-Größe: {size}\n🐳 Container: {status}', size=size, status=status)
    
    def disable_all_open_access() -> str:
        count = 0
        for model in config_mgr.get_all_models():
            if getattr(model, "open_access", False):
                config_mgr.update_model(model.name, open_access=False)
                count += 1
        if count == 0:
            return _t("ℹ️ Keine Open-Access-Routen aktiv")
        config_mgr.save()
        update_caddy_config()
        return _tf('✅ {count} Open-Access-Route(n) deaktiviert', count=count)
    
    def add_alias_hostname(hostname: str, model_name: str, rpm_limit: int = 0) -> str:
        """Adds an alias hostname.

        Every model type is routed through LiteLLM with a virtual key that is
        restricted to the one model, so spend tracking and RPM limits work.
        """
        if not hostname or not hostname.strip():
            return _t("❌ Hostname ist erforderlich")
        if not model_name or not model_name.strip():
            return _t("❌ Modellname ist erforderlich")
        hostname = hostname.strip().lower()
        model_name = model_name.strip()

        # The hostname becomes a site address in the Caddyfile
        if not is_valid_hostname(hostname):
            return _t("❌ Ungültiger Hostname (nur Buchstaben, Zahlen, Bindestriche und Punkte erlaubt)")
        if hostname == (config_mgr.config.https_hostname or "").strip().lower():
            return _t("❌ Der Alias darf nicht der Haupt-Hostname sein")
        
        # Check whether the model exists
        model = config_mgr.get_model(model_name)
        if not model:
            return _tf("❌ Modell '{model_name}' nicht gefunden", model_name=model_name)
        if not MODEL_TYPE_DEFAULTS.get(model.model_type, {}).get("litellm_routing", True):
            return _tf("❌ Modell '{model_name}' läuft über eine Direkt-Route (/models/{model_name}/v1) und kann keinen Alias-Hostnamen bekommen", model_name=model_name)
        
        # Check whether the alias already exists
        for alias in config_mgr.config.alias_hostnames:
            if alias.get("hostname") == hostname:
                return _tf("❌ Alias '{hostname}' existiert bereits", hostname=hostname)
        
        virtual_key = ""
        # Create a virtual key via LiteLLM that is restricted to this model
        try:
            key_alias = f"alias-{hostname.split('.')[0]}"
            payload = {
                "key_alias": key_alias,
                "models": [model_name],
                "metadata": {"alias_hostname": hostname, "purpose": "open-access-alias"},
            }
            if rpm_limit and int(rpm_limit) > 0:
                payload["rpm_limit"] = int(rpm_limit)

            result = _litellm_api("POST", "/key/generate", payload)

            # On a key_alias conflict: append a suffix
            if "error" in result and "already exists" in str(result.get("error", "")):
                import secrets
                payload["key_alias"] = f"{key_alias}-{secrets.token_hex(3)}"
                result = _litellm_api("POST", "/key/generate", payload)

            if "key" not in result:
                error_detail = result.get("error", str(result))
                return _tf("❌ Virtual Key konnte nicht erstellt werden:\n{_v0}\n\nIst LiteLLM mit PostgreSQL gestartet? Ist '{model_name}' in LiteLLM registriert?", _v0=str(error_detail)[:200], model_name=model_name)

            virtual_key = result["key"]
        except Exception as e:
            return _tf('❌ LiteLLM API Fehler: {_v0}\nIst LiteLLM mit PostgreSQL gestartet?', _v0=str(e)[:100])
        
        # Save the alias
        config_mgr.config.alias_hostnames.append({
            "hostname": hostname,
            "model": model_name,
            "virtual_key": virtual_key,
            "rpm_limit": int(rpm_limit) if rpm_limit else 0,
        })
        config_mgr.save()
        
        # Refresh Caddy
        update_caddy_config()
        
        return _tf("✅ Alias '{hostname}' → Modell '{model_name}' eingerichtet\n🔑 Virtual Key: {_v0}...\n\nDNS: CNAME {hostname} → {_v1}", hostname=hostname, model_name=model_name, _v0=virtual_key[:20], _v1=config_mgr.config.https_hostname or 'Server-IP')
    
    def remove_alias_hostname(hostname: str) -> str:
        """Removes an alias hostname and deletes the virtual key."""
        if not hostname or not hostname.strip():
            return _t("❌ Kein Alias ausgewählt")
        hostname = hostname.strip()
        
        alias_entry = None
        for a in config_mgr.config.alias_hostnames:
            if a.get("hostname") == hostname:
                alias_entry = a
                break
        
        if not alias_entry:
            return _tf("❌ Alias '{hostname}' nicht gefunden", hostname=hostname)
        
        # Delete the virtual key
        vk = alias_entry.get("virtual_key", "")
        if vk:
            try:
                _litellm_api("POST", "/key/delete", {"keys": [vk]})
            except Exception:
                pass  # key may already be gone
        
        # Remove it from the config
        config_mgr.config.alias_hostnames = [
            a for a in config_mgr.config.alias_hostnames if a.get("hostname") != hostname
        ]
        config_mgr.save()
        update_caddy_config()
        
        return _tf("✅ Alias '{hostname}' entfernt", hostname=hostname)
    
    def get_alias_table() -> List[List]:
        """Returns the alias hostnames as a table."""
        rows = []
        for alias in config_mgr.config.alias_hostnames:
            h = alias.get("hostname", "")
            m = alias.get("model", "")
            rpm = alias.get("rpm_limit", 0)
            rpm_str = str(rpm) if rpm > 0 else _t("aus")
            rows.append([h, m, rpm_str])
        if not rows:
            rows.append(["—", _t("Keine Alias-Hostnamen konfiguriert"), "—"])
        return rows
    
    def update_alias_rpm(hostname: str, rpm_limit: int) -> str:
        """Updates the RPM limit of an alias."""
        for alias in config_mgr.config.alias_hostnames:
            if alias.get("hostname") == hostname:
                alias["rpm_limit"] = int(rpm_limit) if rpm_limit else 0
                config_mgr.save()
                # Update the virtual key's RPM via the LiteLLM API
                vk = alias.get("virtual_key", "")
                if vk:
                    try:
                        payload = {"key": vk}
                        if int(rpm_limit) > 0:
                            payload["rpm_limit"] = int(rpm_limit)
                        else:
                            payload["rpm_limit"] = None
                        _litellm_api("POST", "/key/update", payload)
                    except Exception:
                        pass
                return _tf("✅ RPM-Limit für '{hostname}' auf {_v0} gesetzt", hostname=hostname, _v0=rpm_limit or 'aus')
        return _tf("❌ Alias '{hostname}' nicht gefunden", hostname=hostname)
    
    def save_hf_token(token: str) -> str:
        """Saves the HuggingFace token."""
        config_mgr.config.hf_token = token.strip() if token else ""
        config_mgr.save()
        # Also set it in the environment, for new containers
        if token:
            os.environ["HF_TOKEN"] = token.strip()
        return _t("✅ Token gespeichert")
    
    def pull_updates() -> str:
        """Pulls the Docker images."""
        return _tl(docker_mgr.pull_images())
    
    def save_image_versions(vllm_ver: str, vllm_omni_ver: str, litellm_ver: str, caddy_ver: str) -> str:
        """Saves the selected image versions."""
        # Clean up the versions (tag only, not a full image URL)
        vllm_ver = vllm_ver.strip() if vllm_ver else ""
        vllm_omni_ver = vllm_omni_ver.strip() if vllm_omni_ver else ""
        litellm_ver = litellm_ver.strip() if litellm_ver else ""
        caddy_ver = caddy_ver.strip() if caddy_ver else ""
        
        # Save
        config_mgr.config.vllm_version = vllm_ver
        config_mgr.config.vllm_omni_version = vllm_omni_ver
        config_mgr.config.litellm_version = litellm_ver
        config_mgr.config.caddy_version = caddy_ver
        config_mgr.save()
        
        # Refresh the Docker manager
        docker_mgr.set_config(config_mgr.config)
        
        # Format the result
        lines = [_t("✅ Versionen gespeichert:"), ""]
        lines.append(f"   vLLM: {docker_mgr.get_vllm_image()}")
        lines.append(f"   vLLM-Omni: {docker_mgr.get_vllm_omni_image()}")
        lines.append(f"   LiteLLM: {docker_mgr.get_litellm_image()}")
        lines.append(f"   Caddy: {docker_mgr.get_caddy_image()}")
        lines.append("")
        lines.append(_t("💡 Klicken Sie 'Images ziehen' um die neuen Versionen herunterzuladen."))
        
        return "\n".join(lines)
    
    def _model_image_drift(model) -> Tuple[bool, str, List[str]]:
        """Compares the target image against the images of the running containers.

        Returns: (differs, target_image, actual_images)
        A model with no discoverable container counts as differing, so that it
        is (re)started as before.
        """
        try:
            target = docker_mgr.resolve_model_image(model).image
        except Exception:
            return True, "", []
        replicas = max(1, getattr(model, "replicas", 1))
        actual = []
        for rn in _get_replica_names(model.name, replicas):
            # get_container() adds the "vllm-" prefix and sanitises the name
            c = docker_mgr.get_container(rn)
            img = ((c.attrs or {}).get("Config", {}) or {}).get("Image", "") if c else ""
            if img:
                actual.append(img)
        if not actual:
            return True, target, actual
        return any(a != target for a in actual), target, actual

    def apply_updates() -> str:
        """Applies updates - restarts ONLY what gets a different image.

        For every running model the target image is resolved via
        resolve_model_image() and compared with the image of the running
        container. Only a difference triggers a restart; a model pinned to a
        per-model version keeps running uninterrupted when the global version
        changes.
        """
        restarted, skipped, infra = [], [], []

        for model in config_mgr.get_all_models():
            if not _is_model_running(model):
                continue
            differs, target, actual = _model_image_drift(model)
            if not differs:
                skipped.append(_tf('  ⏭️  {model.name}: unverändert auf {target}', model=model, target=target))
                continue
            ist = ", ".join(sorted(set(actual))) or "—"
            replicas = max(1, getattr(model, "replicas", 1))
            for rn in _get_replica_names(model.name, replicas):
                docker_mgr.stop_container(rn)
            result_msg, _, _ = start_model(model.name)
            restarted.append(f"  🔄 {model.name}: {ist} → {target}\n      {result_msg}")

        # LiteLLM: likewise touched only on an image difference
        try:
            docker_mgr.client.containers.get("litellm-proxy")
            target = docker_mgr.get_litellm_image()
            actual = docker_mgr.get_container_image("litellm-proxy")
            if actual and actual == target:
                skipped.append(_tf('  ⏭️  LiteLLM: unverändert auf {target}', target=target))
            else:
                docker_mgr.stop_litellm()
                update_litellm_config()
                # http_direct_access MUST be passed along: without the parameter
                # LiteLLM starts without the port 4000 mapping and direct access
                # would be lost after an image update until the next regular
                # start.
                success, msg = docker_mgr.start_litellm(
                    LITELLM_CONFIG,
                    config_mgr.config.litellm_api_key,
                    config_mgr.config.http_direct_access,
                    config_mgr.config.db_password)
                infra.append(f"  {'✅' if success else '❌'} LiteLLM: {actual or '—'} → {target} · {msg}")
        except docker.errors.NotFound:
            pass

        # Caddy: likewise
        if config_mgr.config.https_hostname:
            try:
                docker_mgr.client.containers.get("caddy-proxy")
                target = docker_mgr.get_caddy_image()
                actual = docker_mgr.get_container_image("caddy-proxy")
                if actual and actual == target:
                    skipped.append(_tf('  ⏭️  Caddy: unverändert auf {target}', target=target))
                else:
                    success, msg = docker_mgr.start_caddy(CADDYFILE)
                    infra.append(f"  {'✅' if success else '❌'} Caddy: {actual or '—'} → {target} · {msg}")
            except docker.errors.NotFound:
                pass

        if not restarted and not skipped and not infra:
            return _t("ℹ️ Keine laufenden Container zum Aktualisieren")

        lines = []
        if restarted or infra:
            lines.append(_tf('🔄 Neu gestartet ({_v0}):', _v0=len(restarted) + len(infra)))
            lines.extend(restarted)
            lines.extend(infra)
        else:
            lines.append(_t("✅ Nichts neu zu starten — alle Container laufen bereits auf dem Ziel-Image."))
        if skipped:
            lines.append("")
            lines.append(_tf('Übersprungen ({_v0}):', _v0=len(skipped)))
            lines.extend(skipped)
        return "\n".join(lines)
    
    def _model_uses_omni_runtime(model) -> bool:
        """True if the model uses the vLLM-Omni runtime (TTS / image generation).

        These models run on the vllm/vllm-omni image. An Omni image update
        concerns exactly these models. Delegates to the module-level helper so
        that there is only ONE definition.
        """
        return model_uses_omni_runtime(model)
    
    def apply_omni_updates() -> str:
        """Applies Omni image updates: restarts ONLY the running Omni models
        (TTS / image generation) on the current Omni image.

        Unlike apply_updates(), LiteLLM, Caddy and the non-Omni models
        (chat/vision/embedding/reranker/STT) are NOT touched - no outage risk
        for the rest of the stack. Stopped Omni models stay stopped (they pick
        up the new version automatically on the next manual start, because
        get_vllm_omni_image() reads the version from the config).
        """
        omni_image = docker_mgr.get_vllm_omni_image()
        results = [_tf('🎯 Ziel-Image: {omni_image}', omni_image=omni_image), ""]

        omni_models = [m for m in config_mgr.get_all_models()
                       if _model_uses_omni_runtime(m)]

        if not omni_models:
            return _t("ℹ️ Keine Omni-Modelle (TTS/Image-Generation) konfiguriert.")

        running_omni = [m for m in omni_models if _is_model_running(m)]
        stopped_omni = [m for m in omni_models if not _is_model_running(m)]

        if not running_omni:
            lines = [_t("ℹ️ Keine laufenden Omni-Modelle zum Neustarten."), ""]
            if stopped_omni:
                lines.append(_t("Gestoppte Omni-Modelle (laufen beim naechsten Start auf neuer Version):"))
                for m in stopped_omni:
                    lines.append(f"  ⏸️  {m.name}")
            return "\n".join(lines)

        # Restart only running Omni models whose target image differs
        unchanged = []
        for model in running_omni:
            differs, target, actual = _model_image_drift(model)
            if not differs:
                unchanged.append(_tf('  ⏭️  {model.name}: unverändert auf {target}', model=model, target=target))
                continue
            ist = ", ".join(sorted(set(actual))) or "—"
            replicas = max(1, getattr(model, "replicas", 1))
            for rn in _get_replica_names(model.name, replicas):
                docker_mgr.stop_container(rn)
            result_msg, _, _ = start_model(model.name)
            results.append(f"🔄 {model.name}: {ist} → {target}")
            results.append(f"    {result_msg}")

        if unchanged:
            results.append("")
            results.append(_t("Übersprungen (Ziel-Image bereits aktiv):"))
            results.extend(unchanged)

        if stopped_omni:
            results.append("")
            results.append(_t("Nicht angefasst (gestoppt — laufen beim naechsten Start auf neuer Version):"))
            for m in stopped_omni:
                results.append(f"  ⏸️  {m.name}")

        results.append("")
        results.append(_t("ℹ️ LiteLLM, Caddy und Nicht-Omni-Modelle wurden NICHT neu gestartet."))
        return "\n".join(results)
    
    # GPU calculator functions
    # ==========================================================================
    
    
    # ==========================================================================
    # Chat functions
    # ==========================================================================
    
    def _is_model_running(model) -> bool:
        """Checks whether a model is running (replicas included)."""
        replicas = max(1, getattr(model, "replicas", 1))
        if replicas <= 1:
            return docker_mgr.get_container_status(model.name) == "running"
        return any(docker_mgr.get_container_status(rn) == "running" 
                   for rn in _get_replica_names(model.name, replicas))
    
    def get_available_models_for_chat() -> List[str]:
        """Returns the list of models available for chat (chat-capable types only)."""
        models = []
        for model in config_mgr.get_all_models():
            if _is_model_running(model):
                type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, MODEL_TYPE_DEFAULTS["chat"])
                if type_defaults.get("chat_capable", False):
                    models.append(model.name)
        return models if models else [_t("(Kein Chat-Modell läuft)")]
    
    def chat_with_model(
        message: str,
        history: List[dict],
        model_name: str,
        system_prompt: str,
        temperature: float,
        top_p: float,
        top_k: int,
        max_tokens: int,
        api_base: str,
        hide_thinking: bool = True
    ) -> Tuple[str, List[dict]]:
        """Sends a message to the LLM and returns the reply (Gradio messages format)."""
        import urllib.request
        import urllib.error
        
        if not message.strip():
            return "", history
        
        if model_name == _t("(Kein Chat-Modell läuft)"):
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": _t("❌ Kein Modell verfügbar. Bitte starten Sie zuerst ein Modell.")}
            ]
            return "", history
        
        # API configuration
        if not api_base:
            api_base = "http://localhost:4000"
        api_base = api_base.rstrip("/")
        
        # Assemble the messages for the API
        api_messages = []
        if system_prompt.strip():
            api_messages.append({"role": "system", "content": system_prompt})
        
        # Append the history (already in messages format)
        for msg in history:
            api_messages.append({"role": msg["role"], "content": msg["content"]})
        
        # Current message
        api_messages.append({"role": "user", "content": message})
        
        # Request body
        request_body = {
            "model": model_name,
            "messages": api_messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": int(max_tokens),
            "stream": False
        }
        
        if top_k > 0:
            request_body["top_k"] = int(top_k)
        
        try:
            # API call
            url = f"{api_base}/v1/chat/completions"
            data = json.dumps(request_body).encode("utf-8")
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config_mgr.config.litellm_api_key}"
            }
            
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            
            with urllib.request.urlopen(req, timeout=300) as response:
                result = json.loads(response.read().decode("utf-8"))
            
            # Extract the answer
            assistant_message = result["choices"][0]["message"]["content"]
            
            # Strip thinking blocks if requested
            if hide_thinking and assistant_message:
                # 1. Remove XML tag forms: <think>...</think>, <thinking>...</thinking>
                assistant_message = re.sub(
                    r'<think>.*?</think>',
                    '',
                    assistant_message,
                    flags=re.DOTALL | re.IGNORECASE
                )
                assistant_message = re.sub(
                    r'<thinking>.*?</thinking>',
                    '',
                    assistant_message,
                    flags=re.DOTALL | re.IGNORECASE
                )
                # Remove any leftover tags
                assistant_message = re.sub(r'</think>|</thinking>', '', assistant_message, flags=re.IGNORECASE)
                
                # 2. Heuristic for models without tags (e.g. GLM):
                # look for patterns such as "Final Output:" or numbered lists followed by the answer
                # Pattern: "N. Final Output..." or "Final Output Generation:" etc.
                final_patterns = [
                    r'(?:\d+\.\s*)?Final\s*Output[^:]*:\s*(?:\([^)]*\))?\s*',
                    r'(?:\d+\.\s*)?Finale?\s*Antwort[^:]*:\s*(?:\([^)]*\))?\s*',
                    r'(?:\d+\.\s*)?Response[^:]*:\s*(?:\([^)]*\))?\s*',
                ]
                
                for pattern in final_patterns:
                    match = re.search(pattern, assistant_message, flags=re.IGNORECASE)
                    if match:
                        # Remove everything up to and including the match
                        assistant_message = assistant_message[match.end():]
                        break
                
                # Trim leading and trailing whitespace
                assistant_message = assistant_message.strip()
            
            # Update the history (Gradio messages format)
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": assistant_message}
            ]
            return "", history
            
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            try:
                error_json = json.loads(error_body)
                error_msg = error_json.get("error", {}).get("message", str(e))
            except:
                error_msg = error_body[:200] if error_body else str(e)
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": _tf('❌ API-Fehler ({e.code}): {error_msg}', e=e, error_msg=error_msg)}
            ]
            return "", history
            
        except urllib.error.URLError as e:
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": _tf('❌ Verbindungsfehler: {e.reason}\n\nIst LiteLLM gestartet?', e=e)}
            ]
            return "", history
            
        except Exception as e:
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": _tf('❌ Fehler: {_v0}', _v0=str(e))}
            ]
            return "", history
    
    def clear_chat() -> Tuple[List, str]:
        """Clears the chat history."""
        return [], ""
    
    # ==========================================================================
    # Benchmark functions
    # ==========================================================================
    
    def get_running_models_for_bench() -> List[str]:
        """Returns all running models (chat-capable, for benchmarking)."""
        models = []
        for model in config_mgr.get_all_models():
            if _is_model_running(model):
                type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, {})
                if type_defaults.get("chat_capable", False):
                    models.append(model.name)
        return models if models else [_t("(Kein Modell läuft)")]
    
    def _get_model_api_url(model_name: str) -> Tuple[str, str]:
        """Determines the direct API URL and the served-model-name of a model.
        With replicas, the first running replica is used.
        Returns: (base_url, served_model_name)"""
        model = config_mgr.get_model(model_name)
        replicas = max(1, getattr(model, "replicas", 1)) if model else 1
        
        # Container names: with replicas, try them all
        candidates = [model_name]
        if replicas > 1:
            candidates = [f"{model_name}-{i}" for i in range(replicas)]
        
        for name in candidates:
            container_name = vllm_container_name(name)
            try:
                container = docker_mgr.client.containers.get(container_name)
                if container.status != "running":
                    continue
                networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
                for _, net_info in networks.items():
                    ip = net_info.get("IPAddress")
                    if ip:
                        # with replicas the served-model-name is the replica name
                        served_name = name if replicas > 1 else model_name
                        return f"http://{ip}:8000", served_name
            except Exception:
                continue
        return "", model_name
    
    def run_benchmark(model_name: str, num_requests: int, concurrency: int,
                      prompt: str, max_tokens: int, duration_sec: int = 60,
                      progress=gr.Progress()) -> str:
        """Benchmark with warmup, progressive ramp-up and energy measurement.

        With replicas the traffic is routed through LiteLLM (load balancing
        across all replicas). For single models it goes straight to the
        container (no proxy overhead).
        """
        import time
        import json as json_mod
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import urllib.request
        import urllib.error
        
        if model_name == _t("(Kein Modell läuft)"):
            return _t("❌ Kein Modell ausgewählt")
        
        model = config_mgr.get_model(model_name)
        replicas = max(1, getattr(model, "replicas", 1)) if model else 1
        
        # Routing: replicas -> LiteLLM, single model -> direct
        if replicas > 1:
            # Via LiteLLM (load balancing)
            try:
                litellm_container = docker_mgr.client.containers.get("litellm-proxy")
                networks = litellm_container.attrs.get("NetworkSettings", {}).get("Networks", {})
                litellm_ip = None
                for _, net_info in networks.items():
                    if net_info.get("IPAddress"):
                        litellm_ip = net_info["IPAddress"]
                        break
                if not litellm_ip:
                    return _t("❌ LiteLLM-Container nicht erreichbar")
                base_url = f"http://{litellm_ip}:4000"
                served_name = model_name  # LiteLLM knows the model name
                api_key = config_mgr.config.litellm_api_key
                routing_info = _tf('LiteLLM Load Balancer ({replicas} Replicas)', replicas=replicas)
            except Exception as e:
                return _tf('❌ LiteLLM nicht erreichbar: {_v0}', _v0=str(e)[:60])
        else:
            # Straight to the container
            base_url, served_name = _get_model_api_url(model_name)
            if not base_url:
                return _tf("❌ Container für '{model_name}' nicht erreichbar", model_name=model_name)
            api_key = None
            routing_info = f"Direkt ({base_url})"
        
        url = f"{base_url}/v1/chat/completions"
        num_requests = max(10, min(int(num_requests), 500))
        concurrency = max(1, min(int(concurrency), 32))
        max_tokens = max(16, min(int(max_tokens), 4096))
        duration_sec = max(0, min(int(duration_sec or 0), 300))
        
        if not prompt.strip():
            prompt = _t("Erkläre ausführlich, was ein Large Language Model ist, wie es trainiert wird und welche Anwendungen es gibt.")
        
        def make_payload():
            return json_mod.dumps({
                "model": served_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "stream": True,
                "stream_options": {"include_usage": True},
            }).encode("utf-8")
        
        payload = make_payload()
        
        def single_request(req_id: int) -> dict:
            t_start = time.perf_counter()
            ttft = None
            output_tokens = 0
            input_tokens = 0
            first_token_time = None
            last_token_time = None
            try:
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                req = urllib.request.Request(url, data=payload, method='POST', headers=headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    for line_bytes in resp:
                        line = line_bytes.decode("utf-8").strip()
                        if not line.startswith("data: "):
                            continue
                        if line == "data: [DONE]":
                            break
                        now = time.perf_counter()
                        try:
                            chunk = json_mod.loads(line[6:])
                            # Read usage from the final chunk (vLLM provides it)
                            usage = chunk.get("usage")
                            if usage:
                                input_tokens = usage.get("prompt_tokens", 0)
                                output_tokens = usage.get("completion_tokens", output_tokens)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content", "")
                            if content and ttft is None:
                                ttft = now - t_start
                                first_token_time = now
                            if content:
                                if not usage:
                                    output_tokens += 1
                                last_token_time = now
                        except (json_mod.JSONDecodeError, IndexError, KeyError):
                            pass
                t_total = time.perf_counter() - t_start
                tpot = None
                if output_tokens > 1 and first_token_time and last_token_time:
                    gen_time = last_token_time - first_token_time
                    if gen_time > 0:
                        tpot = gen_time / (output_tokens - 1)
                return {"ok": True, "ttft": ttft or t_total, "total": t_total,
                        "output_tokens": output_tokens, "input_tokens": input_tokens,
                        "tpot": tpot,
                        "output_tps": output_tokens / (t_total - (ttft or 0)) if t_total > (ttft or 0) else 0}
            except Exception as e:
                return {"ok": False, "error": str(e)[:80]}
        
        # -- Phase 1: warmup (3 sequential requests) --
        progress(0, desc="🔥 Warmup (3 Requests)...")
        warmup_results = []
        for i in range(3):
            progress(0.02 * (i + 1), desc=f"🔥 Warmup {i+1}/3...")
            w = single_request(-1 - i)
            warmup_results.append(w)
            if not w["ok"]:
                return _tf('❌ Warmup fehlgeschlagen (Request {_v0}): {_v1}\nURL: {url}', _v0=i+1, _v1=w.get('error', '?'), url=url)
        
        # -- Phase 2: progressive ramp-up --
        progress(0.08, desc="📈 Ramp-Up...")
        results = []
        errors = 0
        
        # Raise concurrency step by step: 1 -> 2 -> 4 -> ... -> target
        ramp_stages = []
        c = 1
        while c < concurrency:
            ramp_stages.append(c)
            c = min(c * 2, concurrency)
        ramp_stages.append(concurrency)
        
        ramp_requests_per_stage = max(2, num_requests // (len(ramp_stages) * 3))
        ramp_total = 0
        
        for stage_idx, stage_concurrency in enumerate(ramp_stages[:-1]):  # Last step = sustained
            batch = min(ramp_requests_per_stage, num_requests // 4)
            if batch < 1:
                break
            progress(0.08 + 0.07 * stage_idx / max(1, len(ramp_stages) - 1),
                    desc=f"📈 Ramp-Up: Concurrency {stage_concurrency}...")
            with ThreadPoolExecutor(max_workers=stage_concurrency) as pool:
                futures = [pool.submit(single_request, ramp_total + j) for j in range(batch)]
                for future in as_completed(futures):
                    r = future.result()
                    if r["ok"]:
                        results.append(r)
                    else:
                        errors += 1
                    ramp_total += 1
        
        # -- Phase 3: sustained load --
        remaining = max(num_requests - ramp_total, 10)
        t_bench_start = time.perf_counter()
        bench_start_time = datetime.now()
        
        if duration_sec > 0:
            # Duration-based: run for at least duration_sec
            done_count = 0
            batch_size = concurrency * 2
            max_total = 2000  # Safety limit
            progress(0.15, desc=_tf('🏃 Sustained: Concurrency {concurrency}, Ziel {duration_sec}s...', concurrency=concurrency, duration_sec=duration_sec))
            while True:
                elapsed = time.perf_counter() - t_bench_start
                if elapsed >= duration_sec and done_count >= remaining:
                    break
                if done_count >= max_total:
                    break
                batch = min(batch_size, max_total - done_count)
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(single_request, ramp_total + done_count + j) for j in range(batch)]
                    for future in as_completed(futures):
                        done_count += 1
                        result = future.result()
                        if result["ok"]:
                            results.append(result)
                        else:
                            errors += 1
                elapsed = time.perf_counter() - t_bench_start
                pct = min(0.95, 0.15 + 0.80 * (elapsed / max(1, duration_sec)))
                progress(pct, desc=f"🏃 {done_count} Req ({elapsed:.0f}/{duration_sec}s) C={concurrency}...")
        else:
            # Request-based
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(single_request, ramp_total + j): j for j in range(remaining)}
                done_count = 0
                for future in as_completed(futures):
                    done_count += 1
                    progress(0.15 + 0.80 * done_count / max(1, remaining),
                            desc=f"🏃 {done_count}/{remaining} Req C={concurrency}...")
                    result = future.result()
                    if result["ok"]:
                        results.append(result)
                    else:
                        errors += 1
        
        t_bench_total = time.perf_counter() - t_bench_start
        bench_end_time = datetime.now()
        progress(1.0, desc=_t("✅ Fertig"))
        
        if not results:
            return _t("❌ Alle Requests fehlgeschlagen")
        
        # -- Statistics --
        ttfts = sorted([r["ttft"] for r in results])
        totals = sorted([r["total"] for r in results])
        
        # Token counts: prefer the usage field, fall back to the streaming count
        total_output_tokens = sum(r.get("output_tokens", 0) for r in results)
        total_input_tokens = sum(r.get("input_tokens", 0) for r in results)
        if total_input_tokens == 0:
            est_input = max(1, len(prompt) // 4)
            total_input_tokens = est_input * len(results)
        total_tokens = total_input_tokens + total_output_tokens
        
        tpots = sorted([r["tpot"] for r in results if r.get("tpot") is not None and r["tpot"] > 0])
        per_req_tps = sorted([r["output_tps"] for r in results if r.get("output_tps", 0) > 0])
        
        def percentile(data, p):
            if not data: return 0
            idx = int(len(data) * p / 100)
            return data[min(idx, len(data) - 1)]
        
        def fmt_ms(val):
            if val is None or val == 0: return _t("—")
            if val < 1.0: return _tf('{_v0:.0f} ms', _v0=val*1000)
            return _tf('{val:.2f} s', val=val)
        
        # Aggregate throughput (sustained phase only)
        agg_output_tps = total_output_tokens / t_bench_total if t_bench_total > 0 else 0
        agg_total_tps = total_tokens / t_bench_total if t_bench_total > 0 else 0
        req_per_sec = len(results) / t_bench_total if t_bench_total > 0 else 0
        avg_output_per_req = total_output_tokens / len(results) if results else 0
        avg_req_tps = sum(per_req_tps) / len(per_req_tps) if per_req_tps else 0
        
        lines = [
            f"# Benchmark: {model_name}",
            f"",
            f"**Server:** {os.uname().nodename}  ",
            f"**Datum:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
            f"**Routing:** {routing_info}  ",
            _tf('**Modell (served):** {served_name}', served_name=served_name),
            f"",
            f"## Konfiguration",
            f"",
            _tf('Drei Phasen: Warmup (3 sequenzielle Requests), progressiver Ramp-Up (Concurrency {_v0}) und Sustained Load bei Concurrency {concurrency}.', _v0=' → '.join(str(s) for s in ramp_stages), concurrency=concurrency),
            f"",
            _tf('- Erfolgreiche Requests: {_v0} ({errors} Fehler)', _v0=len(results), errors=errors),
            _tf('- Concurrency: {concurrency}', concurrency=concurrency) + (_tf(' ({replicas} Replicas via Load Balancer)', replicas=replicas) if replicas > 1 else ""),
            f"- Max Output-Tokens: {max_tokens}",
            f"- Prompt: '{prompt[:60]}{'...' if len(prompt) > 60 else ''}'",
        ]
        if duration_sec > 0:
            lines.append(_tf('- Ziel-Dauer: {duration_sec}s (tatsächlich: {t_bench_total:.1f}s)', duration_sec=duration_sec, t_bench_total=t_bench_total))
        
        lines.extend([
            f"",
            f"## Durchsatz",
            f"",
            _tf('Aggregierter Durchsatz misst die Gesamtleistung des Systems unter Last (alle parallelen Requests zusammen). Pro-Request-Durchsatz zeigt die Generierungsgeschwindigkeit aus Sicht eines einzelnen Nutzers.'),
            f"",
            _t("| Metrik | Wert |"),
            f"|--------|------|",
            f"| Messdauer (Sustained) | {fmt_ms(t_bench_total)} |",
            f"| Requests/Sekunde | {req_per_sec:.2f} |",
            _tf('| **Output Tokens/s (aggregiert)** | **{agg_output_tps:.1f}** |', agg_output_tps=agg_output_tps),
            _tf('| Total Tokens/s (aggregiert) | {agg_total_tps:.1f} |', agg_total_tps=agg_total_tps),
            _tf('| Output Tokens/s (pro Request Ø) | {avg_req_tps:.1f} |', avg_req_tps=avg_req_tps),
            _tf('| Tokens gesamt | {total_tokens:,} (In: {total_input_tokens:,} + Out: {total_output_tokens:,}) |', total_tokens=total_tokens, total_input_tokens=total_input_tokens, total_output_tokens=total_output_tokens),
            f"| Output-Tokens/Request (Ø) | {avg_output_per_req:.0f} |",
            f"",
            f"## Time-to-First-Token (TTFT)",
            f"",
            _tf('Wartezeit vom Absenden des Requests bis zum ersten generierten Token. Relevant für die wahrgenommene Reaktionszeit in Chat-Anwendungen.'),
            f"",
            _tf('| P50 | P95 | P99 | Min | Max | Mittel |'),
            f"|-----|-----|-----|-----|-----|--------|",
            f"| {fmt_ms(percentile(ttfts, 50))} | {fmt_ms(percentile(ttfts, 95))} | {fmt_ms(percentile(ttfts, 99))} | {fmt_ms(ttfts[0])} | {fmt_ms(ttfts[-1])} | {fmt_ms(sum(ttfts)/len(ttfts))} |",
        ])
        
        if tpots:
            lines.extend([
                f"",
                _tf('## Time Per Output Token (TPOT)'),
                f"",
                _tf('Durchschnittliche Zeit zwischen aufeinanderfolgenden Tokens (nach TTFT). Bestimmt die Streaming-Geschwindigkeit.'),
                f"",
                _tf('| P50 | P95 | P99 | Min | Max | Mittel |'),
                f"|-----|-----|-----|-----|-----|--------|",
                f"| {fmt_ms(percentile(tpots, 50))} | {fmt_ms(percentile(tpots, 95))} | {fmt_ms(percentile(tpots, 99))} | {fmt_ms(tpots[0])} | {fmt_ms(tpots[-1])} | {fmt_ms(sum(tpots)/len(tpots))} |",
            ])
        
        lines.extend([
            f"",
            f"## End-to-End Latenz",
            f"",
            _tf('Gesamtzeit vom Absenden bis zum letzten Token (TTFT + Generierung).'),
            f"",
            _tf('| P50 | P95 | P99 | Min | Max | Mittel |'),
            f"|-----|-----|-----|-----|-----|--------|",
            f"| {fmt_ms(percentile(totals, 50))} | {fmt_ms(percentile(totals, 95))} | {fmt_ms(percentile(totals, 99))} | {fmt_ms(totals[0])} | {fmt_ms(totals[-1])} | {fmt_ms(sum(totals)/len(totals))} |",
            f"",
            f"---",
            f"",
            f"## Glossar",
            f"",
            _tf('- **Output Tokens/s (aggregiert)**: Gesamter Token-Durchsatz aller parallelen Requests. Wichtigste Kennzahl für Server-Kapazität.'),
            _tf('- **Output Tokens/s (pro Request)**: Generierungsgeschwindigkeit aus Sicht eines einzelnen Nutzers.'),
            _tf('- **TTFT**: Time-to-First-Token. Wartezeit bis das Modell zu antworten beginnt.'),
            _tf('- **TPOT**: Time Per Output Token. Mittlere Zeit zwischen zwei aufeinanderfolgenden Tokens.'),
            _tf('- **P50/P95/P99**: Perzentile. P95 = 95% der Requests waren schneller als dieser Wert.'),
            _tf('- **Wh/1.000 Tokens**: Energieverbrauch in Wattstunden pro 1.000 verarbeitete Tokens. Niedrigere Werte = effizienter.'),
            f"",
            f"---",
            _tf('*Warmup (3 Req): TTFT {_v0}, {_v1} Tok in {_v2}*  ', _v0=fmt_ms(warmup_results[-1].get('ttft',0)), _v1=warmup_results[-1].get('output_tokens', 0), _v2=fmt_ms(warmup_results[-1].get('total',0))),
            f"*{routing_info}*",
        ])
        
        # -- Energy --
        try:
            model_gpu_ids = set()
            if model:
                if model.gpu_ids:
                    model_gpu_ids = set(model.gpu_ids)  # All GPUs of the model (across all replicas)
                elif model.mig_device:
                    try: model_gpu_ids = {int(model.mig_device.split(":")[0])}
                    except: pass
            
            with energy_mgr._lock:
                bench_samples = [s for s in energy_mgr.power_history
                    if bench_start_time <= s.timestamp <= bench_end_time]
            
            if len(bench_samples) >= 3 and model_gpu_ids:
                model_powers = [sum(s.gpu_powers.get(g, 0) for g in model_gpu_ids) for s in bench_samples]
                avg_power_w = sum(model_powers) / len(model_powers)
                avg_power_per_gpu = avg_power_w / len(model_gpu_ids)
                energy_wh = avg_power_w * t_bench_total / 3600
                
                wh_per_1k_total = (energy_wh / total_tokens * 1000) if total_tokens > 0 else 0
                wh_per_1k_out = (energy_wh / total_output_tokens * 1000) if total_output_tokens > 0 else 0
                
                # Electricity cost at 0.30 EUR/kWh
                cost_per_1m = wh_per_1k_total * 0.30  # EUR/Mtoken
                
                is_mig = model and model.mig_device
                gpu_note = " *(MIG — Parent-GPU)*" if is_mig else ""
                replica_note = f" ({replicas} Replicas)" if replicas > 1 else ""
                
                lines.extend([
                    f"",
                    f"## Energieeffizienz{gpu_note}",
                    f"",
                    _tf('GPU-Leistungsaufnahme aller {_v0} dem Modell zugewiesenen GPUs{replica_note} während der Sustained-Phase.', _v0=len(model_gpu_ids), replica_note=replica_note),
                    f"",
                    _t("| Metrik | Wert |"),
                    f"|--------|------|",
                    f"| GPUs | {', '.join(str(g) for g in sorted(model_gpu_ids))} ({len(model_gpu_ids)} GPU{'s' if len(model_gpu_ids) > 1 else ''}) |",
                    _tf('| Ø Leistung (gesamt) | {avg_power_w:.0f} W |', avg_power_w=avg_power_w),
                    _tf('| Ø Leistung (pro GPU) | {avg_power_per_gpu:.0f} W |', avg_power_per_gpu=avg_power_per_gpu),
                    f"| Gesamtenergie | {energy_wh:.4f} Wh |",
                    _tf('| **{wh_per_1k_total:.4f} Wh / 1.000 Tokens** | In+Out |', wh_per_1k_total=wh_per_1k_total),
                    _tf('| **{wh_per_1k_out:.4f} Wh / 1.000 Output-Tokens** | Nur Generation |', wh_per_1k_out=wh_per_1k_out),
                    _tf('| Stromkosten (~0,30 €/kWh) | ~{cost_per_1m:.4f} € / 1M Tokens |', cost_per_1m=cost_per_1m),
                    _tf('| Power-Samples | {_v0} (alle {energy_mgr.sample_interval:.0f}s) |', _v0=len(bench_samples), energy_mgr=energy_mgr),
                ])
            elif not model_gpu_ids:
                lines.append(_tf('\n*Energie: Keine GPU-Zuordnung verfügbar*'))
            else:
                lines.append(_tf('\n*Energie: Zu wenige Power-Samples ({_v0}). Benchmark-Dauer erhöhen (Ziel-Dauer ≥30s).*', _v0=len(bench_samples)))
        except Exception as e:
            lines.append(_tf('\n*Energie-Messung fehlgeschlagen: {_v0}*', _v0=str(e)[:60]))
        
        return "\n".join(lines)

    # ==========================================================================
    # Security analysis for model repositories
    # ==========================================================================
    
    # Dangerous patterns in Python code
    SECURITY_PATTERNS = {
        "critical": {
            "subprocess": (_t("Systembefehl-Ausführung"), r'\bsubprocess\b'),
            "os.system": (_t("Systembefehl-Ausführung"), r'\bos\s*\.\s*system\b'),
            "os.popen": (_t("Systembefehl-Ausführung"), r'\bos\s*\.\s*popen\b'),
            "os.exec": (_t("Prozess-Ersetzung"), r'\bos\s*\.\s*exec\w*\b'),
            "eval": (_t("Dynamische Code-Ausführung"), r'\beval\s*\('),
            "exec": (_t("Dynamische Code-Ausführung"), r'\bexec\s*\('),
            "compile": (_t("Code-Kompilierung"), r'\bcompile\s*\([^)]*["\']exec["\']'),
            "__import__": (_t("Dynamischer Import"), r'\b__import__\s*\('),
            "ctypes": (_t("Native Code / FFI"), r'\bctypes\b'),
            "pickle.load": (_t("Unsichere Deserialisierung"), r'\bpickle\s*\.\s*load'),
            "torch.load": (_t("Unsichere Deserialisierung (Pickle)"), r'\btorch\s*\.\s*load\s*\((?![^)]*weights_only\s*=\s*True)'),
        },
        "high": {
            "socket": (_t("Netzwerk-Socket"), r'\bsocket\s*\.\s*socket\b|\bsocket\s*\.\s*create_connection'),
            "requests": (_t("HTTP-Request (Datenausleitung)"), r'\brequests\s*\.\s*(get|post|put|delete|patch|head)\s*\('),
            "urllib.request": (_t("HTTP-Request (Datenausleitung)"), r'\burllib\s*\.\s*request\s*\.\s*urlopen'),
            "httpx": (_t("HTTP-Request (Datenausleitung)"), r'\bhttpx\s*\.\s*(get|post|put|AsyncClient|Client)\b'),
            "aiohttp": (_t("Async HTTP (Datenausleitung)"), r'\baiohttp\s*\.\s*ClientSession'),
            "http.client": (_t("HTTP-Client (Datenausleitung)"), r'\bhttp\s*\.\s*client\b'),
            "ftplib": (_t("FTP-Verbindung"), r'\bftplib\b'),
            "smtplib": (_t("E-Mail-Versand"), r'\bsmtplib\b'),
            "paramiko": (_t("SSH-Verbindung"), r'\bparamiko\b'),
            "base64_decode": (_t("Verschleierung/Obfuskation"), r'\bbase64\s*\.\s*(b64decode|decodebytes)\b'),
            "os.environ": (_t("Umgebungsvariablen-Zugriff"), r'\bos\s*\.\s*(environ|getenv)\b'),
            "shutil": (_t("Datei-Manipulation"), r'\bshutil\s*\.\s*(copy|move|rmtree|make_archive)\b'),
        },
        "medium": {
            "open_write": (_t("Dateischreibzugriff"), r'\bopen\s*\([^)]*["\'][wax]["\']'),
            "importlib": (_t("Dynamischer Import"), r'\bimportlib\s*\.\s*import_module\b'),
            "tempfile": (_t("Temporäre Dateien"), r'\btempfile\b'),
            "webbrowser": (_t("Browser-Öffnung"), r'\bwebbrowser\s*\.\s*open\b'),
            "signal": (_t("Signal-Handler"), r'\bsignal\s*\.\s*signal\b'),
        }
    }
    
    def _find_model_cache_path(hf_model_id: str) -> Optional[Path]:
        """Finds the cache path of a HF model. Searches every known cache directory."""
        # All possible cache directories
        cache_dirs = set()
        
        # 1. The manager's own cache (HF_CACHE_DIR)
        if cache_mgr and cache_mgr.hub_dir.exists():
            cache_dirs.add(cache_mgr.hub_dir)
        
        # 2. Standard HF paths
        for path_str in [
            os.environ.get("HUGGINGFACE_HUB_CACHE", ""),
            os.environ.get("HF_HOME", ""),
            str(Path.home() / ".cache" / "huggingface" / "hub"),
            "/root/.cache/huggingface/hub",
        ]:
            if path_str:
                p = Path(path_str)
                if not p.name == "hub":
                    p = p / "hub"
                if p.exists():
                    cache_dirs.add(p)
        
        # 3. Known server-specific paths
        for extra in ["/raid/hf-cache/hub", f"{DEFAULT_INSTALL_DIR}/hf-cache/hub"]:
            p = Path(extra)
            if p.exists():
                cache_dirs.add(p)
        
        # Search in every directory
        model_dir_name = f"models--{hf_model_id.replace('/', '--')}"
        
        for cache_base in cache_dirs:
            # Exact lookup
            model_path = cache_base / model_dir_name
            if model_path.exists():
                return _get_latest_snapshot(model_path)
            
            # Fuzzy lookup (without the org prefix, case-insensitive)
            search_name = hf_model_id.replace('/', '--').lower()
            for d in cache_base.iterdir():
                if d.is_dir() and d.name.startswith("models--"):
                    if d.name.lower().endswith(f"--{search_name}") or search_name in d.name.lower():
                        return _get_latest_snapshot(d)
        
        return None
    
    def _get_latest_snapshot(model_path: Path) -> Optional[Path]:
        """Returns the newest snapshot of a model cache directory."""
        snapshots = model_path / "snapshots"
        if snapshots.exists():
            dirs = sorted([d for d in snapshots.iterdir() if d.is_dir()], 
                         key=lambda d: d.stat().st_mtime, reverse=True)
            if dirs:
                return dirs[0]
        return None
    
    def _scan_file_static(filepath: Path) -> List[dict]:
        """Scans a Python file for dangerous patterns."""
        findings = []
        try:
            content = filepath.read_text(errors='replace')
            lines = content.split('\n')
            
            for severity, patterns in SECURITY_PATTERNS.items():
                for pattern_name, (description, regex) in patterns.items():
                    for line_num, line in enumerate(lines, 1):
                        # Skip comment lines
                        stripped = line.strip()
                        if stripped.startswith('#'):
                            continue
                        if re.search(regex, line):
                            findings.append({
                                "severity": severity,
                                "pattern": pattern_name,
                                "description": description,
                                "file": filepath.name,
                                "line": line_num,
                                "code": stripped[:120],
                            })
        except Exception as e:
            findings.append({"severity": "error", "pattern": "read_error", 
                           "description": _tf('Datei konnte nicht gelesen werden: {e}', e=e),
                           "file": filepath.name, "line": 0, "code": ""})
        return findings
    
    def scan_model_security(hf_model_id: str, progress=gr.Progress()) -> str:
        """Runs a security analysis of a model repository."""
        if not hf_model_id or not hf_model_id.strip():
            return _t("❌ Bitte HuggingFace Modell-ID eingeben (z.B. Qwen/Qwen3-27B)")
        
        hf_model_id = hf_model_id.strip()
        progress(0.1, desc=_tf('🔍 Suche Cache-Dateien für {hf_model_id}...', hf_model_id=hf_model_id))
        
        cache_path = _find_model_cache_path(hf_model_id)
        if not cache_path:
            # Show the available models and the paths that were searched
            cache_dirs = set()
            if cache_mgr and cache_mgr.hub_dir.exists():
                cache_dirs.add(str(cache_mgr.hub_dir))
            for extra in ["/root/.cache/huggingface/hub", "/raid/hf-cache/hub", f"{DEFAULT_INSTALL_DIR}/hf-cache/hub"]:
                if Path(extra).exists():
                    cache_dirs.add(extra)
            
            available = []
            for cd in cache_dirs:
                for d in sorted(Path(cd).iterdir()):
                    if d.is_dir() and d.name.startswith("models--"):
                        model_id = d.name.replace("models--", "").replace("--", "/")
                        if model_id not in available:
                            available.append(model_id)
            
            hint = ""
            if available:
                hint = _t("\n\nVerfügbare Modelle im Cache:\n") + "\n".join(f"  • {m}" for m in available[:20])
            
            paths_searched = "\n".join(f"  • {p}" for p in sorted(cache_dirs)) if cache_dirs else _t("  (keine gefunden)")
            
            return (_tf("❌ Modell '{hf_model_id}' nicht im lokalen Cache gefunden.\n\nDurchsuchte Verzeichnisse:\n{paths_searched}\n\nTipp: Vollständige HF-ID verwenden (z.B. 'Qwen/Qwen3.6-27B-FP8').{hint}", hf_model_id=hf_model_id, paths_searched=paths_searched, hint=hint))
        
        lines = [
            f"# 🔐 Sicherheitsanalyse: {hf_model_id}",
            f"",
            _tf('**Cache-Pfad:** `{cache_path}`', cache_path=cache_path),
            f"**Datum:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"",
        ]
        
        # 1. Inventory the repository files
        progress(0.2, desc=_t("📂 Dateien inventarisieren..."))
        all_files = list(cache_path.rglob("*"))
        py_files = [f for f in all_files if f.suffix == '.py' and f.is_file()]
        config_files = [f for f in all_files if f.name in ('config.json', 'tokenizer_config.json') and f.is_file()]
        pickle_files = [f for f in all_files if f.suffix in ('.pkl', '.pickle', '.bin') and f.is_file() and 'safetensors' not in f.name]
        safetensor_files = [f for f in all_files if '.safetensors' in f.name and f.is_file()]
        
        lines.append("## 1. Repository-Inventar")
        lines.append("")
        lines.append(_tf('| Dateityp | Anzahl | Risiko |'))
        lines.append(f"|----------|--------|--------|")
        lines.append(_tf('| Python-Dateien (.py) | {_v0} | {_v1} |', _v0=len(py_files), _v1=_t('⚠️ Werden bei trust_remote_code ausgeführt') if py_files else _t('✅ Keine')))
        lines.append(_tf('| SafeTensors (.safetensors) | {_v0} | ✅ Sicheres Format |', _v0=len(safetensor_files)))
        lines.append(_tf('| Pickle-Dateien (.pkl/.bin) | {_v0} | {_v1} |', _v0=len(pickle_files), _v1=_t('❌ Unsichere Deserialisierung möglich') if pickle_files else _t('✅ Keine')))
        lines.append(_tf('| Config-Dateien | {_v0} | ℹ️ |', _v0=len(config_files)))
        lines.append("")
        
        # Check auto_map
        needs_remote_code = False
        for cf in config_files:
            if cf.name == 'config.json':
                try:
                    import json as json_mod
                    config_data = json_mod.loads(cf.read_text())
                    auto_map = config_data.get("auto_map", {})
                    if auto_map:
                        needs_remote_code = True
                        lines.append(_tf('### auto_map in config.json'))
                        lines.append(f"")
                        lines.append(_tf('Dieses Modell definiert custom Code-Klassen:'))
                        lines.append(f"")
                        for key, value in auto_map.items():
                            lines.append(f"- `{key}`: `{value}`")
                        lines.append(f"")
                        lines.append(_tf('**→ `trust_remote_code=True` ist erforderlich für dieses Modell.**'))
                        lines.append(f"")
                    else:
                        lines.append(_tf('✅ **Kein `auto_map` in config.json** — Modell nutzt native vLLM-Architektur.'))
                        lines.append(_tf('   `trust_remote_code` kann deaktiviert werden.'))
                        lines.append(f"")
                except Exception:
                    pass
        
        # Variables for the risk assessment
        all_findings = []
        network_findings = []
        found_urls = set()
        
        if py_files:
            # 2. Static analysis
            progress(0.3, desc=_t("🔬 Statische Code-Analyse..."))
            lines.append(_t("## 2. Statische Code-Analyse"))
            lines.append("")
            
            for pf in py_files:
                findings = _scan_file_static(pf)
                all_findings.extend(findings)
            
            if not all_findings:
                lines.append(_t("✅ **Keine verdächtigen Patterns in Python-Dateien gefunden.**"))
                lines.append("")
            else:
                # Group by severity
                critical = [f for f in all_findings if f["severity"] == "critical"]
                high = [f for f in all_findings if f["severity"] == "high"]
                medium = [f for f in all_findings if f["severity"] == "medium"]
                
                if critical:
                    lines.append(f"### ❌ Kritisch ({len(critical)} Funde)")
                    lines.append("")
                    lines.append(_t("| Datei | Zeile | Pattern | Beschreibung | Code |"))
                    lines.append("|-------|-------|---------|-------------|------|")
                    for f in critical:
                        lines.append(f"| {f['file']} | {f['line']} | `{f['pattern']}` | {f['description']} | `{f['code'][:60]}` |")
                    lines.append("")
                
                if high:
                    lines.append(f"### ⚠️ Hoch ({len(high)} Funde)")
                    lines.append("")
                    lines.append(_t("| Datei | Zeile | Pattern | Beschreibung | Code |"))
                    lines.append("|-------|-------|---------|-------------|------|")
                    for f in high:
                        lines.append(f"| {f['file']} | {f['line']} | `{f['pattern']}` | {f['description']} | `{f['code'][:60]}` |")
                    lines.append("")
                
                if medium:
                    lines.append(_tf('### ℹ️ Mittel ({_v0} Funde)', _v0=len(medium)))
                    lines.append("")
                    lines.append(_t("| Datei | Zeile | Pattern | Beschreibung |"))
                    lines.append("|-------|-------|---------|-------------|")
                    for f in medium:
                        lines.append(f"| {f['file']} | {f['line']} | `{f['pattern']}` | {f['description']} |")
                    lines.append("")
            
            # 3. Network/exfiltration analysis
            progress(0.5, desc=_t("🌐 Netzwerk- & Exfiltrations-Analyse..."))
            lines.append(_t("## 3. Netzwerk- & Datenausleitung"))
            lines.append("")
            
            network_findings = [f for f in all_findings if f["severity"] in ("critical", "high") and 
                              any(kw in f["description"].lower() for kw in ["http", "netzwerk", "socket", "ftp", "ssh", "e-mail", "datenausleitung"])]
            
            if network_findings:
                lines.append(_tf('⚠️ **{_v0} potenzielle Netzwerkzugriffe gefunden:**', _v0=len(network_findings)))
                lines.append("")
                for f in network_findings:
                    lines.append(f"- **{f['file']}:{f['line']}** — {f['description']}: `{f['code'][:80]}`")
                lines.append("")
                lines.append(_t("Diese Stellen könnten Daten an externe Server senden. Manuell prüfen!"))
                lines.append("")
            else:
                lines.append(_t("✅ **Keine Netzwerk-Exfiltrations-Patterns gefunden.**"))
                lines.append("")
            
            # 4. External URLs/domains in the code
            progress(0.6, desc=_t("🔗 URL-Analyse..."))
            lines.append(_t("## 4. Externe URLs & Domains im Code"))
            lines.append("")
            
            url_pattern = re.compile(r'https?://[^\s"\'\)>\]]+')
            found_urls = set()
            for pf in py_files:
                try:
                    content = pf.read_text(errors='replace')
                    for line_num, line in enumerate(content.split('\n'), 1):
                        if line.strip().startswith('#'):
                            continue
                        for url_match in url_pattern.finditer(line):
                            url = url_match.group(0).rstrip('.,;:')
                            # Filter out known harmless URLs
                            if not any(safe in url for safe in ['huggingface.co', 'github.com', 'pytorch.org', 
                                        'python.org', 'numpy.org', 'sphinx', 'readthedocs', 'arxiv.org',
                                        'doi.org', 'creativecommons.org', 'apache.org', 'opensource.org']):
                                found_urls.add((pf.name, line_num, url))
                except Exception:
                    pass
            
            if found_urls:
                lines.append(_tf('⚠️ **{_v0} externe URLs gefunden (ohne bekannte sichere Domains):**', _v0=len(found_urls)))
                lines.append("")
                lines.append(_t("| Datei | Zeile | URL |"))
                lines.append("|-------|-------|-----|")
                for fname, lnum, url in sorted(found_urls):
                    lines.append(f"| {fname} | {lnum} | `{url[:80]}` |")
                lines.append("")
            else:
                lines.append(_t("✅ **Keine verdächtigen externen URLs gefunden.**"))
                lines.append("")
            
            # 5. List the Python files
            lines.append(_t("## 5. Python-Dateien im Repository"))
            lines.append("")
            for pf in sorted(py_files):
                try:
                    size = pf.stat().st_size
                    line_count = len(pf.read_text(errors='replace').split('\n'))
                    rel_path = pf.relative_to(cache_path)
                    has_issues = any(f["file"] == pf.name for f in all_findings)
                    icon = "⚠️" if has_issues else "✅"
                    lines.append(_tf('- {icon} `{rel_path}` ({line_count} Zeilen, {_v0:.1f} KB)', icon=icon, rel_path=rel_path, line_count=line_count, _v0=size/1024))
                except Exception:
                    lines.append(f"- ❓ `{pf.name}`")
            lines.append("")
        else:
            lines.append(_t("## 2-5. Code-Analyse"))
            lines.append("")
            lines.append(_t("✅ **Keine Python-Dateien im Repository** — kein Remote-Code-Risiko."))
            lines.append("")
        
        # 6. Pickle files
        if pickle_files:
            lines.append(_t("## 6. Pickle-Dateien (unsichere Deserialisierung)"))
            lines.append("")
            lines.append(_t("❌ **Pickle-Dateien können beim Laden beliebigen Code ausführen!**"))
            lines.append("")
            for pf in pickle_files:
                size_mb = pf.stat().st_size / (1024*1024)
                lines.append(f"- ❌ `{pf.name}` ({size_mb:.1f} MB)")
            lines.append("")
            lines.append(_t("Empfehlung: Modell mit SafeTensors-Format bevorzugen."))
            lines.append("")
        
        # 7. Risk assessment
        progress(0.9, desc=_t("📊 Risikoeinschätzung..."))
        lines.append("---")
        lines.append("")
        lines.append(_t("## Risikoeinschätzung"))
        lines.append("")
        
        critical_count = len([f for f in all_findings if f["severity"] == "critical"])
        high_count = len([f for f in all_findings if f["severity"] == "high"])
        has_pickle = len(pickle_files) > 0
        has_network = len(network_findings) > 0
        has_urls = len(found_urls) > 0
        
        if critical_count > 0 or (has_network and has_urls):
            risk_level = "HOCH"
            risk_icon = "🔴"
            risk_color = "kritisch"
        elif high_count > 0 or has_pickle or has_network:
            risk_level = "MITTEL"
            risk_icon = "🟡"
            risk_color = _t("erhöht")
        elif py_files and needs_remote_code:
            risk_level = "NIEDRIG-MITTEL"
            risk_icon = "🟡"
            risk_color = _t("akzeptabel mit Vorsicht")
        elif py_files:
            risk_level = "NIEDRIG"
            risk_icon = "🟢"
            risk_color = "gering"
        else:
            risk_level = "MINIMAL"
            risk_icon = "🟢"
            risk_color = "sehr gering"
        
        lines.append(f"### {risk_icon} Gesamtrisiko: **{risk_level}** ({risk_color})")
        lines.append("")
        
        # Summary
        lines.append("| Kategorie | Bewertung |")
        lines.append("|-----------|-----------|")
        lines.append(_tf('| Remote Code erforderlich | {_v0} |', _v0=_t('Ja (auto_map vorhanden)') if needs_remote_code else _t('Nein — trust_remote_code kann AUS bleiben')))
        lines.append(_tf('| Python-Dateien | {_v0} Dateien |', _v0=len(py_files)))
        lines.append(f"| Kritische Funde | {critical_count} |")
        lines.append(f"| Hohe Funde | {high_count} |")
        lines.append(_tf('| Netzwerk-/Exfiltrations-Risiko | {_v0} |', _v0=_t('⚠️ Ja') if has_network else _t('✅ Nein')))
        lines.append(_tf('| Externe URLs | {_v0} |', _v0=_tf('⚠️ {_v1} gefunden', _v1=len(found_urls)) if has_urls else _t('✅ Keine')))
        lines.append(_tf('| Pickle-Dateien | {_v0} |', _v0=_tf('❌ {_v1} Dateien', _v1=len(pickle_files)) if has_pickle else _t('✅ Keine (SafeTensors)')))
        lines.append(f"| Gewichtsformat | {'✅ SafeTensors' if safetensor_files else _t('⚠️ Kein SafeTensors')} |")
        lines.append("")
        
        # Recommendations
        lines.append("### Empfehlungen")
        lines.append("")
        if not needs_remote_code and not py_files:
            lines.append(_t("- ✅ `trust_remote_code` kann sicher deaktiviert werden"))
        elif not needs_remote_code:
            lines.append(_t("- ✅ `trust_remote_code` kann vermutlich deaktiviert werden (kein auto_map)"))
            lines.append(_t("- ℹ️ Python-Dateien sind vorhanden, werden aber ohne trust_remote_code nicht ausgeführt"))
        else:
            lines.append(_t("- ⚠️ `trust_remote_code` ist erforderlich für dieses Modell"))
            if critical_count > 0:
                lines.append(_t("- ❌ **Kritische Funde: Manuell prüfen vor dem Laden!**"))
            if has_network:
                lines.append(_t("- ⚠️ Netzwerkzugriffe im Code: Prüfen ob legitim (z.B. Modell-Download) oder verdächtig"))
            if has_urls:
                lines.append(_t("- ⚠️ Externe URLs prüfen: Sind die Ziele vertrauenswürdig?"))
            lines.append(_t("- ℹ️ Container läuft im Docker-Netzwerk ohne direkten Internetzugang (NAT)"))
        
        if has_pickle:
            lines.append(_t("- ❌ Pickle-Dateien vermeiden: SafeTensors-Version des Modells bevorzugen"))
        
        lines.append("")
        lines.append("---")
        lines.append(_tf('*Statische Analyse — kein Ersatz für manuelle Code-Review. Verschleierter Code (base64, eval) kann unentdeckt bleiben.*'))
        
        progress(1.0, desc=_t("✅ Analyse abgeschlossen"))
        return "\n".join(lines)
    
    # ==========================================================================
    # Cache management functions
    # ==========================================================================
    
    def get_cache_overview() -> str:
        """Returns an overview of the model cache."""
        stats = cache_mgr.get_cache_stats()
        models = cache_mgr.get_cached_models()
        
        lines = ["═" * 60]
        lines.append(_t("          📦 HuggingFace Modell-Cache"))
        lines.append("═" * 60)
        lines.append("")
        lines.append(_tf('📁 Cache-Verzeichnis: {_v0}', _v0=stats['cache_dir']))
        lines.append(_tf('💾 Gesamtgröße: {_v0}', _v0=stats['total_size_str']))
        lines.append(_tf('📊 Anzahl Modelle: {_v0}', _v0=stats['model_count']))
        lines.append("")
        lines.append("─" * 60)
        lines.append(_t("Gecachte Modelle:"))
        lines.append("─" * 60)
        
        if not models:
            lines.append(_t("  (Keine Modelle im Cache)"))
        else:
            for model in models:
                # Check whether the model is in use
                in_use = any(
                    m.hf_model_id == model.model_id 
                    for m in config_mgr.get_all_models()
                )
                use_marker = _t(" [IN VERWENDUNG]") if in_use else ""
                
                lines.append(f"\n  📦 {model.model_id}{use_marker}")
                lines.append(_tf('      Größe: {model.size_str}', model=model))
                lines.append(_tf('      Zuletzt verwendet: {_v0}', _v0=model.last_accessed.strftime('%Y-%m-%d %H:%M')))
        
        lines.append("")
        lines.append("═" * 60)
        return "\n".join(lines)
    
    def get_cache_table() -> List[List]:
        """Returns the cache data for the table."""
        models = cache_mgr.get_cached_models()
        rows = []
        for model in models:
            in_use = any(
                m.hf_model_id == model.model_id 
                for m in config_mgr.get_all_models()
            )
            status = _t("🟢 In Verwendung") if in_use else _t("⚪ Nicht verwendet")
            rows.append([
                model.model_id,
                model.size_str,
                model.last_accessed.strftime('%Y-%m-%d %H:%M'),
                status
            ])
        return rows
    
    def get_cached_model_choices() -> List[str]:
        """Returns the list of cached model IDs."""
        return [m.model_id for m in cache_mgr.get_cached_models()]
    
    def delete_cached_model(model_id: str) -> Tuple[str, List[List], str]:
        """Deletes a model from the cache."""
        if not model_id:
            return _t("❌ Kein Modell ausgewählt"), get_cache_table(), get_cache_overview()
        
        # Check whether the model is in use
        in_use = any(
            m.hf_model_id == model_id and m.status == "running"
            for m in config_mgr.get_all_models()
        )
        if in_use:
            return _tf("❌ Modell '{model_id}' wird aktuell verwendet. Erst stoppen!", model_id=model_id), get_cache_table(), get_cache_overview()
        
        success, msg = cache_mgr.delete_model(model_id)
        msg = _tl(msg)
        return f"{'✅' if success else '❌'} {msg}", get_cache_table(), get_cache_overview()
    
    def clear_unused_cache() -> Tuple[str, List[List], str]:
        """Deletes every unused model from the cache."""
        models = cache_mgr.get_cached_models()
        used_models = {m.hf_model_id for m in config_mgr.get_all_models()}
        
        deleted = []
        errors = []
        freed_bytes = 0
        
        for model in models:
            if model.model_id not in used_models:
                success, msg = cache_mgr.delete_model(model.model_id)
                if success:
                    deleted.append(model.model_id)
                    freed_bytes += model.size_bytes
                else:
                    errors.append(f"{model.model_id}: {msg}")
        
        if not deleted and not errors:
            result = _t("ℹ️ Keine unbenutzten Modelle gefunden")
        elif deleted:
            freed_str = f"{freed_bytes / (1024**3):.1f} GB" if freed_bytes >= 1024**3 else f"{freed_bytes / (1024**2):.1f} MB"
            result = _tf('✅ {_v0} Modelle gelöscht ({freed_str} freigegeben)', _v0=len(deleted), freed_str=freed_str)
            if errors:
                result += _tf('\n⚠️ {_v0} Fehler', _v0=len(errors))
        else:
            result = _tf('❌ Fehler beim Löschen: {_v0}', _v0=', '.join(errors))
        
        return result, get_cache_table(), get_cache_overview()
    
    def clear_all_cache() -> Tuple[str, List[List], str]:
        """Deletes the entire cache."""
        # Check whether any models are running
        running = [m for m in config_mgr.get_all_models() if m.status == "running"]
        if running:
            return _tf('❌ Bitte erst alle Modelle stoppen ({_v0} laufend)', _v0=len(running)), get_cache_table(), get_cache_overview()
        
        success, msg = cache_mgr.clear_cache()
        msg = _tl(msg)
        return f"{'✅' if success else '❌'} {msg}", get_cache_table(), get_cache_overview()
    
    def check_model_in_cache(model_id: str) -> str:
        """Checks whether a model is in the cache and shows the details."""
        if not model_id:
            return _t("")
        
        model_id = model_id.strip()
        if cache_mgr.is_model_cached(model_id):
            size = cache_mgr.get_model_cache_size(model_id)
            size_str = f"{size / (1024**3):.1f} GB" if size >= 1024**3 else f"{size / (1024**2):.1f} MB"
            return _tf('✅ Im Cache vorhanden ({size_str})', size_str=size_str)
        return _t("⚪ Nicht im Cache (wird beim Start heruntergeladen)")
    
    # ==========================================================================
    # Energy monitor functions
    # ==========================================================================
    
    def get_energy_status() -> str:
        """Returns the current energy status."""
        lines = []
        
        # Current power
        current_power = energy_mgr.get_current_power()
        total_power = sum(current_power.values()) if current_power else 0
        
        lines.append(_tf('⚡ **Aktueller Verbrauch: {total_power:.0f} W**', total_power=total_power))
        lines.append("")
        
        # Power per model
        model_power = energy_mgr.get_power_by_model()
        if model_power:
            lines.append(_t("**Verbrauch nach Modell:**"))
            for model, (watts, gpus) in sorted(model_power.items(), key=lambda x: -x[1][0]):
                gpu_str = ", ".join(str(g) for g in gpus)
                pct = (watts / total_power * 100) if total_power > 0 else 0
                bar_len = int(pct / 5)
                bar = "█" * bar_len + "░" * (20 - bar_len)
                lines.append(f"  {model} (GPU {gpu_str}): {watts:.0f} W [{bar}] {pct:.0f}%")
        
        lines.append("")
        
        # Token counts
        token_counts = energy_mgr.get_current_tokens()
        # Omni models export no token counters. They are reported as a dash
        # rather than 0 - otherwise a missing counter reads like "no traffic".
        #
        omni_running = [mo.name for mo in config_mgr.get_all_models()
                        if model_uses_omni_runtime(mo) and _is_model_running(mo)]
        if token_counts or omni_running:
            lines.append(_t("**Token-Zähler (seit Container-Start):**"))
            for model, counts in (token_counts or {}).items():
                total = counts["prompt"] + counts["generation"]
                lines.append(_tf('  {model}: {total:,} Tokens (Prompt: {_v0:,}, Gen: {_v1:,})', model=model, total=total, _v0=counts['prompt'], _v1=counts['generation']))
            for name in omni_running:
                if name not in (token_counts or {}):
                    lines.append(_tf('  {name}: – (Omni-Runtime exportiert keine Token-Metriken)', name=name))
        
        lines.append("")
        
        # Session status
        if energy_mgr.current_session:
            session = energy_mgr.current_session
            duration = session.duration_seconds / 60
            energy = session.total_energy_wh
            lines.append(_tf('🔴 **Aktive Session:** {session.name}', session=session))
            lines.append(_tf('   Laufzeit: {duration:.1f} min | Energie: {energy:.1f} Wh', duration=duration, energy=energy))
        else:
            lines.append(_t("⚪ Keine aktive Session"))
        
        return "\n".join(lines)
    
    def get_power_plot_data() -> dict:
        """Prepares the power data for plotting."""
        import pandas as pd
        
        timestamps, gpu_data = energy_mgr.get_power_history_for_plot(minutes=10)
        
        if not timestamps or not gpu_data:
            # Return empty data
            return pd.DataFrame({"Zeit": [], "GPU": [], "Watt": []})
        
        # Prepare the data for a line plot
        rows = []
        for gpu_id, powers in gpu_data.items():
            # GPU names with their model assignment
            model_name = None
            for model in config_mgr.get_all_models():
                if model.status == "running" and gpu_id in model.gpu_ids:
                    model_name = model.name
                    break
            
            label = f"GPU {gpu_id}" if not model_name else f"GPU {gpu_id} ({model_name})"
            
            for i, (ts, power) in enumerate(zip(timestamps[-len(powers):], powers)):
                rows.append({"Zeit": ts, "GPU": label, "Watt": power})
        
        return pd.DataFrame(rows)
    
    def start_benchmark_session(name: str) -> Tuple[str, str]:
        """Starts a new benchmark session."""
        if not name or not name.strip():
            name = f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        result = _tl(energy_mgr.start_session(name.strip()))
        return result, get_energy_status()
    
    def stop_benchmark_session() -> Tuple[str, str, str]:
        """Stops the current session and shows a summary."""
        msg, session = energy_mgr.stop_session()
        msg = _tl(msg)
        
        if not session:
            return msg, get_energy_status(), ""
        
        # Build the summary
        summary = energy_mgr.get_session_summary(session)
        
        lines = [
            f"## Session: {summary['name']}",
            "",
            _tf('**Dauer:** {_v0:.1f} Minuten', _v0=summary['duration_min']),
            f"**Gesamtenergie:** {summary['total_energy_wh']:.2f} Wh",
            _tf('**Durchschnittliche Leistung:** {_v0:.0f} W', _v0=summary['avg_power_w']),
            "",
            f"**Tokens:** {summary['total_tokens']:,}",
            f"  - Prompt: {summary['total_prompt_tokens']:,}",
            f"  - Generation: {summary['total_generation_tokens']:,}",
            "",
        ]
        
        if summary['wh_per_1k_tokens']:
            lines.append(_tf('**Effizienz:** {_v0:.3f} Wh / 1k Tokens', _v0=summary['wh_per_1k_tokens']))
        else:
            lines.append(_t("**Effizienz:** Keine Tokens verarbeitet"))
        
        lines.append("")
        lines.append(_t("**Tokens nach Modell:**"))
        for model, delta in summary['token_delta_by_model'].items():
            total = delta['prompt'] + delta['generation']
            lines.append(f"  - {model}: {total:,} Tokens")
        # Report Omni models without token metrics explicitly as a dash
        for mo in config_mgr.get_all_models():
            if model_uses_omni_runtime(mo) and mo.name not in summary['token_delta_by_model']:
                lines.append(_tf('  - {mo.name}: – (Omni-Runtime exportiert keine Token-Metriken)', mo=mo))
        
        return msg, get_energy_status(), "\n".join(lines)
    
    def export_session_csv() -> Tuple[str, Optional[str]]:
        """Exports the last session as CSV and returns the path for download."""
        if not energy_mgr.completed_sessions:
            return _t("❌ Keine abgeschlossenen Sessions vorhanden"), None
        
        session = energy_mgr.completed_sessions[-1]
        csv_content = energy_mgr.export_session_csv(session)
        
        # Save the CSV file
        filename = f"benchmark_{session.name}_{session.start_time.strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = CONFIG_DIR / "exports" / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(csv_content)
        
        return _tf('✅ Exportiert: {filename}', filename=filename), str(filepath)
    
    def get_completed_sessions_table() -> List[List]:
        """Returns the completed sessions as a table."""
        rows = []
        for session in reversed(energy_mgr.completed_sessions[-10:]):  # last 10
            summary = energy_mgr.get_session_summary(session)
            rows.append([
                session.name,
                session.start_time.strftime("%Y-%m-%d %H:%M"),
                f"{summary['duration_min']:.1f} min",
                f"{summary['total_energy_wh']:.2f} Wh",
                f"{summary['total_tokens']:,}",
                f"{summary['wh_per_1k_tokens']:.3f}" if summary['wh_per_1k_tokens'] else "—"
            ])
        return rows
    
    # =========================================================================
    # Marking of AI-generated content
    # =========================================================================

    WM_MODE_LABELS = {
        "off": _t("Aus: Ausgaben werden nicht markiert"),
        "strict": _t("Strikt: jede Ausgabe wird markiert, ohne Ausnahme"),
        "managed": _t("Verwaltet: markiert, temperature 0 und freigegebene Aliase bleiben möglich"),
    }

    def _wm_models() -> List:
        """Models that produce synthetic content (text, audio, images)."""
        kinds = WATERMARK_TEXT_TYPES + WATERMARK_AUDIO_TYPES + ("image_generation",)
        return [m for m in config_mgr.get_all_models() if m.model_type in kinds]

    def wm_model_choices() -> List[str]:
        return [m.name for m in _wm_models()
                if m.model_type in WATERMARK_TEXT_TYPES + WATERMARK_AUDIO_TYPES]

    def _wm_counter_text(model) -> str:
        if not _is_model_running(model):
            return _t("gestoppt")
        counts = docker_mgr.read_watermark_counters(model)
        if counts is None:
            return _t("läuft, Zähler nicht lesbar")
        if not counts:
            return _t("❌ läuft OHNE Wasserzeichen: Modell neu starten")
        text = _tf("markiert {a} · übersprungen {b} · ohne {c}",
                   a=counts.get("watermarked", 0), b=counts.get("skipped", 0),
                   c=counts.get("not_watermarked", 0))
        if counts.get("skipped", 0) > 0 and watermark_mode(model) == "strict":
            text = "⚠️ " + text
        return text

    def wm_overview_rows() -> List[List]:
        """One row per public name: what happens to its output and who may use it."""
        rows = []
        cfg = config_mgr.config
        for model in _wm_models():
            type_label = _t(MODEL_TYPES.get(model.model_type, model.model_type))
            if model.model_type in WATERMARK_TEXT_TYPES:
                counter = _wm_counter_text(model) if model_watermark_active(model, cfg) else (
                    _t("läuft") if _is_model_running(model) else _t("gestoppt"))
                level, _msg = watermark_image_check(docker_mgr.resolve_model_image(model))
                if model_watermark_active(model, cfg) and level == "block":
                    counter = _t("❌ vLLM-Version zu alt: startet nicht")
                for name, mode in watermark_alias_modes(model, cfg):
                    belongs = "" if name == model.name else model.name
                    if mode == "strict":
                        effect, who = _t("✅ markiert, erzwungen"), _t("alle Keys")
                    elif mode == "managed":
                        effect, who = _t("✅ markiert (außer bei temperature 0)"), _t("alle Keys")
                    elif mode == "exempt":
                        effect = _t("⚠️ Ausnahme: NICHT markiert")
                        who = _t("nur Keys, die diesen Alias ausdrücklich nennen")
                    else:
                        effect, who = _t("— nicht markiert"), _t("alle Keys")
                    rows.append([name, belongs, type_label, effect, who,
                                 counter if name == model.name else ""])
            elif model.model_type in WATERMARK_AUDIO_TYPES:
                if model_audio_watermark_active(model):
                    effect = _t("✅ Audio markiert")
                    who = _t("alle Direkt-Keys; Client kann die Markierung pro Anfrage abwählen")
                else:
                    effect, who = _t("— nicht markiert"), _t("alle Direkt-Keys")
                rows.append([model.name, "", type_label, effect, who,
                             _t("läuft") if _is_model_running(model) else _t("gestoppt")])
            else:
                rows.append([model.name, "", type_label, _t("— nicht markierbar (Bilder)"),
                             _t("alle Direkt-Keys"),
                             _t("läuft") if _is_model_running(model) else _t("gestoppt")])
        return rows

    def wm_status_md() -> str:
        cfg = config_mgr.config
        profile = active_watermark_profile(cfg)
        lines = []
        if profile:
            retired = sum(1 for p in cfg.watermark_profiles if p.get("retired_at"))
            lines.append(_tf("**Schlüsselprofil:** `{pid}` ({algo}), angelegt {created}. Frühere Profile: {n}.",
                             pid=profile["id"], created=profile["created_at"][:10], n=retired,
                             algo=WATERMARK_ALGORITHMS.get(profile["algorithm"], {}).get("label", profile["algorithm"])))
        else:
            lines.append(_t("**Schlüsselprofil:** noch keines. Es wird angelegt, sobald das erste Modell markiert wird."))
        url = docker_mgr.watermark_detector_url()
        if url:
            try:
                with urllib.request.urlopen(url + "/health", timeout=5) as resp:
                    health = json.loads(resp.read())
                lines.append(_tf("**Detektor:** läuft, {n} Prüfung(en) bereit, {u} nicht verfügbar.",
                                 n=len(health.get("tests", [])), u=len(health.get("unavailable", []))))
            except Exception:
                lines.append(_t("**Detektor:** Container läuft, antwortet aber noch nicht."))
        else:
            lines.append(_t("**Detektor:** gestoppt."))
        if cfg.watermark_detection_public:
            host = cfg.https_hostname or "<host>"
            lines.append(_tf("**Öffentliche Prüfung:** an, `https://{host}/watermark/detect` ({n} Prüf-Keys).",
                             host=host, n=len(cfg.detection_keys)))
        else:
            lines.append(_t("**Öffentliche Prüfung:** aus. Der Detektor ist nur hier im Manager nutzbar."))
        lines.append(_tf("**Untergrenze temperature:** {t} im Modus Strikt (0 = keine Untergrenze).",
                         t=cfg.watermark_min_temperature))
        return "\n\n".join(lines)

    def _recreate_litellm_if_running() -> None:
        """Regenerates the LiteLLM config and recreates the container if it runs.

        A recreate (not a restart) is needed when marking is switched on or
        off, because the policy mounts and the callback setting change.
        """
        update_litellm_config()
        try:
            container = docker_mgr.client.containers.get("litellm-proxy")
        except Exception:
            return
        if container.status == "running":
            docker_mgr.start_litellm(LITELLM_CONFIG, config_mgr.config.litellm_api_key,
                                     config_mgr.config.http_direct_access, config_mgr.config.db_password)

    def _refresh_detector_if_running() -> None:
        update_litellm_config()
        if docker_mgr.watermark_detector_url():
            docker_mgr.start_watermark_detector(config_mgr.get_all_models())

    def wm_load_mode(model_name: str):
        model = config_mgr.get_model(model_name) if model_name else None
        mode = watermark_mode(model) if model else "off"
        return WM_MODE_LABELS[mode]

    def wm_set_mode(model_name: str, mode_label: str):
        """Sets the marking mode of a model and applies it (restart if running)."""
        def out(msg):
            return msg, wm_overview_rows(), wm_status_md()
        model = config_mgr.get_model(model_name) if model_name else None
        if not model:
            return out(_t("❌ Kein Modell ausgewählt"))
        mode = next((k for k, v in WM_MODE_LABELS.items() if v == mode_label), None)
        if mode is None:
            return out(_t("❌ Bitte einen Modus wählen"))
        if mode == watermark_mode(model) and mode == (getattr(model, "watermark_mode", "off") or "off"):
            return out(_t("ℹ️ Modus unverändert"))
        probe = ModelConfig.from_dict({**model.to_dict(), "watermark_mode": mode})
        err = validate_watermark_settings(probe, config_mgr.config)
        if err:
            return out(_tf("❌ {_v0}", _v0=_tl(err)))
        if mode != "off":
            level, msg = watermark_image_check(docker_mgr.resolve_model_image(probe))
            if level == "block":
                return out(_tf("❌ {_v0}", _v0=_tl(msg)))
        notes = []
        if mode != "off" and model.model_type in WATERMARK_TEXT_TYPES \
                and active_watermark_profile(config_mgr.config) is None:
            profile = create_watermark_profile(config_mgr.config)
            notes.append(_tf("Schlüsselprofil `{pid}` angelegt.", pid=profile["id"]))
        was_running = _is_model_running(model)
        config_mgr.update_model(model_name, watermark_mode=mode)
        config_mgr.save()
        if was_running:
            stop_model(model_name)
            start_msg = start_model(model_name)[0]
            notes.append(_tf("Modell neu gestartet: {_v0}", _v0=start_msg))
        else:
            notes.append(_t("Das Modell läuft nicht. Der Modus gilt ab dem nächsten Start."))
        _recreate_litellm_if_running()
        update_caddy_config()
        if docker_mgr.watermark_detector_url():
            docker_mgr.start_watermark_detector(config_mgr.get_all_models())
        if mode != "off" and model.model_type in WATERMARK_AUDIO_TYPES:
            notes.append(_t("Hinweis: Das Omni-Image muss das Paket `audioseal` enthalten. "
                            "Ein Client kann die Audio-Markierung pro Anfrage abwählen."))
        level, msg = watermark_image_check(docker_mgr.resolve_model_image(probe)) if mode != "off" else ("", "")
        if level == "warn":
            notes.append("⚠️ " + _tl(msg))
        head = _tf("✅ '{name}': {mode}", name=model_name, mode=WM_MODE_LABELS[mode])
        return out(head + "\n" + "\n".join(notes))

    def wm_rotate_key(confirmed: bool):
        if not confirmed:
            return _t("❌ Bitte die Rotation zuerst bestätigen"), wm_overview_rows(), wm_status_md()
        cfg = config_mgr.config
        if active_watermark_profile(cfg) is None:
            return _t("❌ Es gibt noch kein Schlüsselprofil"), wm_overview_rows(), wm_status_md()
        profile = create_watermark_profile(cfg)
        config_mgr.save()
        running = [m.name for m in config_mgr.get_all_models()
                   if model_watermark_active(m, cfg) and _is_model_running(m)]
        _refresh_detector_if_running()
        msg = _tf("✅ Neues Schlüsselprofil `{pid}`. Das alte bleibt für die Prüfung erhalten.", pid=profile["id"])
        if running:
            msg += "\n" + _tf("⚠️ Diese Modelle laufen noch mit dem alten Schlüssel und müssen neu gestartet werden: {names}",
                              names=", ".join(running))
        return msg, wm_overview_rows(), wm_status_md()

    def wm_save_settings(min_temperature, operator: str, contact: str, significance, min_tokens):
        cfg = config_mgr.config
        operator = (operator or "").strip()
        contact = (contact or "").strip()
        if re.search(r'[`{}"\\\n\r]', operator + contact):
            return _t("❌ Betreibername und Kontakt dürfen keine Anführungszeichen, Klammern oder Zeilenumbrüche enthalten"), wm_status_md()
        try:
            min_temperature = float(min_temperature)
            significance = float(significance)
            min_tokens = int(min_tokens)
        except (TypeError, ValueError):
            return _t("❌ Bitte gültige Zahlen eingeben"), wm_status_md()
        if not (0 <= min_temperature <= 1) or not (0 < significance < 0.5) or min_tokens < 1:
            return _t("❌ Werte außerhalb des zulässigen Bereichs"), wm_status_md()
        cfg.watermark_min_temperature = min_temperature
        cfg.watermark_operator_name = operator
        cfg.watermark_contact = contact
        cfg.watermark_significance = significance
        cfg.watermark_min_tokens = min_tokens
        config_mgr.save()
        _refresh_detector_if_running()
        return _t("✅ Einstellungen gespeichert"), wm_status_md()

    def wm_start_detector():
        models = config_mgr.get_all_models()
        if not any(p.get("models") for p in config_mgr.config.watermark_profiles):
            return _t("❌ Noch kein markiertes Modell wurde gestartet. Es gibt nichts zu prüfen."), wm_status_md()
        update_litellm_config()
        missing = [m.name for m in models if model_watermark_active(m, config_mgr.config)
                   and not (watermark_tokenizer_dir(m.name) / "digest.txt").exists()]
        ok, msg = docker_mgr.start_watermark_detector(models)
        text = f"{'✅' if ok else '❌'} {_tl(msg)}"
        if missing:
            text += "\n" + _tf("⚠️ Tokenizer noch nicht im Modell-Cache: {names}. Nach dem ersten Modellstart den Detektor erneut starten.",
                               names=", ".join(missing))
        return text, wm_status_md()

    def wm_stop_detector():
        docker_mgr.stop_watermark_detector()
        return _t("✅ Detektor gestoppt"), wm_status_md()

    def _wm_detect(text: str, model: str = "", debug: bool = False) -> dict:
        url = docker_mgr.watermark_detector_url()
        if not url:
            return {"error": "not_running"}
        payload = {"text": text}
        if model:
            payload["model"] = model
        req = urllib.request.Request(
            url + "/detect" + ("?debug=1" if debug else ""), data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "X-WM-Debug-Secret": config_mgr.config.watermark_debug_secret})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except Exception as e:
            return {"error": str(e)}

    WM_VERDICTS = {
        "watermarked": _t("✅ Wasserzeichen erkannt"),
        "not_detected": _t("— kein Wasserzeichen erkannt"),
        "too_short": _t("⚠️ Text zu kurz für eine Aussage"),
        "no_target": _t("❌ Kein Prüfziel für dieses Modell"),
    }

    def wm_check_text(text: str) -> str:
        if not text or not text.strip():
            return _t("❌ Bitte einen Text eingeben")
        result = _wm_detect(text, debug=True)
        if result.get("error") == "not_running":
            return _t("❌ Der Detektor läuft nicht")
        if "error" in result:
            return _tf("❌ Prüfung fehlgeschlagen: {e}", e=result["error"])
        lines = ["### " + WM_VERDICTS.get(result.get("verdict"), str(result.get("verdict")))]
        if "p_value_adjusted" in result:
            best = result.get("best_match", {})
            lines.append(_tf("Korrigierter p-Wert: {p:.2e} (Schwelle {s}), {n} Prüfung(en), {t} Token bewertet.",
                             p=result["p_value_adjusted"], s=result["significance"],
                             n=result["tests"], t=best.get("tokens_scored", 0)))
            lines.append(_tf("Beste Übereinstimmung: {models}, Profil `{pid}`.",
                             models=", ".join(best.get("models", [])), pid=best.get("profile", "")))
        lines.append(_t("*Statistischer Test. „Nicht erkannt“ bedeutet nicht, dass ein Mensch den Text geschrieben hat: "
                        "kurze, bearbeitete oder sehr vorhersehbare Texte tragen zu wenig Signal.*"))
        return "\n\n".join(lines)

    def wm_keys_table(reveal_secrets: bool = False) -> List[List]:
        rows = []
        for entry in config_mgr.config.detection_keys:
            limit = int(entry.get("rpm_limit", 0) or 0)
            rows.append([entry.get("name", ""), entry.get("contact", ""),
                         _mask_secret(entry.get("key", ""), reveal=reveal_secrets),
                         str(limit) if limit > 0 else _t("unbegrenzt"), entry.get("created_at", "")[:10]])
        return rows

    def wm_add_key(name: str, contact: str, rpm_limit):
        name = (name or "").strip()
        if not name:
            return _t("❌ Name ist erforderlich"), wm_keys_table(), ""
        if any(k.get("name") == name for k in config_mgr.config.detection_keys):
            return _tf("❌ Prüf-Key '{name}' existiert bereits", name=name), wm_keys_table(), ""
        try:
            limit = max(0, int(rpm_limit))
        except (TypeError, ValueError):
            limit = config_mgr.config.watermark_detection_rpm
        key = f"sk-det-{secrets.token_hex(20)}"
        config_mgr.config.detection_keys.append({
            "name": name, "contact": (contact or "").strip(), "key": key, "rpm_limit": limit,
            "created_at": datetime.now().isoformat(timespec="seconds")})
        config_mgr.save()
        _refresh_detector_if_running()
        update_caddy_config()
        return _tf("✅ Prüf-Key für '{name}' erstellt. Er wird nur jetzt vollständig angezeigt.", name=name), wm_keys_table(), key

    def wm_delete_key(name: str):
        name = (name or "").strip()
        keys = config_mgr.config.detection_keys
        if not any(k.get("name") == name for k in keys):
            return _tf("❌ Prüf-Key '{name}' nicht gefunden", name=name), wm_keys_table()
        config_mgr.config.detection_keys = [k for k in keys if k.get("name") != name]
        config_mgr.save()
        _refresh_detector_if_running()
        update_caddy_config()
        return _tf("✅ Prüf-Key '{name}' gelöscht", name=name), wm_keys_table()

    def wm_toggle_public(enabled: bool):
        cfg = config_mgr.config
        if enabled and not cfg.https_hostname:
            return _t("❌ HTTPS ist nicht eingerichtet. Die öffentliche Prüfung braucht Caddy."), wm_status_md()
        cfg.watermark_detection_public = bool(enabled)
        config_mgr.save()
        update_caddy_config()
        if enabled and not docker_mgr.watermark_detector_url():
            return _t("⚠️ Öffentliche Prüfung eingeschaltet, aber der Detektor läuft nicht. Bitte starten."), wm_status_md()
        return (_t("✅ Öffentliche Prüfung eingeschaltet") if enabled
                else _t("✅ Öffentliche Prüfung ausgeschaltet")), wm_status_md()

    def wm_run_selftest(model_name: str, progress=gr.Progress()) -> str:
        """Generates text with the model and checks that the detector finds the
        watermark in it - and does not find one in human-written reference text."""
        model = config_mgr.get_model(model_name) if model_name else None
        if not model or not model_watermark_active(model, config_mgr.config):
            return _t("❌ Bitte ein markiertes Text-Modell wählen")
        if not _is_model_running(model):
            return _t("❌ Das Modell läuft nicht")
        if not docker_mgr.watermark_detector_url():
            return _t("❌ Der Detektor läuft nicht")
        base_url, served = _get_model_api_url(model_name)
        if not base_url:
            return _t("❌ Das Modell ist nicht erreichbar")
        detected = short = failed = 0
        tokens = []
        prompts = WATERMARK_SELFTEST_PROMPTS
        for i, prompt in enumerate(prompts):
            progress(i / (len(prompts) + 1), desc=_tf("Erzeuge Text {i} von {n}", i=i + 1, n=len(prompts)))
            body = {"model": served, "max_tokens": 350, "temperature": 0.8,
                    "messages": [{"role": "user", "content": prompt}]}
            try:
                req = urllib.request.Request(base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as resp:
                    text = json.loads(resp.read())["choices"][0]["message"].get("content") or ""
            except Exception:
                failed += 1
                continue
            result = _wm_detect(text, model=model_name)
            if result.get("verdict") == "watermarked":
                detected += 1
            elif result.get("verdict") == "too_short":
                short += 1
            tokens.append(result.get("best_match", {}).get("tokens_scored", 0))
        progress(len(prompts) / (len(prompts) + 1), desc=_t("Prüfe Vergleichstexte"))
        false_hits = sum(1 for text in WATERMARK_REFERENCE_TEXTS
                         if _wm_detect(text, model=model_name).get("verdict") == "watermarked")
        generated = len(prompts) - failed
        entry = {
            "time": datetime.now().isoformat(timespec="seconds"), "model": model_name,
            "profile": config_mgr.config.watermark_active_profile,
            "image": docker_mgr.resolve_model_image(model).image,
            "generated": generated, "detected": detected, "too_short": short, "failed": failed,
            "reference_texts": len(WATERMARK_REFERENCE_TEXTS), "false_hits": false_hits,
            "median_tokens": sorted(tokens)[len(tokens) // 2] if tokens else 0,
        }
        config_mgr.config.watermark_selftests = (config_mgr.config.watermark_selftests + [entry])[-20:]
        config_mgr.save()
        lines = [_tf("### Selbsttest '{name}'", name=model_name),
                 _tf("Erkannt: **{d} von {g}** erzeugten Texten (zu kurz: {s}, Erzeugung fehlgeschlagen: {f}).",
                     d=detected, g=generated, s=short, f=failed),
                 _tf("Falsche Treffer: **{h} von {r}** von Menschen geschriebenen Vergleichstexten.",
                     h=false_hits, r=len(WATERMARK_REFERENCE_TEXTS))]
        if generated and detected / generated < 0.9:
            lines.append(_t("⚠️ Erkennungsrate unter 90 %. Mögliche Ursachen: sehr niedrige temperature, "
                            "kurze Antworten, Detektor mit altem Schlüssel."))
        if false_hits:
            lines.append(_t("❌ Der Detektor meldet Wasserzeichen in Texten ohne Wasserzeichen. Bitte Schwelle prüfen."))
        lines.append(_t("*Der Test zeigt, dass Markierung und Erkennung zusammenpassen. Eine Fehlerrate im "
                        "Promille-Bereich lässt sich mit so wenigen Texten nicht belegen.*"))
        return "\n\n".join(lines)

    def wm_build_report() -> str:
        """English evidence report: what is marked, how, and how it was checked."""
        cfg = config_mgr.config
        profile = active_watermark_profile(cfg)
        out = ["# Marking of AI-generated content - evidence report", "",
               f"Generated: {datetime.now().isoformat(timespec='seconds')}  ",
               f"GPU LLM Manager {__version__}  ",
               f"Operator: {cfg.watermark_operator_name or '-'}", "",
               "## Method", "",
               "- Text: statistical watermark embedded by vLLM while sampling "
               f"({WATERMARK_ALGORITHMS.get(profile['algorithm'], {}).get('label', '-') if profile else '-'}).",
               "- Audio: AudioSeal watermark applied by vLLM-Omni after generation.",
               "- Responses routed through LiteLLM carry `x-ai-generated` and `x-ai-watermarked` headers.",
               f"- Active key profile: `{profile['id'] if profile else '-'}` "
               f"(retired profiles kept for detection: {sum(1 for p in cfg.watermark_profiles if p.get('retired_at'))}). "
               "Keys are not part of this report.", "",
               "## Models", "",
               "| Public name | Belongs to | Type | Mode | Image | Counters |", "|---|---|---|---|---|---|"]
        for model in _wm_models():
            image = docker_mgr.resolve_model_image(model).image
            if model.model_type in WATERMARK_TEXT_TYPES:
                counts = docker_mgr.read_watermark_counters(model) if _is_model_running(model) else None
                ctext = ", ".join(f"{k}={v}" for k, v in sorted((counts or {}).items())) or "-"
                for name, mode in watermark_alias_modes(model, cfg):
                    out.append(f"| {name} | {'' if name == model.name else model.name} | {model.model_type} | "
                               f"{mode} | {image} | {ctext if name == model.name else ''} |")
            else:
                mode = "strict (audio)" if model_audio_watermark_active(model) else "off"
                out.append(f"| {model.name} | | {model.model_type} | {mode} | {image} | - |")
        out += ["", "Modes: `strict` = enforced by vLLM, no opt-out; `managed` = marked, opt-out only through "
                "exempt aliases; `exempt` = alias without watermark, usable only with a key that lists it; "
                "`off` = not marked.", "",
                "## Detection", "",
                f"- Significance level (after Bonferroni correction): {cfg.watermark_significance}",
                f"- Minimum scored tokens: {cfg.watermark_min_tokens}",
                f"- Public endpoint: {'yes' if cfg.watermark_detection_public else 'no'}; "
                f"detection keys issued: {len(cfg.detection_keys)}",
                f"- How to request a key: {cfg.watermark_contact or '-'}", "",
                "## Self-tests", ""]
        if cfg.watermark_selftests:
            out += ["| Time | Model | Profile | Detected | Too short | False hits | Median tokens |",
                    "|---|---|---|---|---|---|---|"]
            for t in cfg.watermark_selftests[-10:]:
                out.append(f"| {t['time']} | {t['model']} | {t['profile']} | {t['detected']}/{t['generated']} | "
                           f"{t['too_short']} | {t['false_hits']}/{t['reference_texts']} | {t['median_tokens']} |")
        else:
            out.append("No self-test has been run yet.")
        out += ["", "## Known limits", "",
                "- Images are not marked.",
                "- Audio: a client of a direct route can opt out per request; vLLM-Omni has no enforcement.",
                "- Greedy decoding (temperature 0, top_k 1, beam search) cannot carry a text watermark. "
                "In strict mode the policy lifts such requests to the configured temperature floor; "
                "in managed mode they stay possible and are counted as `skipped`.",
                "- Short, heavily edited, translated or low-entropy text (code, structured output) may not be detectable.",
                "- Anyone with access to the host or the Docker network can reach vLLM directly.", ""]
        return "\n".join(out)

    def wm_export_report() -> Tuple[str, Optional[str]]:
        filename = f"watermark-report-{datetime.now():%Y%m%d-%H%M%S}.md"
        filepath = CONFIG_DIR / "exports" / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(wm_build_report(), encoding="utf-8")
        return _tf('✅ Exportiert: {filename}', filename=filename), str(filepath)

    # ==========================================================================
    # UI layout
    # ==========================================================================
    
    with gr.Blocks(
        title="LLM Manager"
    ) as app:
        _GRADIO_MODULE.HTML(_i18n_lang_switch_html(lang))  # already language-dependent - do not translate
        
        # CSS for Gradio
        gr.HTML("""
        <style>
        .container { max-width: 1400px; margin: auto; }
        footer { display: none !important; }
        </style>
        """)
        
        gr.Markdown(_tf('\n        # 🚀 LLM Manager\n        \n        Verwalten Sie LLM-Deployments auf Ihrem GPU-System.\n        **{_v0}** | Treiber: {_v1}\n        \n        ---\n        ', _v0=gpu_discovery.get_system_summary(), _v1=gpu_discovery.gpus[0].driver_version if gpu_discovery.gpus else 'N/A'))
        
        # Global reveal toggle: temporarily shows secrets (API keys, passwords)
        # in clear text. Visible across all tabs. The state is NOT persistent -
        # every page reload masks them again (default False).
        with gr.Row():
            reveal_secrets_toggle = gr.Checkbox(
                label="🔓 Secrets im Klartext anzeigen (nur für Admin — bei Screenshots/Demos deaktiviert lassen)",
                value=False,
                container=True,
                scale=1,
            )
        # Note: the checkbox itself holds the reveal state. It is passed directly
        # to the refresh handlers as an input (no separate gr.State needed - that
        # avoids type conflicts in the mixed output array).
        
        with gr.Tabs():
            # ==================================================================
            # Tab: status
            # ==================================================================
            with gr.Tab("📊 Status", id="status"):
                with gr.Row():
                    with gr.Column(scale=1):
                        status_display = gr.Textbox(
                            label="GPU & Modelle",
                            value=refresh_status(),
                            lines=30,
                            max_lines=45,
                            interactive=False,
                            buttons=["copy"]
                        )
                    with gr.Column(scale=1):
                        infra_display = gr.Textbox(
                            label="Infrastruktur & Netzwerk",
                            value=get_infra_status(),
                            lines=30,
                            max_lines=45,
                            interactive=False,
                            buttons=["copy"]
                        )
                with gr.Row():
                    refresh_btn = gr.Button("🔄 Aktualisieren", variant="secondary")
                    restore_btn = gr.Button("🔁 Alles wiederherstellen (nach Reboot)", variant="primary")
                
                restore_output = gr.Textbox(
                    label="Wiederherstellungs-Log",
                    lines=15,
                    max_lines=25,
                    interactive=False,
                    visible=False
                )
                
                refresh_btn.click(fn=refresh_status, inputs=reveal_secrets_toggle, outputs=status_display).then(
                    fn=get_infra_status, inputs=reveal_secrets_toggle, outputs=infra_display)
                
                def run_restore():
                    log, table, status = restore_after_reboot()
                    return gr.update(visible=True, value=log), status, get_infra_status()
                
                restore_btn.click(
                    fn=run_restore,
                    outputs=[restore_output, status_display, infra_display]
                )
            
            # ==================================================================
            # Tab: energy monitor
            # ==================================================================
            with gr.Tab("⚡ Energie-Monitor", id="energy"):
                gr.Markdown("### GPU-Energieverbrauch & Token-Effizienz")
                gr.Markdown("""
                Überwacht den Stromverbrauch aller GPUs in Echtzeit und berechnet die Energieeffizienz 
                (Wh pro 1000 Tokens). Ideal für Benchmarks bei isolierter Last.
                """)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        # Live status
                        energy_status = gr.Markdown(value=get_energy_status())
                        energy_refresh_btn = gr.Button("🔄 Aktualisieren", size="sm")
                    
                    with gr.Column(scale=1):
                        # Session control
                        gr.Markdown("#### 📋 Benchmark-Session")
                        session_name_input = gr.Textbox(
                            label="Session-Name",
                            placeholder="z.B. llama70b_8gpu_load100",
                            info="Leer = automatischer Name"
                        )
                        with gr.Row():
                            session_start_btn = gr.Button("▶️ Session starten", variant="primary")
                            session_stop_btn = gr.Button("⏹️ Session beenden", variant="stop")
                        session_result = gr.Textbox(label="Status", interactive=False, lines=1)
                
                gr.Markdown("---")
                
                # Power plot
                gr.Markdown("#### 📈 Leistungsverlauf (letzte 10 Minuten)")
                power_plot = gr.LinePlot(
                    value=get_power_plot_data(),
                    x="Zeit",
                    y="Watt",
                    color="GPU",
                    title="GPU-Leistung über Zeit",
                    height=300
                )
                plot_refresh_btn = gr.Button("🔄 Plot aktualisieren", size="sm")
                
                # Auto-refresh (every 5 seconds)
                auto_refresh = gr.Timer(value=5, active=True)
                
                gr.Markdown("---")
                
                # Session summary
                with gr.Accordion("📊 Letzte Session-Zusammenfassung", open=False):
                    session_summary = gr.Markdown(value="*Noch keine Session beendet*")
                
                # Completed sessions
                with gr.Accordion("📜 Abgeschlossene Sessions", open=False):
                    sessions_table = gr.Dataframe(
                        headers=["Name", "Start", "Dauer", "Energie", "Tokens", "Wh/1k Tokens"],
                        value=get_completed_sessions_table(),
                        interactive=False,
                        wrap=True
                    )
                    with gr.Row():
                        sessions_refresh_btn = gr.Button("🔄 Aktualisieren", size="sm")
                        export_csv_btn = gr.Button("📥 Letzte Session als CSV", size="sm")
                    export_result = gr.Textbox(label="Export-Status", interactive=False, lines=1)
                    export_file = gr.File(label="Download", visible=True)
                
                # Event handlers for the energy tab
                energy_refresh_btn.click(fn=get_energy_status, outputs=energy_status)
                plot_refresh_btn.click(fn=get_power_plot_data, outputs=power_plot)
                
                auto_refresh.tick(fn=get_energy_status, outputs=energy_status)
                auto_refresh.tick(fn=get_power_plot_data, outputs=power_plot)
                
                session_start_btn.click(
                    fn=start_benchmark_session,
                    inputs=session_name_input,
                    outputs=[session_result, energy_status]
                )
                
                session_stop_btn.click(
                    fn=stop_benchmark_session,
                    outputs=[session_result, energy_status, session_summary]
                )
                
                sessions_refresh_btn.click(fn=get_completed_sessions_table, outputs=sessions_table)
                
                export_csv_btn.click(fn=export_session_csv, outputs=[export_result, export_file])
            
            # ==================================================================
            # Tab: add model
            # ==================================================================
            with gr.Tab("➕ Modell hinzufügen", id="add"):
                gr.Markdown("### Neues LLM-Modell konfigurieren")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        add_name = gr.Textbox(
                            label="Interner Name",
                            placeholder="z.B. llama-405b",
                            info="Nur Kleinbuchstaben, Zahlen, Bindestriche"
                        )
                        add_hf_model = gr.Textbox(
                            label="HuggingFace Model ID",
                            placeholder="z.B. meta-llama/Llama-3.1-405B-Instruct",
                            info="Vollständige Model ID von HuggingFace"
                        )
                    
                    with gr.Column(scale=1):
                        free_gpus = config_mgr.get_free_gpus()
                        # GPU selection: show type + VRAM when the GPUs are mixed
                        if gpu_discovery.is_heterogeneous:
                            gpu_choices = [f"{gpu.index}" for gpu in gpu_discovery.gpus]
                            gpu_info_str = " | ".join(
                                f"GPU{gpu.index}:{gpu.short_name}({gpu.memory_gb}GB)"
                                for gpu in gpu_discovery.gpus
                            )
                            gpu_label_info = _tf('Verschiedene GPUs — bei TP>1 gilt kleinster VRAM | {gpu_info_str}', gpu_info_str=gpu_info_str)
                        else:
                            gpu_choices = [str(gpu.index) for gpu in gpu_discovery.gpus]
                            gpu_label_info = _tf('Tensor Parallel Size = Anzahl GPUs | {_v0}', _v0=_tl(gpu_discovery.get_system_summary()))
                        
                        add_gpus = gr.CheckboxGroup(
                            choices=gpu_choices,
                            value=[str(g) for g in free_gpus[:2]] if len(free_gpus) >= 2 else [],
                            label=_tf('GPUs auswählen (Frei: {free_gpus})', free_gpus=free_gpus),
                            info=gpu_label_info
                        )
                        
                        # MIG instance selection (can be refreshed dynamically)
                        def get_mig_choices():
                            """Returns the currently free MIG instances as dropdown choices."""
                            choices = []
                            if mig_mgr.is_mig_supported():
                                free_mig = mig_mgr.get_free_instances(config_mgr)
                                for inst in free_mig:
                                    choices.append(f"MIG {inst.device_id} — {inst.profile} ({inst.memory_gb} GB)")
                            return choices if choices else [_t("(Keine MIG-Instanzen verfügbar)")]
                        
                        with gr.Row():
                            add_mig_device = gr.Dropdown(
                                label="Oder: MIG-Instanz (statt ganze GPUs)",
                                choices=get_mig_choices(),
                                value=None,
                                info="MIG-Instanz wählen für kleine Modelle. Leer lassen = ganze GPU(s) oben nutzen.",
                                interactive=True,
                                scale=4
                            )
                            mig_refresh_add_btn = gr.Button("🔄", size="sm", scale=0)
                        
                        def refresh_mig_dropdown():
                            choices = get_mig_choices()
                            return gr.update(choices=choices, value=None)
                        
                        mig_refresh_add_btn.click(
                            fn=refresh_mig_dropdown,
                            outputs=add_mig_device
                        )
                
                with gr.Row():
                    add_quant = gr.Dropdown(
                        choices=["auto", "fp8", "none", "awq", "gptq"],
                        value="auto",
                        label="Quantisierung",
                        info="auto = aus Modell-Config (empfohlen für bereits quantisierte Modelle wie *-FP8)"
                    )
                    add_max_len = gr.Number(
                        label="Max Model Length",
                        value=32768,
                        minimum=1024,
                        info="Maximale Kontext-Länge (z.B. 32768, 131072, 200000)"
                    )
                
                add_extra = gr.Textbox(
                    label="Extra vLLM Argumente (optional)",
                    placeholder="z.B. --kv-cache-dtype fp8 --enable-expert-parallel",
                    value="",
                    lines=3,
                    info="Zusätzliche Kommandozeilenargumente für vLLM Server."
                )
                
                add_extra_env = gr.Textbox(
                    label="Extra Umgebungsvariablen (optional)",
                    placeholder="VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8=1\nVLLM_MOE_DP_CHUNK_SIZE=512",
                    value="",
                    lines=3,
                    info="KEY=VALUE pro Zeile. Werden als Container-Env-Vars gesetzt."
                )
                
                add_chat_template = gr.Textbox(
                    label="Chat-Template (optional)",
                    placeholder="Leer lassen für Auto-Erkennung",
                    value="",
                    lines=4,
                    info="Nur bei Bedarf: Jinja2-Template hier einfügen. Leer = automatische Erkennung aus tokenizer_config.json"
                )
                
                add_litellm_extra = gr.Textbox(
                    label="LiteLLM Extra-Parameter (optional, YAML)",
                    placeholder="extra_body:\n  thinking:\n    type: disabled",
                    value="",
                    lines=4,
                    info="Zusätzliche Parameter für LiteLLM (z.B. extra_body, extra_headers). YAML-Format."
                )
                
                add_litellm_aliases = gr.Textbox(
                    label="LiteLLM-Aliase (optional, YAML)",
                    placeholder=("- name: llm3-med\n"
                                 "  params:\n"
                                 "    temperature: 1.0\n"
                                 "  extra_body:\n"
                                 "    chat_template_kwargs:\n"
                                 "      enable_thinking: true\n"
                                 "      reasoning_effort: medium"),
                    value="",
                    lines=6,
                    info=("Zusätzliche LiteLLM-Namen mit fest gebundenen Parameter-Bündeln. "
                          "YAML-Liste mit 'name' (Pflicht), optional 'params' und 'extra_body'. "
                          "Jeder Alias wird für jede Replica erzeugt. Ein Alias mit dem Namen "
                          "des Modells selbst ersetzt dessen Basiseintrag.")
                )
                
                add_model_type = gr.Dropdown(
                    label="Modell-Typ",
                    choices=[(_t(v), v) for v in MODEL_TYPES.values()],
                    value=MODEL_TYPES["chat"],
                    info="Bestimmt Default-Argumente, Routing und API-Endpunkte"
                )
                
                add_vllm_version = gr.Dropdown(
                    label="vLLM-Version (optional)",
                    choices=[""] + get_available_vllm_versions() + get_available_vllm_omni_versions(),
                    value="",
                    allow_custom_value=True,
                    info=("Docker-Tag, z.B. v0.27.0. Leer = globaler Default. Bei Omni-Modellen "
                          "(TTS/Bildgenerierung) bezeichnet der Wert den vllm-omni-Tag.")
                )
                
                add_image_override = gr.Textbox(
                    label="Docker Image Override (optional)",
                    placeholder="z.B. my-registry/custom-vllm:latest",
                    value="",
                    info="Leer = automatisch (Standard-Image, ggf. mit Rezept-Build). Eigenes Image überschreibt alles."
                )
                
                add_host_port = gr.Number(
                    label="Host-Port (optional)",
                    value=0,
                    precision=0,
                    info="0 = automatisch. Für WebSocket/Direkt-Modelle wird ein freier Port ab 8100 zugewiesen."
                )
                add_replicas = gr.Slider(minimum=1, maximum=8, value=1, step=1, label="Replicas",
                    info="Anzahl paralleler Container für Load Balancing (1 = kein LB)")
                add_open_access = gr.Checkbox(label="🔓 Open Access (beliebiger Bearer-Key)", value=False,
                    info="Route /open/<n>/v1/* — nur Chat/Vision/Embedding/Reranker")
                add_deploy_config = gr.Dropdown(
                    label="Omni Deploy-Config (nur für TTS/Omni-Modelle)",
                    choices=[(_t(v), v) for v in OMNI_DEPLOY_CONFIGS.values()],
                    value="(Keine — manuell in Extra Args)",
                    info="vLLM-Omni Modell-Konfiguration"
                )
                add_trust_remote_code = gr.Checkbox(
                    label="🔓 Trust Remote Code",
                    value=False,
                    info="⚠️ Sicherheitsrisiko: Erlaubt Ausführung von Python-Code aus dem HF-Repository. Nur aktivieren für Modelle mit custom Code (z.B. Omni/TTS). Standard-LLMs (Llama, Qwen, Mistral) brauchen das NICHT."
                )
                
                add_result = gr.Textbox(label="Ergebnis", interactive=False, visible=True)
                with gr.Row():
                    add_btn = gr.Button("➕ Modell hinzufügen", variant="primary", size="lg", scale=3)
                    add_clear_btn = gr.Button("🧹 Felder leeren", variant="secondary", size="lg", scale=1)
            
            # ==================================================================
            # Tab: manage models
            # ==================================================================
            with gr.Tab("🎛️ Verwalten", id="manage"):
                gr.Markdown("### Modelle starten, stoppen und löschen")
                
                models_table = gr.Dataframe(
                    headers=["Name", "Model ID", "Typ", "GPUs", "vLLM", "Status", "Endpoint (Base-URL)"],
                    value=get_models_table(),
                    interactive=False,
                    wrap=True,
                    column_widths=["9%", "18%", "9%", "7%", "11%", "11%", "35%"]
                )
                
                refresh_table_btn = gr.Button("🔄 Tabelle aktualisieren", size="sm")
                
                gr.Markdown("---")
                
                with gr.Row():
                    manage_dropdown = gr.Dropdown(
                        choices=get_model_choices(),
                        label="Modell auswählen",
                        interactive=True,
                        scale=2
                    )
                    refresh_dropdown_btn = gr.Button("🔄", size="sm", scale=0)
                
                with gr.Row():
                    start_btn = gr.Button("▶️ Starten", variant="primary")
                    stop_btn = gr.Button("⏹️ Stoppen", variant="secondary")
                    delete_btn = gr.Button("🗑️ Löschen", variant="stop")
                
                manage_result = gr.Textbox(label="Ergebnis", interactive=False)
                
                with gr.Accordion("✏️ Parameter bearbeiten", open=False):
                    gr.Markdown("""
                    Ändern Sie die Parameter und klicken Sie auf **Speichern & Neustarten**.
                    Das Modell wird automatisch neu gestartet falls es läuft.
                    """)
                    
                    edit_max_len = gr.Textbox(
                        label="Max Model Length",
                        placeholder="32768",
                        info="Maximale Kontext-Länge"
                    )
                    
                    edit_extra_args = gr.Textbox(
                        label="Extra vLLM Argumente",
                        placeholder="z.B. --kv-cache-dtype fp8 --enable-expert-parallel",
                        lines=3,
                        info="Zusätzliche Kommandozeilenargumente für vLLM Server."
                    )
                    
                    edit_extra_env = gr.Textbox(
                        label="Extra Umgebungsvariablen",
                        placeholder="VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8=1\nVLLM_MOE_DP_CHUNK_SIZE=512",
                        lines=3,
                        info="KEY=VALUE pro Zeile. Werden als Container-Env-Vars gesetzt."
                    )
                    
                    edit_chat_template = gr.Textbox(
                        label="Chat-Template",
                        placeholder="Leer = Auto-Erkennung",
                        lines=4,
                        info="Jinja2-Template (nur bei Bedarf)"
                    )
                    
                    edit_litellm_extra = gr.Textbox(
                        label="LiteLLM Extra-Parameter (YAML)",
                        placeholder="extra_body:\n  thinking:\n    type: disabled",
                        lines=4,
                        info="Zusätzliche Parameter für LiteLLM (z.B. extra_body)"
                    )
                    
                    edit_litellm_aliases = gr.Textbox(
                        label="LiteLLM-Aliase (YAML)",
                        placeholder=("- name: llm3-med\n"
                                     "  params:\n"
                                     "    temperature: 1.0\n"
                                     "  extra_body:\n"
                                     "    chat_template_kwargs:\n"
                                     "      enable_thinking: true"),
                        lines=6,
                        info=("Zusätzliche LiteLLM-Namen mit fest gebundenen Parameter-Bündeln "
                              "(je Alias ein Eintrag pro Replica)")
                    )
                    
                    edit_model_type = gr.Dropdown(
                        label="Modell-Typ",
                        choices=[(_t(v), v) for v in MODEL_TYPES.values()],
                        value=MODEL_TYPES["chat"],
                        info="Bestimmt Routing, API-Endpunkte und Default-Argumente"
                    )
                    
                    edit_vllm_version = gr.Dropdown(
                        label="vLLM-Version (optional)",
                        choices=[""] + get_available_vllm_versions() + get_available_vllm_omni_versions(),
                        value="",
                        allow_custom_value=True,
                        info="Docker-Tag, z.B. v0.27.0. Leer = globaler Default."
                    )
                    
                    edit_image_override = gr.Textbox(
                        label="Docker Image Override",
                        placeholder="Leer = automatisch",
                        info="Eigenes Docker-Image (überschreibt Standard+Rezept)"
                    )
                    
                    edit_replicas = gr.Slider(minimum=1, maximum=8, value=1, step=1, label="Replicas",
                        info="Anzahl paralleler Container für Load Balancing")
                    edit_open_access = gr.Checkbox(label="🔓 Open Access (beliebiger Bearer-Key)", value=False,
                        info="Nur für Chat/Vision/Embedding/Reranker")
                    edit_deploy_config = gr.Dropdown(
                        label="Omni Deploy-Config",
                        choices=[(_t(v), v) for v in OMNI_DEPLOY_CONFIGS.values()],
                        value="(Keine — manuell in Extra Args)",
                        info="vLLM-Omni Modell-Konfiguration (nur für TTS/Omni)"
                    )
                    edit_trust_remote_code = gr.Checkbox(
                        label="🔓 Trust Remote Code",
                        value=True,
                        info="⚠️ Sicherheitsrisiko: Erlaubt Ausführung von Python-Code aus dem HF-Repository"
                    )
                    edit_save_btn = gr.Button("💾 Speichern & Neustarten", variant="primary")
                
                with gr.Accordion("📥 Download-Monitor", open=True):
                    gr.Markdown("""
                    Zeigt den Download- und Lade-Status aller Modell-Container.
                    Große Modelle können mehrere Stunden zum Herunterladen benötigen.
                    """)
                    download_status_display = gr.Textbox(
                        label="Status",
                        value=get_download_status(),
                        lines=18,
                        max_lines=25,
                        interactive=False
                    )
                    with gr.Row():
                        refresh_download_btn = gr.Button("🔄 Aktualisieren", variant="secondary")
                    
                    refresh_download_btn.click(fn=get_download_status, outputs=download_status_display)
                
                with gr.Accordion("📜 Container Logs", open=False):
                    logs_display = gr.Textbox(
                        label="Logs",
                        lines=15,
                        max_lines=25,
                        interactive=False
                    )
                    logs_btn = gr.Button("Logs laden")
            
            # ==================================================================
            # Tab: MIG partition management
            # ==================================================================
            with gr.Tab("🔲 MIG", id="mig"):
                gr.Markdown("### MIG-Partitionsverwaltung (Multi-Instance GPU)")
                gr.Markdown("""
                Teilen Sie eine GPU in mehrere isolierte Instanzen auf. 
                Kleine Modelle (4B–13B) brauchen keine ganze B200 mit 180 GB — 
                eine 23 GB oder 45 GB MIG-Partition reicht.
                """)
                
                mig_overview = gr.Textbox(
                    label="GPU-Übersicht",
                    value=_tl(mig_mgr.get_mig_overview(config_mgr)),
                    lines=18,
                    max_lines=30,
                    interactive=False
                )
                
                mig_refresh_btn = gr.Button("🔄 Aktualisieren", size="sm")
                
                gr.Markdown("---")
                gr.Markdown("### MIG-Konfiguration ändern")
                
                if not mig_mgr.is_mig_supported():
                    gr.Markdown("⚠️ Keine MIG-fähigen GPUs erkannt. MIG erfordert NVIDIA Ampere+ (A100, H100, B200, ...).")
                else:
                    with gr.Row():
                        mig_gpu_select = gr.Dropdown(
                            label="GPU auswählen",
                            choices=[f"GPU {gpu.index} ({gpu.short_name})" for gpu in gpu_discovery.gpus],
                            info="Auf welcher GPU soll MIG konfiguriert werden?"
                        )
                        mig_action = gr.Radio(
                            label="Aktion",
                            choices=[(_t(a), a) for a in ["MIG aktivieren", "MIG deaktivieren", "Partitionen erstellen", "Partitionen löschen"]],
                            value="Partitionen erstellen"
                        )
                    
                    mig_preset = gr.Dropdown(
                        label="Partitions-Preset",
                        choices=[_t("GPU auswählen für verfügbare Presets")],
                        value=None,
                        info="Wird automatisch aktualisiert wenn eine GPU ausgewählt wird"
                    )
                    
                    def update_mig_presets(gpu_selection: str):
                        """Refreshes the MIG presets based on the selected GPU."""
                        if not gpu_selection:
                            return gr.update(choices=[_t("Bitte GPU auswählen")], value=None)
                        gpu_match = re.match(r'GPU (\d+)', gpu_selection)
                        if not gpu_match:
                            return gr.update(choices=[_t("Ungültige GPU")], value=None)
                        gpu_idx = int(gpu_match.group(1))
                        presets = get_mig_presets_for_gpu(gpu_idx)
                        if not presets:
                            return gr.update(choices=[_t("Keine MIG-Profile verfügbar (MIG nicht aktiv?)")], value=None)
                        labels = [p["label"] for p in presets]
                        return gr.update(choices=labels, value=labels[0] if labels else None)
                    
                    mig_gpu_select.change(fn=update_mig_presets, inputs=mig_gpu_select, outputs=mig_preset)
                    
                    gr.Markdown("""
                    ⚠️ **Achtung:** 
                    - MIG aktivieren/deaktivieren erfordert GPU-Reset — **alle Container auf dieser GPU werden gestoppt!**
                    - MIG und Tensor Parallelism (TP>1) sind **nicht kombinierbar**
                    - MIG-Konfiguration geht bei Reboot verloren → "Konfiguration speichern" nutzen
                    """)
                    
                    with gr.Row():
                        mig_apply_btn = gr.Button("🔧 Anwenden", variant="primary")
                        mig_save_btn = gr.Button("💾 Konfiguration speichern", variant="secondary")
                    
                    mig_result = gr.Textbox(label="Ergebnis", interactive=False, lines=4)
                    
                    def apply_mig_action(gpu_selection: str, action: str, preset_label: str) -> Tuple[str, str]:
                        """Performs a MIG action."""
                        if not gpu_selection:
                            return _t("❌ Keine GPU ausgewählt"), _tl(mig_mgr.get_mig_overview(config_mgr))
                        
                        # Extract the GPU index from the selection
                        gpu_match = re.match(r'GPU (\d+)', gpu_selection)
                        if not gpu_match:
                            return _t("❌ Ungültige GPU-Auswahl"), _tl(mig_mgr.get_mig_overview(config_mgr))
                        gpu_idx = int(gpu_match.group(1))
                        
                        if action == "MIG aktivieren":
                            # Check whether containers are running on this GPU
                            affected = []
                            for model in config_mgr.get_all_models():
                                if gpu_idx in model.gpu_ids and not model.mig_device:
                                    if _is_model_running(model):
                                        affected.append(model.name)
                            
                            if affected:
                                # Stop the containers
                                for name in affected:
                                    docker_mgr.stop_container(name)
                                    config_mgr.update_model(name, status="stopped")
                            
                            ok, msg = mig_mgr.enable_mig(gpu_idx)
                            if ok:
                                mig_mgr.save_mig_config(CONFIG_DIR)
                            result = f"{'✅' if ok else '❌'} {_tl(msg)}"
                            if affected:
                                result += f"\n⚠️ Gestoppte Container: {', '.join(affected)}"
                            return result, _tl(mig_mgr.get_mig_overview(config_mgr))
                        
                        elif action == "MIG deaktivieren":
                            # Check whether MIG models are running on this GPU
                            affected = []
                            for model in config_mgr.get_all_models():
                                if model.mig_device and model.mig_device.startswith(f"{gpu_idx}:"):
                                    if _is_model_running(model):
                                        affected.append(model.name)
                                        replicas = max(1, getattr(model, "replicas", 1))
                                        for rn in _get_replica_names(model.name, replicas):
                                            docker_mgr.stop_container(rn)
                                        config_mgr.update_model(model.name, status="stopped")
                            
                            ok, msg = mig_mgr.disable_mig(gpu_idx)
                            if ok:
                                mig_mgr.save_mig_config(CONFIG_DIR)
                            result = f"{'✅' if ok else '❌'} {_tl(msg)}"
                            if affected:
                                result += f"\n⚠️ Gestoppte Container: {', '.join(affected)}"
                            return result, _tl(mig_mgr.get_mig_overview(config_mgr))
                        
                        elif action == "Partitionen erstellen":
                            # Parse the profiles out of the dynamically generated preset label
                            presets = get_mig_presets_for_gpu(gpu_idx)
                            profiles = None
                            for preset in presets:
                                if preset["label"] == preset_label:
                                    profiles = preset["profiles"]
                                    break
                            
                            if not profiles:
                                return _t("❌ Unbekanntes Preset. Bitte GPU erneut auswählen um Presets zu aktualisieren."), _tl(mig_mgr.get_mig_overview(config_mgr))
                            
                            # Check whether MIG is active
                            status = mig_mgr.get_mig_status(gpu_idx)
                            if not status["enabled"]:
                                return _t("❌ MIG ist auf dieser GPU nicht aktiviert. Bitte zuerst 'MIG aktivieren'."), _tl(mig_mgr.get_mig_overview(config_mgr))
                            
                            ok, msg = mig_mgr.create_instances(gpu_idx, profiles)
                            if ok:
                                mig_mgr.save_mig_config(CONFIG_DIR)
                            return f"{'✅' if ok else '❌'} {_tl(msg)}", _tl(mig_mgr.get_mig_overview(config_mgr))
                        
                        elif action == "Partitionen löschen":
                            # Check for running containers
                            affected = []
                            for model in config_mgr.get_all_models():
                                if model.mig_device and model.mig_device.startswith(f"{gpu_idx}:"):
                                    if _is_model_running(model):
                                        affected.append(model.name)
                                        replicas = max(1, getattr(model, "replicas", 1))
                                        for rn in _get_replica_names(model.name, replicas):
                                            docker_mgr.stop_container(rn)
                                        config_mgr.update_model(model.name, status="stopped")
                            
                            ok, msg = mig_mgr.destroy_instances(gpu_idx)
                            if ok:
                                mig_mgr.save_mig_config(CONFIG_DIR)
                            result = f"{'✅' if ok else '❌'} {_tl(msg)}"
                            if affected:
                                result += f"\n⚠️ Gestoppte Container: {', '.join(affected)}"
                            return result, _tl(mig_mgr.get_mig_overview(config_mgr))
                        
                        return _t("❌ Unbekannte Aktion"), _tl(mig_mgr.get_mig_overview(config_mgr))
                    
                    def save_mig_config_action() -> str:
                        """Persists the MIG configuration so that it survives a reboot."""
                        try:
                            mig_mgr.save_mig_config(CONFIG_DIR)
                            return _t("✅ MIG-Konfiguration gespeichert (wird beim nächsten Start wiederhergestellt)")
                        except Exception as e:
                            return _tf('❌ Speichern fehlgeschlagen: {e}', e=e)
                    
                    mig_refresh_btn.click(
                        fn=lambda: _tl(mig_mgr.get_mig_overview(config_mgr)),
                        outputs=mig_overview
                    )
                    
                    mig_apply_btn.click(
                        fn=apply_mig_action,
                        inputs=[mig_gpu_select, mig_action, mig_preset],
                        outputs=[mig_result, mig_overview]
                    )
                    
                    mig_save_btn.click(
                        fn=save_mig_config_action,
                        outputs=mig_result
                    )
            
            # ==================================================================
            # Tab: model cache
            # ==================================================================
            with gr.Tab("📦 Modell-Cache", id="cache"):
                gr.Markdown("### HuggingFace Modell-Cache verwalten")
                gr.Markdown("""
                Hier können Sie heruntergeladene Modelle verwalten. Modelle werden beim ersten Start 
                aus dem Internet geladen und lokal gecacht. Große Modelle (z.B. 405B) können mehrere 
                100 GB belegen.
                
                **💡 Tipp:** Unbenutzte Modelle können sicher gelöscht werden - sie werden bei Bedarf 
                automatisch neu heruntergeladen.
                """)
                
                cache_overview = gr.Textbox(
                    label="Cache-Übersicht",
                    value=get_cache_overview(),
                    lines=20,
                    max_lines=30,
                    interactive=False
                )
                
                refresh_cache_btn = gr.Button("🔄 Aktualisieren", variant="secondary")
                
                gr.Markdown("---")
                gr.Markdown("### 📥 Modell vorab herunterladen")
                with gr.Row():
                    predownload_input = gr.Textbox(label="HuggingFace Model ID", placeholder="z.B. moonshotai/Kimi-K2.6", scale=3)
                    predownload_btn = gr.Button("📥 Download starten", variant="primary", scale=1)
                    predownload_progress_btn = gr.Button("📊 Fortschritt", variant="secondary", scale=1)
                predownload_result = gr.Textbox(label="Status", interactive=False, lines=4)
                predownload_btn.click(fn=predownload_model, inputs=predownload_input, outputs=predownload_result)
                predownload_progress_btn.click(fn=predownload_progress, inputs=predownload_input, outputs=predownload_result)
                
                gr.Markdown("---")
                gr.Markdown("### Gecachte Modelle")
                
                cache_table = gr.Dataframe(
                    headers=["Model ID", "Größe", "Zuletzt verwendet", "Status"],
                    value=get_cache_table(),
                    interactive=False,
                    wrap=True,
                    column_widths=["40%", "20%", "25%", "15%"]
                )
                
                gr.Markdown("---")
                gr.Markdown("### Modell aus Cache löschen")
                
                with gr.Row():
                    cache_model_dropdown = gr.Dropdown(
                        choices=get_cached_model_choices(),
                        label="Modell auswählen",
                        interactive=True,
                        scale=3
                    )
                    refresh_cache_dropdown_btn = gr.Button("🔄", size="sm", scale=0)
                
                with gr.Row():
                    delete_cache_btn = gr.Button("🗑️ Ausgewähltes Modell löschen", variant="secondary")
                    delete_unused_btn = gr.Button("🧹 Alle unbenutzten löschen", variant="secondary")
                    delete_all_cache_btn = gr.Button("⚠️ Gesamten Cache löschen", variant="stop")
                
                cache_result = gr.Textbox(label="Ergebnis", interactive=False)
                
                gr.Markdown("---")
                gr.Markdown("### Cache-Status für Modell prüfen")
                gr.Markdown("Geben Sie eine HuggingFace Model ID ein, um zu prüfen ob sie im Cache ist:")
                
                with gr.Row():
                    check_model_input = gr.Textbox(
                        label="Model ID",
                        placeholder="z.B. meta-llama/Llama-3.1-405B-Instruct",
                        scale=3
                    )
                    check_cache_btn = gr.Button("🔍 Prüfen", scale=1)
                
                cache_check_result = gr.Textbox(label="Status", interactive=False)
            
            # ==================================================================
            # Tab: LiteLLM & HTTPS
            # ==================================================================
            with gr.Tab("🌐 LiteLLM & HTTPS", id="network"):
                gr.Markdown("### LiteLLM API Gateway")
                gr.Markdown("Fasst alle Modelle unter einem OpenAI-kompatiblen Endpoint zusammen.")
                
                with gr.Row():
                    http_direct_checkbox = gr.Checkbox(
                        label="🔓 HTTP direkt (Port 4000)",
                        value=config_mgr.config.http_direct_access,
                        info="LiteLLM auch direkt über HTTP erreichbar machen (ohne HTTPS/Caddy)"
                    )
                
                with gr.Row():
                    litellm_start_btn = gr.Button("▶️ LiteLLM starten", variant="primary")
                    litellm_stop_btn = gr.Button("⏹️ LiteLLM stoppen", variant="secondary")
                
                litellm_result = gr.Textbox(label="Ergebnis", interactive=False)
                
                with gr.Accordion("📜 LiteLLM Logs", open=False):
                    litellm_logs = gr.Textbox(lines=12, interactive=False)
                    litellm_logs_btn = gr.Button("Logs laden")
                    litellm_logs_btn.click(fn=lambda: _tl(docker_mgr.get_litellm_logs()), outputs=litellm_logs)
                
                gr.Markdown("---")
                gr.Markdown("### 🔒 HTTPS einrichten")
                gr.Markdown("""
                Verwendet Caddy für automatische SSL-Zertifikate (Let's Encrypt oder Custom ACME).
                
                **Voraussetzungen:**
                - DNS-Eintrag muss auf diesen Server zeigen
                - Ports 80 und 443 müssen von außen erreichbar sein
                
                ⚠️ **Solange HTTPS nicht konfiguriert ist**, können Sie oben die HTTP-Option aktivieren.
                """)
                
                with gr.Row():
                    https_hostname = gr.Textbox(
                        label="Hostname (FQDN)",
                        placeholder="llm.example.com",
                        value=config_mgr.config.https_hostname
                    )
                    https_email = gr.Textbox(
                        label="Admin E-Mail",
                        placeholder="admin@example.com",
                        value=config_mgr.config.https_email
                    )
                
                https_admin_ips = gr.Textbox(
                    label="🔒 Admin-Zugriff nur für IPs",
                    placeholder="192.168.1.0/24, 10.0.0.0/8",
                    value=config_mgr.config.https_admin_ips if config_mgr.config.https_admin_ips else "",
                    info="Komma-separiert. API (/v1/*) bleibt für alle offen. Löschen = Admin nur per SSH-Tunnel."
                )
                
                with gr.Row():
                    https_setup_btn = gr.Button("🔒 HTTPS einrichten", variant="primary")
                    https_stop_btn = gr.Button("⏹️ HTTPS stoppen", variant="secondary")
                    caddy_reload_btn = gr.Button("🔄 Caddy neu laden", variant="secondary")
                    open_access_kill_btn = gr.Button("🚨 Alle Open-Access deaktivieren", variant="stop")
                
                gr.Markdown("---")
                gr.Markdown("### Alias-Hostnamen (Open Access)")
                gr.Markdown("Migrierte Server: Alter Hostname → diesen Server. Eigener Caddy-Serverblock, eingeschränkter Virtual Key pro Modell.")
                
                alias_table = gr.Dataframe(
                    headers=["Hostname", "Modell", "RPM-Limit"],
                    value=get_alias_table(),
                    interactive=False,
                    wrap=True
                )
                
                with gr.Row():
                    alias_hostname_input = gr.Textbox(label="Hostname", placeholder="z.B. llm3.example.org", scale=3)
                    alias_model_dropdown = gr.Dropdown(label="Modell", choices=get_model_choices(), scale=2)
                    alias_rpm_input = gr.Number(label="RPM-Limit (0=aus)", value=0, precision=0, scale=1)
                
                with gr.Row():
                    alias_add_btn = gr.Button("➕ Alias hinzufügen", variant="primary", scale=2)
                    alias_select_dropdown = gr.Dropdown(
                        label="Alias zum Entfernen",
                        choices=[a.get("hostname", "") for a in config_mgr.config.alias_hostnames],
                        scale=2
                    )
                    alias_remove_btn = gr.Button("🗑️ Entfernen", variant="stop", scale=1)
                
                alias_result = gr.Textbox(label="Ergebnis", interactive=False, lines=3)
                
                https_result = gr.Textbox(label="Ergebnis", interactive=False, lines=3)
                
                gr.Markdown("---")
                gr.Markdown("### 🔑 API Zugang")
                
                with gr.Row():
                    api_key_display = gr.Textbox(
                        label="Master-Key (Admin)",
                        value=config_mgr.config.litellm_api_key,
                        type="password",
                        buttons=["copy"],
                        info="Der globale 🔓-Toggle oben schaltet die Klartext-Anzeige um"
                    )
                
                gr.Markdown(_tf('\n                **Verbindungsinfo:** Keys verwalten im Tab **🔑 API-Keys**.\n                \n                | Protokoll | URL | Status |\n                |-----------|-----|--------|\n                | **HTTPS** | `https://{_v0}/v1/...` | {_v1} |\n                ', _v0=config_mgr.config.https_hostname or 'HOSTNAME', _v1='Aktiv' if config_mgr.config.https_hostname else 'Nicht konfiguriert'))
            
            # ==================================================================
            # Tab: settings
            # ==================================================================
            with gr.Tab("⚙️ Einstellungen", id="settings"):
                gr.Markdown("### HuggingFace Token")
                gr.Markdown("Erforderlich für geschützte Modelle wie Llama.")
                
                hf_token_input = gr.Textbox(
                    label="HuggingFace Token",
                    value=config_mgr.config.hf_token,
                    type="password",
                    placeholder="hf_...",
                    buttons=["copy"],
                    info="Der globale 🔓-Toggle oben schaltet die Klartext-Anzeige um"
                )
                
                save_token_btn = gr.Button("💾 Token speichern", variant="primary")
                token_result = gr.Textbox(label="Ergebnis", interactive=False)
                
                save_token_btn.click(fn=save_hf_token, inputs=hf_token_input, outputs=token_result)
                
                gr.Markdown("---")
                gr.Markdown("### Konfigurationspfade")
                gr.Markdown(_tf('\n                - **Config-Verzeichnis:** `{CONFIG_DIR}`\n                - **Haupt-Config:** `{CONFIG_FILE}`\n                - **LiteLLM Config:** `{LITELLM_CONFIG}`\n                - **Caddyfile:** `{CADDYFILE}`\n                ', CONFIG_DIR=CONFIG_DIR, CONFIG_FILE=CONFIG_FILE, LITELLM_CONFIG=LITELLM_CONFIG, CADDYFILE=CADDYFILE))
            
            # ==================================================================
            # Tab: API keys
            # ==================================================================
            with gr.Tab("🔑 API-Keys", id="api_keys"):
                gr.Markdown("### Admin & Direkt-Routen")
                gr.Markdown("""
                Der **Master-Key** gilt für alle Routen (Admin, LiteLLM, Direkt-Modelle).
                **Direkt-Routen-Keys** gelten nur für `/models/<name>/v1/*` (STT, TTS, TTI) — ideal für interne Apps.
                """)
                
                with gr.Row():
                    master_key_display = gr.Textbox(
                        label="Master-Key (Admin — alle Rechte)",
                        value=config_mgr.config.litellm_api_key,
                        type="password",
                        scale=4,
                        buttons=["copy"],
                        info="Der globale 🔓-Toggle oben schaltet die Klartext-Anzeige um"
                    )
                
                gr.Markdown("**Direkt-Routen-Keys** (für STT/TTS/TTI-Anwendungen)")
                direct_keys_table = gr.Dataframe(
                    headers=["Name", "Key", "Erstellt"],
                    value=get_direct_keys_table(),
                    interactive=False,
                    wrap=True,
                    column_widths=["30%", "45%", "25%"]
                )
                
                with gr.Row():
                    dk_name = gr.Textbox(label="Name", placeholder="z.B. voxtral-ui, tti-app", scale=3)
                    dk_add_btn = gr.Button("➕ Direkt-Key erstellen", variant="primary", scale=1)
                dk_result = gr.Textbox(label="Ergebnis", interactive=False)
                dk_new_key_display = gr.Textbox(
                    label="⚠️ Neuer Key (nur einmalig sichtbar — jetzt kopieren!)",
                    interactive=False
                )
                
                with gr.Row():
                    dk_delete_dropdown = gr.Dropdown(
                        choices=get_direct_key_choices(),
                        label="Direkt-Key löschen",
                        interactive=True,
                        scale=3
                    )
                    dk_refresh_btn = gr.Button("🔄", size="sm", scale=0)
                    dk_delete_btn = gr.Button("🗑️ Löschen", variant="stop", scale=1)
                dk_delete_result = gr.Textbox(label="Ergebnis", interactive=False)
                
                gr.Markdown("---")
                gr.Markdown("### Nutzer-Keys (Virtual Keys)")
                gr.Markdown("""
                Virtual Keys für Endnutzer mit individuellen Limits. Gelten für `/v1/*` (Chat, Embedding, Vision).
                Verwaltet über LiteLLM + PostgreSQL. Spend-Tracking, RPM-Limits, Modell-Einschränkungen.
                """)
                
                # DB status
                def get_db_status() -> str:
                    try:
                        c = docker_mgr.client.containers.get("litellm-db")
                        return _tf('🟢 PostgreSQL: {c.status}', c=c)
                    except docker.errors.NotFound:
                        return _t("🔴 PostgreSQL: Nicht gestartet")
                
                db_status_display = gr.Textbox(label="Datenbank-Status", value=get_db_status(), interactive=False)
                
                virtual_keys_table = gr.Dataframe(
                    headers=["Name", "Key", "RPM", "Modelle", "Spend"],
                    value=get_virtual_keys_table(),
                    interactive=False,
                    wrap=True,
                    column_widths=["20%", "25%", "10%", "25%", "10%"]
                )
                vk_refresh_table_btn = gr.Button("🔄 Aktualisieren", size="sm")
                
                with gr.Accordion("➕ Neuen Nutzer-Key erstellen", open=False):
                    with gr.Row():
                        vk_name = gr.Textbox(label="Name", placeholder="z.B. Team-NLP, Studentin-Müller", scale=2)
                        vk_rpm = gr.Textbox(label="RPM-Limit", placeholder="leer = unbegrenzt", scale=1)
                    vk_models = gr.Textbox(
                        label="Erlaubte Modelle (optional)",
                        placeholder="Komma-separiert, z.B. qwen-35-27b — leer = alle"
                    )
                    vk_add_btn = gr.Button("🔑 Nutzer-Key erstellen", variant="primary")
                    vk_result = gr.Textbox(label="Ergebnis", interactive=False)
                    vk_new_key_display = gr.Textbox(
                        label="⚠️ Neuer Key (nur einmalig sichtbar — jetzt kopieren!)",
                        interactive=False
                    )
                
                with gr.Accordion("🗑️ Nutzer-Key löschen", open=False):
                    with gr.Row():
                        vk_delete_dropdown = gr.Dropdown(
                            choices=get_virtual_key_choices(),
                            label="Key auswählen",
                            interactive=True,
                            scale=3
                        )
                        vk_delete_refresh_btn = gr.Button("🔄", size="sm", scale=0)
                    vk_delete_btn = gr.Button("🗑️ Key löschen", variant="stop")
                    vk_delete_result = gr.Textbox(label="Ergebnis", interactive=False)
            
            # ==================================================================
            # Tab: GPU calculator
            # ==================================================================
            with gr.Tab("🧮 GPU-Kalkulator", id="calculator"):
                gr.Markdown("### GPU-Szenario-Explorer")
                gr.Markdown(
                    "Lädt die **echte** Parameterzahl (aus dem safetensors-Index, nicht geschätzt) "
                    "und zeigt mögliche Aufteilungen über **TP / EP / DP / Replicas** für eine "
                    "gewählte GPU-Hardware. Der exakte KV-Bedarf hängt von der Architektur ab und "
                    "wird als Band gezeigt — die exakte Zahl liefert vLLMs Profiling beim Start."
                )

                with gr.Row():
                    calc_model_id = gr.Textbox(
                        label="HuggingFace Model ID",
                        placeholder="z.B. meta-llama/Llama-3.1-70B-Instruct, Qwen/Qwen3-Coder-...",
                        scale=4,
                    )

                def _default_gpu_type():
                    try:
                        for label in gpu_discovery.gpu_types_summary.keys():
                            up = label.upper()
                            for t in ("B200", "H100", "A100"):
                                if t in up:
                                    return t
                    except Exception:
                        pass
                    return "B200"

                def _default_gpu_count():
                    try:
                        return max(1, gpu_discovery.total_gpus)
                    except Exception:
                        return 1

                with gr.Row():
                    calc_gpu_type = gr.Dropdown(
                        label="GPU-Typ", choices=["A100", "H100", "B200"],
                        value=_default_gpu_type(),
                    )
                    calc_gpu_count = gr.Number(
                        label="Anzahl GPUs", value=_default_gpu_count(), minimum=1, precision=0,
                    )
                    calc_context = gr.Number(
                        label="Kontext-Länge", value=32768, minimum=512, precision=0,
                    )
                    calc_batch = gr.Number(
                        label="Batch (gleichz. Seqs)", value=1, minimum=1, precision=0,
                    )
                    calc_kv_fp8 = gr.Checkbox(
                        label="KV-Cache fp8", value=False,
                        info="--kv-cache-dtype fp8",
                    )

                calc_run_btn = gr.Button("🧮 Szenarien berechnen", variant="primary", size="lg")

                calc_spec_info = gr.Textbox(
                    label="Modell-Spezifikation & Status", lines=12, interactive=False,
                )
                calc_matrix = gr.Dataframe(
                    headers=["TP", "EP", "DP", "Rep", "GPUs", "Gew./GPU", "KV/GPU",
                             "Total/GPU", "Passt", "Ausl.", "Hinweis"],
                    label="Szenario-Matrix (GB pro GPU; KV/Total als Band)",
                    interactive=False, wrap=True,
                )

                def run_scenario_explorer(model_id, gpu_type, gpu_count, seq, batch, kv_fp8):
                    if not model_id or not str(model_id).strip():
                        return _t("❌ Bitte HuggingFace Model ID eingeben."), []
                    try:
                        spec, status = fetch_model_spec(str(model_id).strip())
                    except Exception as e:
                        return _tf('❌ Fehler beim Laden: {e}', e=e), []
                    spec.kv_bytes = 1 if kv_fp8 else 2
                    try:
                        target = GPUTarget(gpu_type=str(gpu_type), gpu_count=int(gpu_count or 1))
                        rows = build_scenario_table(spec, target, int(seq or 32768), int(batch or 1))
                    except Exception as e:
                        return f"❌ Berechnungsfehler: {e}\n\n{status}", []
                    gb = 1024 ** 3
                    info = [
                        f"📦 {spec.name}",
                        _tf('Quelle: {spec.source}', spec=spec)
                        + (_tf('   ⚠️ unsicher: {_v0}', _v0=', '.join(spec.uncertain_fields))
                           if spec.uncertain_fields else ""),
                        f"Parameter: {spec.param_count / 1e9:.1f}B"
                        + ("   (MoE)" if spec.is_moe else ""),
                        _tf('Gewichte gesamt: {_v0:.1f} GB (dicht {_v1:.1f} / Experten {_v2:.1f})', _v0=spec.total_weight_bytes / gb, _v1=spec.dense_bytes / gb, _v2=spec.expert_bytes / gb),
                        _tf('Layers {spec.num_layers}, hidden {spec.hidden_dim}, heads {spec.num_heads}, kv_heads {spec.kv_heads}, head_dim {spec.head_dim}', spec=spec),
                    ]
                    if spec.sliding_window:
                        info.append(f"Sliding-Window: {spec.sliding_window}")
                    if spec.mla_kv_lora_rank:
                        info.append(f"MLA kv_lora_rank: {spec.mla_kv_lora_rank}")
                    if spec.has_linear_layers:
                        info.append(_t("Hybrid/SSM-Layer erkannt → KV-Band breiter (untere Schranke konservativ)."))
                    for n in spec.notes:
                        info.append("• " + _tl(n))
                    info.append("")
                    info.append(f"Hardware: {gpu_type} × {int(gpu_count or 1)} "
                                f"({GPU_VRAM.get(str(gpu_type), 80)} GB/GPU)")
                    info.append(_t("Exakter KV-Wert: vLLM-Profiling beim Start "
                                "(siehe Log: GPU KV cache size / Maximum concurrency)."))
                    info.append("")
                    info.append("— Abruf-Status —")
                    info.append(status)
                    return "\n".join(info), rows

                calc_run_btn.click(
                    fn=run_scenario_explorer,
                    inputs=[calc_model_id, calc_gpu_type, calc_gpu_count,
                            calc_context, calc_batch, calc_kv_fp8],
                    outputs=[calc_spec_info, calc_matrix],
                )

            # ==================================================================
            # Tab: consistency (target/actual comparison)
            # ==================================================================
            with gr.Tab("🩺 Konsistenz", id="consistency"):
                gr.Markdown("### Konsistenz-Prüfung (Soll ↔ Ist)")
                gr.Markdown(
                    "Vergleicht die **config.json (Soll)** mit den **laufenden Containern (Ist)**. "
                    "Die Prüfung ist read-only. Die Aktionen unten ändern ausschließlich die "
                    "config.json — **niemals** laufende Container (downtime-frei; wirkt beim nächsten Start)."
                )
                gr.Markdown(
                    "Abweichungstypen: **A** Soll läuft nicht · **B** Container ohne config-Eintrag · "
                    "(**D** wird bei reiner Tag-Differenz als Version-Abweichung ausgewiesen) · "
                    "**C** Args/Env · **D** Image · **E** GPU/MIG · **F** Replica-Anzahl."
                )

                with gr.Row():
                    cons_check_btn = gr.Button("🔄 Prüfen", variant="primary", scale=2)
                    cons_reveal = gr.Checkbox(label="🔓 Secrets im Klartext anzeigen", value=False, scale=1)

                cons_report = gr.Markdown("_Noch nicht geprüft — auf Prüfen klicken._")

                gr.Markdown("---")
                gr.Markdown("#### Ist → config übernehmen (für Typ C/D/E/F)")
                gr.Markdown("Schreibt den **laufenden** Zustand eines Aspekts in die config.json "
                            "(mit Backup). Der Container bleibt unangetastet.")
                with gr.Row():
                    cons_apply_select = gr.Dropdown(
                        label="Abweichung (Modell:Aspekt)", choices=[], scale=3,
                        info="Liste füllt sich nach dem Prüfen.")
                    cons_apply_btn = gr.Button("Übernehmen", variant="secondary", scale=1)
                cons_apply_result = gr.Markdown("")

                gr.Markdown("---")
                gr.Markdown("#### Unverwalteten Container ignorieren (für Typ B)")
                gr.Markdown("Trägt einen Container-Namen in die Ignorier-Liste ein, damit er "
                            "künftig nicht mehr als Abweichung gemeldet wird.")
                with gr.Row():
                    cons_ignore_name = gr.Textbox(label="Container-Name", scale=3,
                                                  placeholder="z.B. vllm-fremd-test")
                    cons_ignore_btn = gr.Button("Ignorieren", variant="secondary", scale=1)
                cons_ignore_result = gr.Markdown("")

                def _render_consistency(reveal):
                    try:
                        report = docker_mgr.get_consistency_report(reveal_secrets=bool(reveal))
                    except Exception as e:
                        return _tf('🛑 Fehler bei der Prüfung: {e}', e=e), gr.update(choices=[])
                    if not report:
                        return _t("✅ Keine Modelle oder Container gefunden."), gr.update(choices=[])
                    order = {"error": 0, "unmanaged": 1, "missing": 2, "drift": 3, "ok": 4}
                    report.sort(key=lambda r: order.get(r["kind"], 9))
                    icon = {"ok": "✅", "drift": "⚠️", "missing": "❌",
                            "unmanaged": "❓", "error": "🛑"}
                    n = {k: sum(1 for r in report if r["kind"] == k)
                         for k in ("ok", "drift", "missing", "unmanaged", "error")}
                    lines = [_tf('**Übersicht:** {_v0} in sync · {_v1} abweichend · {_v2} fehlend · {_v3} unverwaltet', _v0=n['ok'], _v1=n['drift'], _v2=n['missing'], _v3=n['unmanaged'])
                             + (_tf(' · {_v0} Fehler', _v0=n['error']) if n['error'] else ""), ""]
                    choices = []
                    for r in report:
                        types = (" [" + ",".join(r["types"]) + "]") if r.get("types") else ""
                        lines.append(f"{icon.get(r['kind'], '•')} **{r['model']}** · "
                                     f"`{r['container']}`{types} — {_tl(r['summary'])}")
                        for d in r.get("details", []):
                            lines.append(f"  - {_tl(d)}")
                        for asp in r.get("aspects", []):
                            choices.append(f"{r['model']}:{asp}")
                        lines.append("")
                    return "\n".join(lines), gr.update(choices=sorted(set(choices)))

                def _do_apply(selection):
                    if not selection or ":" not in str(selection):
                        return _t("Bitte zuerst prüfen und eine Abweichung auswählen.")
                    model, _, aspect = str(selection).partition(":")
                    try:
                        return docker_mgr.apply_actual_to_config(config_mgr, model.strip(), aspect.strip())
                    except Exception as e:
                        return _tf('🛑 Fehler beim Übernehmen: {e}', e=e)

                def _do_ignore(name):
                    name = (name or "").strip()
                    if not name:
                        return _t("Bitte einen Container-Namen eingeben.")
                    try:
                        lst = list(getattr(config_mgr.config, "consistency_ignore", []) or [])
                        if name in lst:
                            return _tf("'{name}' steht bereits auf der Ignorier-Liste.", name=name)
                        lst.append(name)
                        config_mgr.config.consistency_ignore = lst
                        config_mgr.save()
                        return _tf("✅ '{name}' wird künftig ignoriert. Erneut prüfen, um es zu bestätigen.", name=name)
                    except Exception as e:
                        return _tf('🛑 Fehler: {e}', e=e)

                cons_check_btn.click(_render_consistency, inputs=[cons_reveal],
                                     outputs=[cons_report, cons_apply_select])
                cons_apply_btn.click(_do_apply, inputs=[cons_apply_select],
                                     outputs=[cons_apply_result])
                cons_ignore_btn.click(_do_ignore, inputs=[cons_ignore_name],
                                      outputs=[cons_ignore_result])

            # ==================================================================
            # Tab: updates
            # ==================================================================
            with gr.Tab("🔄 Updates", id="updates"):
                gr.Markdown("### Docker Images aktualisieren")
                gr.Markdown("""
                **Empfohlener Ablauf:**
                1. **Versionen konfigurieren** - Gewünschte Version angeben (leer = Default)
                2. **Images ziehen** - Lädt die konfigurierten Versionen herunter
                3. **Updates anwenden** - Startet alle Container mit neuen Images neu
                
                ⚠️ **Hinweis:** Bei Produktivsystemen Updates außerhalb der Nutzungszeiten durchführen!
                """)
                
                with gr.Accordion("📌 Image-Versionen konfigurieren", open=True):
                    gr.Markdown("""
                    Wählen Sie die gewünschte Version aus der Liste, oder geben Sie eine eigene ein.
                    Die Listen werden von Docker Hub / GHCR abgerufen.
                    """)
                    
                    # Load the available versions (with a fallback)
                    try:
                        vllm_choices = get_available_vllm_versions()
                    except:
                        vllm_choices = ["latest", "v0.35.0"]
                    try:
                        vllm_omni_choices = get_available_vllm_omni_versions()
                    except:
                        vllm_omni_choices = ["latest", "v0.34.0"]
                    try:
                        litellm_choices = get_available_litellm_versions()
                    except:
                        litellm_choices = ["v1.113.1", "main-stable"]
                    try:
                        caddy_choices = get_available_caddy_versions()
                    except:
                        caddy_choices = ["latest", "2.9.1"]
                    
                    with gr.Row():
                        version_vllm = gr.Dropdown(
                            label="vLLM Version",
                            choices=vllm_choices,
                            value=config_mgr.config.vllm_version or _image_tag(DEFAULT_VLLM_IMAGE),
                            allow_custom_value=True,
                            info=_tf('Default: {_v0}', _v0=DEFAULT_VLLM_IMAGE.split(':')[1])
                        )
                        version_vllm_omni = gr.Dropdown(
                            label="vLLM-Omni Version",
                            choices=vllm_omni_choices,
                            value=config_mgr.config.vllm_omni_version or _image_tag(DEFAULT_VLLM_OMNI_IMAGE),
                            allow_custom_value=True,
                            info=_tf('Default: {_v0} (vllm/vllm-omni)', _v0=DEFAULT_VLLM_OMNI_IMAGE.split(':')[1])
                        )
                    
                    with gr.Row():
                        version_litellm = gr.Dropdown(
                            label="LiteLLM Version",
                            choices=litellm_choices,
                            value=config_mgr.config.litellm_version if config_mgr.config.litellm_version else _image_tag(DEFAULT_LITELLM_IMAGE),
                            allow_custom_value=True,
                            info=_tf('Default: {v} (mit DB: litellm-database)', v=_image_tag(DEFAULT_LITELLM_IMAGE))
                        )
                        version_caddy = gr.Dropdown(
                            label="Caddy Version",
                            choices=caddy_choices,
                            value=config_mgr.config.caddy_version or _image_tag(DEFAULT_CADDY_IMAGE),
                            allow_custom_value=True,
                            info=_tf("Default: {_v0} (ohne 'v'!)", _v0=DEFAULT_CADDY_IMAGE.split(':')[1])
                        )
                    
                    with gr.Row():
                        refresh_versions_btn = gr.Button("🔄 Versionen neu laden", size="sm")
                        save_versions_btn = gr.Button("💾 Versionen speichern", variant="primary")
                    
                    versions_result = gr.Textbox(label="Ergebnis", interactive=False)
                
                gr.Markdown("---")
                gr.Markdown("### Installierte Images")
                
                image_info = gr.Textbox(
                    label="Installierte Images",
                    value=_tl(docker_mgr.get_image_info()),
                    lines=18,
                    interactive=False
                )
                
                refresh_images_btn = gr.Button("🔄 Versionen prüfen")
                refresh_images_btn.click(fn=lambda: _tl(docker_mgr.get_image_info()), outputs=image_info)
                
                gr.Markdown("---")
                gr.Markdown("### Rezept-Images")
                
                recipe_builder = ImageBuilder(docker_mgr.client)
                
                recipe_info = gr.Textbox(
                    label="Rezept-Images",
                    value=_tl(recipe_builder.get_recipe_images_info()),
                    lines=12,
                    interactive=False
                )
                
                with gr.Row():
                    recipe_select = gr.Dropdown(
                        label="Rezept",
                        choices=[(f"{name}: {_t(r['description'])}", f"{name}: {r['description']}") for name, r in IMAGE_RECIPES.items()],
                        info="Welches Rezept-Image soll gebaut werden?"
                    )
                    recipe_build_btn = gr.Button("🔨 Rezept-Image bauen", variant="secondary")
                    recipe_cleanup_btn = gr.Button("🗑️ Unbenutzte aufräumen", variant="secondary")
                
                recipe_result = gr.Textbox(label="Ergebnis", interactive=False)
                
                def build_recipe_action(recipe_selection: str) -> Tuple[str, str]:
                    """Builds a recipe image manually."""
                    if not recipe_selection:
                        return _t("❌ Kein Rezept ausgewählt"), _tl(recipe_builder.get_recipe_images_info())
                    
                    recipe_name = recipe_selection.split(":")[0].strip()
                    base_image = docker_mgr.get_vllm_image()
                    
                    ok, msg = recipe_builder.build_recipe(recipe_name, base_image)
                    result = f"{'✅' if ok else '❌'} {_tl(msg)}"
                    return result, _tl(recipe_builder.get_recipe_images_info())
                
                def cleanup_recipes_action() -> Tuple[str, str]:
                    """Cleans up unused recipe images."""
                    # Collect the active images (every image referenced by a model)
                    active = set()
                    for model in config_mgr.get_all_models():
                        if model.image_override:
                            active.add(model.image_override)
                        else:
                            type_defaults = MODEL_TYPE_DEFAULTS.get(model.model_type, {})
                            recipe_name = type_defaults.get("image_recipe")
                            if recipe_name:
                                img_name = recipe_builder.get_recipe_image_name(recipe_name, docker_mgr.get_vllm_image())
                                if img_name:
                                    active.add(img_name)
                    
                    result = _tl(recipe_builder.cleanup_unused_images(list(active)))
                    return result, _tl(recipe_builder.get_recipe_images_info())
                
                recipe_build_btn.click(
                    fn=build_recipe_action,
                    inputs=recipe_select,
                    outputs=[recipe_result, recipe_info]
                )
                
                recipe_cleanup_btn.click(
                    fn=cleanup_recipes_action,
                    outputs=[recipe_result, recipe_info]
                )
                
                gr.Markdown("---")
                gr.Markdown("""
                ### Updates anwenden

                - **🎵 Omni-Updates anwenden**: Startet **nur** laufende Omni-Modelle
                  (TTS / Bildgenerierung) mit dem neuen Omni-Image neu. LiteLLM, Caddy
                  und alle anderen Modelle (Chat, Vision, Embedding, Reranker, STT)
                  bleiben unberührt. **Empfohlen für vLLM-Omni-Updates.**
                - **🔄 Alle Updates anwenden**: Startet **alle** laufenden Modelle **plus
                  LiteLLM und Caddy** neu. Verursacht eine kurze Unterbrechung des
                  gesamten Stacks (inkl. LiteLLM-Routing). Nur nutzen, wenn wirklich
                  alle Komponenten aktualisiert werden sollen.

                Vorher **📥 Images ziehen** klicken, damit das neue Image lokal vorliegt.
                Beim allerersten Wechsel auf eine neue Major-Version empfiehlt sich ein
                Test mit einem einzelnen Modell (Tab 🎛️ Verwalten → Stop/Start), bevor
                alle gleichzeitig umgestellt werden.
                """)
                
                with gr.Row():
                    pull_btn = gr.Button("📥 Images ziehen", variant="secondary", size="lg")
                    apply_omni_btn = gr.Button("🎵 Omni-Updates anwenden", variant="primary", size="lg")
                    apply_btn = gr.Button("🔄 Alle Updates anwenden", variant="stop", size="lg")
                
                update_result = gr.Textbox(label="Ergebnis", lines=10, interactive=False)
                
                pull_btn.click(fn=pull_updates, outputs=update_result)
                apply_omni_btn.click(fn=apply_omni_updates, outputs=update_result)
                apply_btn.click(fn=apply_updates, outputs=update_result)
                
                # Reload the versions
                def refresh_version_choices():
                    """Reloads the available versions from the registries."""
                    try:
                        vllm = get_available_vllm_versions()
                    except:
                        vllm = ["latest", "v0.35.0"]
                    try:
                        vllm_omni = get_available_vllm_omni_versions()
                    except:
                        vllm_omni = ["latest", "v0.34.0"]
                    try:
                        litellm = get_available_litellm_versions()
                    except:
                        litellm = ["v1.113.1", "main-stable"]
                    try:
                        caddy = get_available_caddy_versions()
                    except:
                        caddy = ["latest", "2.9.1"]
                    
                    return (
                        gr.update(choices=vllm),
                        gr.update(choices=vllm_omni),
                        gr.update(choices=litellm),
                        gr.update(choices=caddy),
                        _t("✅ Verfügbare Versionen aktualisiert")
                    )
                
                refresh_versions_btn.click(
                    fn=refresh_version_choices,
                    outputs=[version_vllm, version_vllm_omni, version_litellm, version_caddy, versions_result]
                )
                
                save_versions_btn.click(
                    fn=save_image_versions,
                    inputs=[version_vllm, version_vllm_omni, version_litellm, version_caddy],
                    outputs=versions_result
                ).then(
                    fn=lambda: _tl(docker_mgr.get_image_info()),
                    outputs=image_info
                )
            
            # ==================================================================
            # Tab: monitoring
            # ==================================================================
            with gr.Tab("📈 Monitoring", id="monitoring"):
                gr.Markdown("### Prometheus + Grafana Monitoring")
                monitoring_status = gr.Textbox(label="Status", value=get_monitoring_status(), interactive=False, lines=10)
                with gr.Row():
                    monitoring_start_btn = gr.Button("▶️ Monitoring starten", variant="primary")
                    monitoring_stop_btn = gr.Button("⏹️ Monitoring stoppen", variant="secondary")
                    monitoring_refresh_btn = gr.Button("🔄 Config aktualisieren", variant="secondary")
                with gr.Row():
                    monitoring_retention = gr.Dropdown(choices=["30", "60", "90", "180", "365"], value=str(config_mgr.config.monitoring_retention_days), label="Retention (Tage)", scale=1)
                    monitoring_save_ret_btn = gr.Button("💾 Retention speichern", scale=1)
                monitoring_result = gr.Textbox(label="Ergebnis", interactive=False, lines=5)
                def save_retention(days):
                    config_mgr.config.monitoring_retention_days = int(days)
                    config_mgr.save()
                    return _tf('✅ Retention auf {days} Tage gesetzt. Prometheus-Neustart nötig.', days=days)
                monitoring_start_btn.click(fn=start_monitoring, outputs=monitoring_result).then(fn=get_monitoring_status, outputs=monitoring_status)
                monitoring_stop_btn.click(fn=stop_monitoring, outputs=monitoring_result).then(fn=get_monitoring_status, outputs=monitoring_status)
                monitoring_refresh_btn.click(fn=lambda: (update_prometheus_config(), _t("✅ Config aktualisiert"))[1], outputs=monitoring_result).then(fn=get_monitoring_status, outputs=monitoring_status)
                monitoring_save_ret_btn.click(fn=save_retention, inputs=monitoring_retention, outputs=monitoring_result)
            
            # ==================================================================
            # Tab: benchmark
            # ==================================================================
            with gr.Tab("🏎️ Benchmark", id="benchmark"):
                gr.Markdown("### Modell-Performance messen")
                gr.Markdown("Misst TTFT, Latenz und Throughput eines laufenden Chat-Modells über die direkte vLLM-API (ohne Proxy-Overhead).")
                
                with gr.Row():
                    bench_model = gr.Dropdown(
                        choices=get_running_models_for_bench(),
                        label="Modell",
                        scale=3
                    )
                    bench_refresh_btn = gr.Button("🔄", size="sm", scale=0)
                
                with gr.Row():
                    bench_requests = gr.Slider(
                        minimum=10, maximum=500, value=100, step=10,
                        label="Requests (Minimum)",
                        info="Mindestanzahl Requests (mehr bei Ziel-Dauer)"
                    )
                    bench_concurrency = gr.Slider(
                        minimum=1, maximum=32, value=4, step=1,
                        label="Concurrency",
                        info="Parallele Requests in Sustained-Phase"
                    )
                with gr.Row():
                    bench_max_tokens = gr.Slider(
                        minimum=16, maximum=4096, value=256, step=16,
                        label="Max Tokens",
                        info="Output-Tokens pro Antwort"
                    )
                    bench_duration = gr.Slider(
                        minimum=0, maximum=300, value=60, step=10,
                        label="Ziel-Dauer (Sek.)",
                        info="Empfohlen ≥60s für aussagekräftige Werte. 0 = nur Request-Anzahl."
                    )
                
                bench_prompt = gr.Textbox(
                    label="Prompt",
                    value=_t("Erkläre kurz, was ein Large Language Model ist und wie es funktioniert."),
                    lines=2,
                    info="Wird für jeden Request verwendet"
                )
                
                bench_start_btn = gr.Button("🏁 Benchmark starten", variant="primary")
                bench_result = gr.Textbox(
                    label="Ergebnis (Markdown — Copy-Button rechts oben)",
                    value=_t("*Benchmark noch nicht gestartet*"),
                    lines=30,
                    max_lines=60,
                    buttons=["copy"],
                    interactive=False
                )
                
                bench_refresh_btn.click(
                    fn=lambda: gr.update(choices=get_running_models_for_bench()),
                    outputs=bench_model
                )
                bench_start_btn.click(
                    fn=run_benchmark,
                    inputs=[bench_model, bench_requests, bench_concurrency, bench_prompt, bench_max_tokens, bench_duration],
                    outputs=bench_result
                )
            
            # ==================================================================
            # Tab: security analysis
            # ==================================================================
            with gr.Tab("🔐 Sicherheit", id="security"):
                gr.Markdown("### Modell-Sicherheitsanalyse")
                gr.Markdown(
                    "Prüft heruntergeladene Modell-Repositories auf Sicherheitsrisiken: "
                    "Systembefehl-Ausführung, Datenausleitung, externe API-Aufrufe, "
                    "unsichere Deserialisierung und verdächtige URLs. "
                    "Das Modell muss vorher im Cache vorhanden sein (📦 Pre-Download)."
                )
                
                with gr.Row():
                    sec_model_id = gr.Textbox(
                        label="HuggingFace Modell-ID",
                        placeholder="z.B. Qwen/Qwen3-27B oder mistralai/Voxtral-4B-TTS-2603",
                        scale=3
                    )
                    sec_scan_btn = gr.Button("🔍 Analyse starten", variant="primary", scale=1)
                
                # Quick pick: configured models
                configured_ids = list(set(m.hf_model_id for m in config_mgr.get_all_models() if m.hf_model_id))
                if configured_ids:
                    sec_quick_select = gr.Dropdown(
                        label="Oder konfiguriertes Modell auswählen",
                        choices=[""] + sorted(configured_ids),
                        value="",
                        info="Übernimmt die HF-ID in das Eingabefeld"
                    )
                    sec_quick_select.change(
                        fn=lambda x: x if x else "",
                        inputs=sec_quick_select,
                        outputs=sec_model_id
                    )
                
                sec_result = gr.Textbox(
                    label="Analyse-Ergebnis (Markdown — Copy-Button rechts oben)",
                    value=_t("*Noch keine Analyse durchgeführt*"),
                    lines=35,
                    max_lines=60,
                    buttons=["copy"],
                    interactive=False
                )
                
                sec_scan_btn.click(
                    fn=scan_model_security,
                    inputs=sec_model_id,
                    outputs=sec_result
                )
            
            # ==================================================================
            # Tab: marking of AI-generated content
            # ==================================================================
            with gr.Tab("🔏 Kennzeichnung", id="watermark"):
                gr.Markdown("### Kennzeichnung KI-erzeugter Inhalte")
                gr.Markdown(
                    "Markierte Modelle betten beim Erzeugen ein unsichtbares statistisches Wasserzeichen "
                    "in ihre Texte ein. Der Detektor kann es später nachweisen. "
                    "Die Kennzeichnung ist freiwillig und pro Modell wählbar: Solange kein Modell markiert ist, "
                    "ist nichts davon aktiv. Jedes Modell hat genau **eine** Einstellung, den Modus:"
                )
                gr.Markdown(
                    "| Modus | Was passiert | Was bleibt unmarkiert |\n"
                    "|---|---|---|\n"
                    "| **Aus** (Standard) | Nichts wird markiert. Für dieses Modell ist nichts weiter zu tun. | Alles. |\n"
                    "| **Strikt** | Jede Ausgabe wird markiert. vLLM setzt das durch, auch gegen den Wunsch des Clients. "
                    "Anfragen mit temperature 0 werden auf die Untergrenze angehoben. | Nichts. |\n"
                    "| **Verwaltet** | Ausgaben werden markiert, ohne den Betrieb einzuschränken. | Anfragen mit "
                    "temperature 0, und Aliase mit `watermark: false` für Keys, die genau diesen Alias nennen. |"
                )
                gr.Markdown(
                    "**Die Tabelle zeigt, was tatsächlich gilt.** Jede Zeile ist ein Name, unter dem ein Modell "
                    "erreichbar ist: das Modell selbst und jeder seiner Aliase."
                )
                wm_overview = gr.Dataframe(
                    headers=["Name", "Alias von", "Typ", "Kennzeichnung", "Wer kann das nutzen?", "Zustand"],
                    value=wm_overview_rows(), interactive=False, wrap=True
                )
                wm_status = gr.Markdown(wm_status_md())
                wm_refresh_btn = gr.Button("🔄 Aktualisieren")

                gr.Markdown("---\n### 1. Modus eines Modells festlegen")
                gr.Markdown(
                    "Die Änderung wirkt sofort: Ein laufendes Modell wird neu gestartet. "
                    "Audio-Modelle (TTS) kennen nur Aus und Strikt."
                )
                with gr.Row():
                    wm_model = gr.Dropdown(label="Modell", choices=wm_model_choices(), value=None, scale=1)
                    wm_mode = gr.Radio(label="Modus", choices=list(WM_MODE_LABELS.values()),
                                       value=WM_MODE_LABELS["off"], scale=3)
                wm_apply_btn = gr.Button("✅ Modus übernehmen", variant="primary")
                wm_result = gr.Textbox(label="Ergebnis", lines=4, interactive=False)
                with gr.Accordion("Ausnahme für Agenten oder Code einrichten (nur Modus Verwaltet)", open=False):
                    gr.Markdown(
                        "1. Modell auf **Verwaltet** stellen.\n"
                        "2. Im Tab **Verwalten** bei *LiteLLM-Aliase* einen Alias mit `watermark: false` anlegen:\n\n"
                        "```yaml\n- name: llm3-agent\n  watermark: false\n  params:\n    temperature: 0.0\n```\n\n"
                        "3. Im Tab **API-Keys** einen Virtual Key anlegen, der `llm3-agent` in *Erlaubte Modelle* nennt.\n\n"
                        "Keys ohne Modell-Liste und Open-Access-Routen erreichen den Alias nicht. "
                        "Der Alias erscheint oben in der Tabelle als Ausnahme."
                    )

                gr.Markdown("---\n### 2. Detektor")
                gr.Markdown(
                    "Der Detektor läuft als eigener Container ohne GPU. Er prüft Texte gegen alle Modelle "
                    "und Schlüsselprofile, die jemals markiert haben."
                )
                with gr.Row():
                    wm_det_start_btn = gr.Button("▶️ Detektor starten / aktualisieren", variant="primary")
                    wm_det_stop_btn = gr.Button("⏹️ Detektor stoppen")
                wm_det_result = gr.Textbox(label="Ergebnis", lines=2, interactive=False)
                wm_text = gr.Textbox(label="Text prüfen", lines=6,
                                     placeholder="Text einfügen, mindestens einige Sätze")
                wm_check_btn = gr.Button("🔍 Text prüfen")
                wm_check_result = gr.Markdown("")

                gr.Markdown("---\n### 3. Selbsttest und Nachweis")
                gr.Markdown(
                    "Der Selbsttest lässt das Modell acht Texte schreiben und prüft, ob der Detektor das "
                    "Wasserzeichen findet. Der Nachweis fasst Einstellungen, Zähler und Tests in einer Datei zusammen."
                )
                with gr.Row():
                    wm_test_model = gr.Dropdown(label="Modell", choices=wm_model_choices(), value=None, scale=2)
                    wm_test_btn = gr.Button("🧪 Selbsttest starten", scale=1)
                    wm_report_btn = gr.Button("📄 Nachweis exportieren", scale=1)
                wm_test_result = gr.Markdown("")
                wm_report_msg = gr.Textbox(label="Ergebnis", lines=1, interactive=False)
                wm_report_file = gr.File(label="Download", visible=True)

                gr.Markdown("---\n### 4. Prüfung für Dritte freigeben")
                gr.Markdown(
                    "Eingeschaltet ist der Detektor unter `/watermark/detect` über HTTPS erreichbar, "
                    "aber nur mit einem Prüf-Key. `/watermark/info` nennt ohne Key den Kontakt für die Key-Vergabe. "
                    "Ein Limit von 0 bedeutet unbegrenzt."
                )
                wm_public = gr.Checkbox(label="Prüfung über HTTPS veröffentlichen",
                                        value=config_mgr.config.watermark_detection_public)
                wm_public_result = gr.Textbox(label="Ergebnis", lines=1, interactive=False)
                wm_keys = gr.Dataframe(
                    headers=["Name", "Kontakt", "Prüf-Key", "Anfragen pro Minute", "Angelegt"],
                    value=wm_keys_table(), interactive=False
                )
                with gr.Row():
                    wm_key_name = gr.Textbox(label="Name", scale=2)
                    wm_key_contact = gr.Textbox(label="Kontakt", scale=2)
                    wm_key_rpm = gr.Number(label="Anfragen pro Minute", precision=0,
                                           value=config_mgr.config.watermark_detection_rpm, scale=1)
                with gr.Row():
                    wm_key_add_btn = gr.Button("➕ Prüf-Key anlegen")
                    wm_key_del_btn = gr.Button("🗑️ Prüf-Key mit diesem Namen löschen")
                wm_key_result = gr.Textbox(label="Ergebnis", lines=1, interactive=False)
                wm_key_new = gr.Textbox(label="Neuer Prüf-Key", interactive=False, buttons=["copy"])

                gr.Markdown("---\n### 5. Einstellungen und Schlüssel")
                with gr.Row():
                    wm_min_temp = gr.Number(
                        label="Untergrenze temperature",
                        value=config_mgr.config.watermark_min_temperature,
                        info="Gilt nur im Modus Strikt: Anfragen mit niedrigerem Wert werden angehoben."
                    )
                    wm_signif = gr.Number(label="Signifikanzschwelle",
                                          value=config_mgr.config.watermark_significance,
                                          info="Kleiner bedeutet weniger falsche Treffer")
                    wm_min_tok = gr.Number(label="Mindestlänge in Token", precision=0,
                                           value=config_mgr.config.watermark_min_tokens)
                with gr.Row():
                    wm_operator = gr.Textbox(label="Betreibername",
                                             value=config_mgr.config.watermark_operator_name)
                    wm_contact = gr.Textbox(label="Kontakt für Prüf-Keys",
                                            value=config_mgr.config.watermark_contact,
                                            placeholder="E-Mail-Adresse oder URL")
                wm_save_btn = gr.Button("💾 Einstellungen speichern")
                wm_save_result = gr.Textbox(label="Ergebnis", lines=1, interactive=False)
                gr.Markdown(
                    "**Schlüssel rotieren:** Legt ein neues Schlüsselprofil an. Das alte bleibt erhalten, damit "
                    "ältere Texte prüfbar bleiben. Jedes zusätzliche Profil macht die Erkennung etwas unempfindlicher. "
                    "Rotieren Sie deshalb nur, wenn ein Schlüssel bekannt geworden sein könnte."
                )
                with gr.Row():
                    wm_rotate_confirm = gr.Checkbox(label="Ja, neues Schlüsselprofil anlegen", value=False)
                    wm_rotate_btn = gr.Button("🔑 Schlüssel rotieren")
                wm_rotate_result = gr.Textbox(label="Ergebnis", lines=2, interactive=False)

                # Event handlers for the marking tab
                wm_refresh_btn.click(fn=lambda: (wm_overview_rows(), wm_status_md(), wm_keys_table()),
                                     outputs=[wm_overview, wm_status, wm_keys])
                wm_model.change(fn=wm_load_mode, inputs=wm_model, outputs=wm_mode)
                wm_apply_btn.click(fn=wm_set_mode, inputs=[wm_model, wm_mode],
                                   outputs=[wm_result, wm_overview, wm_status])
                wm_det_start_btn.click(fn=wm_start_detector, outputs=[wm_det_result, wm_status])
                wm_det_stop_btn.click(fn=wm_stop_detector, outputs=[wm_det_result, wm_status])
                wm_check_btn.click(fn=wm_check_text, inputs=wm_text, outputs=wm_check_result)
                wm_test_btn.click(fn=wm_run_selftest, inputs=wm_test_model, outputs=wm_test_result)
                wm_report_btn.click(fn=wm_export_report, outputs=[wm_report_msg, wm_report_file])
                wm_public.change(fn=wm_toggle_public, inputs=wm_public, outputs=[wm_public_result, wm_status])
                wm_key_add_btn.click(fn=wm_add_key, inputs=[wm_key_name, wm_key_contact, wm_key_rpm],
                                     outputs=[wm_key_result, wm_keys, wm_key_new])
                wm_key_del_btn.click(fn=wm_delete_key, inputs=wm_key_name, outputs=[wm_key_result, wm_keys])
                wm_save_btn.click(fn=wm_save_settings,
                                  inputs=[wm_min_temp, wm_operator, wm_contact, wm_signif, wm_min_tok],
                                  outputs=[wm_save_result, wm_status])
                wm_rotate_btn.click(fn=wm_rotate_key, inputs=wm_rotate_confirm,
                                    outputs=[wm_rotate_result, wm_overview, wm_status])

            # ==================================================================
            # Tab: chat
            # ==================================================================
            with gr.Tab("💬 Chat", id="chat"):
                gr.Markdown("### Chat mit LLM")
                
                with gr.Accordion("⚙️ Einstellungen", open=False):
                    with gr.Row():
                        chat_model = gr.Dropdown(
                            choices=get_available_models_for_chat(),
                            value=get_available_models_for_chat()[0] if get_available_models_for_chat() else None,
                            label="Modell",
                            info="Verfügbare laufende Modelle",
                            scale=2
                        )
                        chat_refresh_models = gr.Button("🔄", size="sm", scale=0)
                    
                    # API base URL, derived dynamically from the config
                    default_api_url = f"https://{config_mgr.config.https_hostname}" if config_mgr.config.https_hostname else "http://localhost:4000"
                    
                    chat_api_base = gr.Textbox(
                        label="API Base URL",
                        value=default_api_url,
                        info="HTTPS-Hostname oder localhost:4000 bei SSH-Tunnel"
                    )
                    
                    chat_system_prompt = gr.Textbox(
                        label="System-Prompt",
                        value="Du bist ein hilfreicher Assistent.",
                        lines=2,
                        info="Instruktionen für das Modell (Reasoning-Modelle denken automatisch in <think> Tags)"
                    )
                    
                    gr.Markdown("#### Sampling-Parameter")
                    
                    with gr.Row():
                        chat_temperature = gr.Slider(
                            minimum=0.0,
                            maximum=2.0,
                            value=0.7,
                            step=0.1,
                            label="Temperature",
                            info="Kreativität (0=deterministisch, 2=sehr kreativ)"
                        )
                        chat_top_p = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.9,
                            step=0.05,
                            label="Top-P",
                            info="Nucleus Sampling"
                        )
                    
                    with gr.Row():
                        chat_top_k = gr.Number(
                            value=0,
                            label="Top-K",
                            info="0 = deaktiviert"
                        )
                        chat_max_tokens = gr.Number(
                            value=2048,
                            minimum=1,
                            maximum=32768,
                            label="Max Tokens",
                            info="Maximale Antwortlänge"
                        )
                    
                    chat_hide_thinking = gr.Checkbox(
                        value=True,
                        label="🧠 Thinking ausblenden",
                        info="Entfernt <think>...</think> Blöcke aus der Antwort"
                    )
                
                # Chat area
                chat_history = gr.Chatbot(
                    label="Unterhaltung",
                    height=450
                )
                
                with gr.Row():
                    chat_input = gr.Textbox(
                        label="Nachricht",
                        placeholder="Schreiben Sie Ihre Nachricht...",
                        lines=2,
                        scale=4
                    )
                    chat_send_btn = gr.Button("📤 Senden", variant="primary", scale=1)
                
                chat_clear_btn = gr.Button("🗑️ Chat löschen", variant="secondary")
                
                # Event handlers for chat
                chat_refresh_models.click(
                    fn=lambda: gr.update(choices=get_available_models_for_chat()),
                    outputs=chat_model
                )
                
                chat_send_btn.click(
                    fn=chat_with_model,
                    inputs=[
                        chat_input, chat_history, chat_model, chat_system_prompt,
                        chat_temperature, chat_top_p, chat_top_k, chat_max_tokens, chat_api_base,
                        chat_hide_thinking
                    ],
                    outputs=[chat_input, chat_history]
                )
                
                chat_input.submit(
                    fn=chat_with_model,
                    inputs=[
                        chat_input, chat_history, chat_model, chat_system_prompt,
                        chat_temperature, chat_top_p, chat_top_k, chat_max_tokens, chat_api_base,
                        chat_hide_thinking
                    ],
                    outputs=[chat_input, chat_history]
                )
                
                chat_clear_btn.click(
                    fn=clear_chat,
                    outputs=[chat_history, chat_input]
                )
        
        # ======================================================================
        # Wire up the event handlers
        # ======================================================================
        
        # Add model
        def _clear_add_form():
            """Clears every field in the add-model form."""
            return (
                "",                            # add_name
                "",                            # add_hf_model
                [],                            # add_gpus
                "",                            # add_mig_device
                "auto",                        # add_quant
                32768,                         # add_max_len
                "",                            # add_extra
                "",                            # add_extra_env
                "",                            # add_chat_template
                "",                            # add_litellm_extra
                MODEL_TYPES["chat"],           # add_model_type
                "",                            # add_image_override
                0,                             # add_host_port
                1,                             # add_replicas
                False,                         # add_open_access
                "(Keine — manuell in Extra Args)",  # add_deploy_config
                False,                         # add_trust_remote_code
                "",                            # add_vllm_version
                "",                            # add_litellm_aliases
                "",                            # add_result
            )
        
        _add_form_outputs = [add_name, add_hf_model, add_gpus, add_mig_device, add_quant, add_max_len, add_extra, add_extra_env, add_chat_template, add_litellm_extra, add_model_type, add_image_override, add_host_port, add_replicas, add_open_access, add_deploy_config, add_trust_remote_code, add_vllm_version, add_litellm_aliases, add_result]
        
        add_btn.click(
            fn=add_model,
            inputs=[add_name, add_hf_model, add_gpus, add_mig_device, add_quant, add_max_len, add_extra, add_chat_template, add_litellm_extra, add_model_type, add_image_override, add_host_port, add_extra_env, add_replicas, add_open_access, add_deploy_config, add_trust_remote_code, add_vllm_version, add_litellm_aliases],
            outputs=[add_result, models_table, status_display]
        )
        
        add_clear_btn.click(
            fn=_clear_add_form,
            outputs=_add_form_outputs
        )
        
        # Refresh the table
        refresh_table_btn.click(fn=get_models_table, outputs=models_table)
        
        # Refresh the dropdown
        refresh_dropdown_btn.click(
            fn=lambda: gr.update(choices=get_model_choices()),
            outputs=manage_dropdown
        )
        
        # Start/stop/delete a model
        start_btn.click(
            fn=start_model,
            inputs=manage_dropdown,
            outputs=[manage_result, models_table, status_display]
        ).then(
            fn=get_download_status,
            outputs=download_status_display
        )
        
        stop_btn.click(
            fn=stop_model,
            inputs=manage_dropdown,
            outputs=[manage_result, models_table, status_display]
        ).then(
            fn=get_download_status,
            outputs=download_status_display
        )
        
        delete_btn.click(
            fn=delete_model,
            inputs=manage_dropdown,
            outputs=[manage_result, models_table, status_display, manage_dropdown]
        ).then(
            fn=get_download_status,
            outputs=download_status_display
        )
        
        # Load the parameters when a model is selected
        manage_dropdown.change(
            fn=load_model_params,
            inputs=manage_dropdown,
            outputs=[edit_max_len, edit_extra_args, edit_extra_env, edit_chat_template, edit_litellm_extra, edit_model_type, edit_image_override, edit_replicas, edit_open_access, edit_deploy_config, edit_trust_remote_code, edit_vllm_version, edit_litellm_aliases]
        )
        
        # Save the parameters and restart the model
        edit_save_btn.click(
            fn=update_model_params,
            inputs=[manage_dropdown, edit_max_len, edit_extra_args, edit_extra_env, edit_chat_template, edit_litellm_extra, edit_model_type, edit_image_override, edit_replicas, edit_open_access, edit_deploy_config, edit_trust_remote_code, edit_vllm_version, edit_litellm_aliases],
            outputs=[manage_result, models_table, status_display]
        ).then(
            fn=get_download_status,
            outputs=download_status_display
        )
        
        # Load the logs
        logs_btn.click(fn=get_model_logs, inputs=manage_dropdown, outputs=logs_display)
        
        # LiteLLM
        litellm_start_btn.click(fn=start_litellm, outputs=litellm_result)
        litellm_stop_btn.click(fn=stop_litellm, outputs=litellm_result)
        
        # HTTP direct access toggle
        http_direct_checkbox.change(fn=toggle_http_direct, inputs=http_direct_checkbox, outputs=litellm_result)
        
        # HTTPS
        https_setup_btn.click(
            fn=setup_https,
            inputs=[https_hostname, https_email, https_admin_ips],
            outputs=https_result
        )
        https_stop_btn.click(fn=stop_https, outputs=https_result)
        caddy_reload_btn.click(fn=reload_caddy, outputs=https_result)
        open_access_kill_btn.click(fn=disable_all_open_access, outputs=https_result)
        
        def _refresh_alias_dropdown():
            return gr.update(choices=[a.get("hostname", "") for a in config_mgr.config.alias_hostnames])
        
        alias_add_btn.click(
            fn=add_alias_hostname,
            inputs=[alias_hostname_input, alias_model_dropdown, alias_rpm_input],
            outputs=alias_result
        ).then(fn=get_alias_table, outputs=alias_table
        ).then(fn=_refresh_alias_dropdown, outputs=alias_select_dropdown)
        
        alias_remove_btn.click(
            fn=remove_alias_hostname,
            inputs=alias_select_dropdown,
            outputs=alias_result
        ).then(fn=get_alias_table, outputs=alias_table
        ).then(fn=_refresh_alias_dropdown, outputs=alias_select_dropdown)
        
        # === API keys tab: direct-route keys ===
        dk_add_btn.click(
            fn=add_direct_key,
            inputs=dk_name,
            outputs=[dk_result, direct_keys_table, dk_new_key_display]
        )
        dk_delete_btn.click(
            fn=delete_direct_key,
            inputs=dk_delete_dropdown,
            outputs=[dk_delete_result, direct_keys_table]
        )
        dk_refresh_btn.click(
            fn=lambda: gr.update(choices=get_direct_key_choices()),
            outputs=dk_delete_dropdown
        )
        
        # === API keys tab: virtual keys ===
        vk_add_btn.click(
            fn=add_virtual_key,
            inputs=[vk_name, vk_rpm, vk_models],
            outputs=[vk_result, virtual_keys_table, vk_new_key_display]
        )
        vk_delete_btn.click(
            fn=delete_virtual_key,
            inputs=vk_delete_dropdown,
            outputs=[vk_delete_result, virtual_keys_table]
        )
        vk_delete_refresh_btn.click(
            fn=lambda: gr.update(choices=get_virtual_key_choices()),
            outputs=vk_delete_dropdown
        )
        vk_refresh_table_btn.click(
            fn=lambda: (get_virtual_keys_table(), get_db_status()),
            outputs=[virtual_keys_table, db_status_display]
        )
        
        # Cache management
        refresh_cache_btn.click(
            fn=lambda: (get_cache_overview(), get_cache_table()),
            outputs=[cache_overview, cache_table]
        )
        
        refresh_cache_dropdown_btn.click(
            fn=lambda: gr.update(choices=get_cached_model_choices()),
            outputs=cache_model_dropdown
        )
        
        delete_cache_btn.click(
            fn=delete_cached_model,
            inputs=cache_model_dropdown,
            outputs=[cache_result, cache_table, cache_overview]
        )
        
        delete_unused_btn.click(
            fn=clear_unused_cache,
            outputs=[cache_result, cache_table, cache_overview]
        )
        
        delete_all_cache_btn.click(
            fn=clear_all_cache,
            outputs=[cache_result, cache_table, cache_overview]
        )
        
        check_cache_btn.click(
            fn=check_model_in_cache,
            inputs=check_model_input,
            outputs=cache_check_result
        )
        
        # === Global reveal toggle ===
        # Refreshes EVERY display that masks secrets:
        #   - status tab: status_display + infra_display (API key, Grafana password)
        #   - monitoring tab: monitoring_status (Grafana password)
        #   - API keys tab: direct_keys_table, virtual_keys_table
        #   - settings tab: hf_token_input (password/text switch)
        # The checkbox itself holds the state - no gr.State in the output (which
        # avoids type conflicts in the mixed output array).
        def _apply_reveal(reveal: bool):
            # Guard each sub-function separately, so that a failure in one of them
            # (e.g. LiteLLM unreachable in get_virtual_keys_table) does not crash
            # the whole toggle. Gradio expects a value for every output - on error
            # we return gr.update() (= no change).
            def _safe(fn, *args):
                try:
                    return fn(*args)
                except Exception as e:
                    print(f"[reveal-toggle] {getattr(fn, '__name__', fn)} fehlgeschlagen: {e}")
                    return gr.update()
            # Master key fields: switch the display TYPE only, exactly as the HF
            # token field does. The full value is already loaded into the field and
            # type="password" only hides it visually. Do NOT set the copy button
            # via gr.update - some Gradio versions do not support it there and would
            # discard the entire update for that field, leaving it masked.
            # Switching the display type is the only approach that works
            # reliably; value updates on display fields are ignored.
            #
            #
            mk_type_update = gr.update(type="text" if reveal else "password")
            return (
                _safe(refresh_status, reveal),                # status_display
                _safe(get_infra_status, reveal),              # infra_display
                _safe(get_monitoring_status, reveal),         # monitoring_status
                _safe(get_direct_keys_table, reveal),         # direct_keys_table
                _safe(get_virtual_keys_table, reveal),        # virtual_keys_table
                gr.update(type="text" if reveal else "password"),  # hf_token_input
                mk_type_update,                               # api_key_display (settings tab)
                mk_type_update,                               # master_key_display (API keys tab)
            )
        reveal_secrets_toggle.change(
            fn=_apply_reveal,
            inputs=reveal_secrets_toggle,
            outputs=[status_display, infra_display, monitoring_status,
                     direct_keys_table, virtual_keys_table, hf_token_input,
                     api_key_display, master_key_display],
        )
    
    # ======================================================================
    # Auto-restore at startup
    # ======================================================================
    def auto_restore_on_startup():
        """Restores the state automatically when the manager starts."""
        models = config_mgr.get_all_models()
        models_to_start = [m for m in models if m.status == "running"]
        has_db = bool(config_mgr.config.db_password)
        has_monitoring = config_mgr.config.monitoring_enabled
        
        if not models_to_start and not has_db and not has_monitoring:
            print("   ℹ️  Nichts wiederherzustellen")
            return
        
        print(f"   🔄 Auto-Restore: {len(models_to_start)} Modell(e), DB={'ja' if has_db else 'nein'}, Monitoring={'ja' if has_monitoring else 'nein'}")
        
        # 1. MIG
        try:
            ok, msg = mig_mgr.restore_mig_config(CONFIG_DIR)
            if ok:
                print(f"   ✅ MIG: {msg}")
        except Exception as e:
            print(f"   ⚠️  MIG: {e}")
        
        # 2. PostgreSQL
        if has_db:
            try:
                ok, msg = docker_mgr.start_postgres(config_mgr.config.db_password)
                msg = _tl(msg)
                print(f"   {'✅' if ok else '⚠️'} PostgreSQL: {msg}")
            except Exception as e:
                print(f"   ⚠️  PostgreSQL: {e}")
        
        # 3. Models
        for model in models_to_start:
            replicas = max(1, getattr(model, "replicas", 1))
            if replicas <= 1:
                already = docker_mgr.get_container_status(model.name) == "running"
            else:
                already = sum(1 for rn in _get_replica_names(model.name, replicas) if docker_mgr.get_container_status(rn) == "running") == replicas
            if already:
                print(f"   ✅ {model.name}: läuft bereits")
                continue
            try:
                result_msg, _, _ = start_model(model.name)
                print(f"   ✅ {model.name}: gestartet")
            except Exception as e:
                config_mgr.update_model(model.name, status="stopped")
                print(f"   ❌ {model.name}: {e}")
        
        # 4. LiteLLM
        try:
            update_litellm_config()
            result = start_litellm()
            print(f"   ✅ LiteLLM: {result[:60]}")
        except Exception as e:
            print(f"   ⚠️  LiteLLM: {e}")
        
        # 5. Caddy
        try:
            update_caddy_config()
            print("   ✅ Caddy-Config aktualisiert")
        except Exception as e:
            print(f"   ⚠️  Caddy: {e}")
        
        # 6. Monitoring
        if has_monitoring:
            try:
                result = start_monitoring()
                print(f"   ✅ Monitoring gestartet")
            except Exception as e:
                print(f"   ⚠️  Monitoring: {e}")
        
        print("   ✅ Auto-Restore abgeschlossen")
    
    # The restore must run only ONCE per process: main() creates two language
    # instances of this app (see I18N). A second pass would tear down MIG
    # partitions underneath running containers and needlessly recreate LiteLLM
    # and the monitoring stack.
    if not _STARTUP_RESTORE_DONE:
        _STARTUP_RESTORE_DONE = True
        try:
            auto_restore_on_startup()
        except Exception as e:
            print(f"   ⚠️  Auto-Restore Fehler: {e}")
    
    return app


# =============================================================================
# Main
# =============================================================================

def main():
    """Main entry point."""
    print("═" * 60)
    print("        LLM Manager")
    print("═" * 60)
    print()
    
    # GPU discovery
    print("🔍 Erkenne GPUs...")
    if gpu_discovery.total_gpus == 0:
        print("   ❌ Keine NVIDIA-GPUs gefunden!")
        print("\n   Bitte stellen Sie sicher, dass:")
        print("   - NVIDIA-Treiber installiert sind: nvidia-smi")
        print("   - NVIDIA Container Toolkit installiert ist")
        return 1
    
    print(f"   ✅ {gpu_discovery.get_system_summary()}")
    for gpu in gpu_discovery.gpus:
        print(f"      GPU {gpu.index}: {gpu.name} ({gpu.memory_gb} GB)")
    if gpu_discovery.has_nvlink:
        print(f"   🔗 NVLink erkannt ({len(gpu_discovery.nvlink_pairs)} Verbindungen)")
    if gpu_discovery.is_heterogeneous:
        print(f"   ℹ️  Verschiedene GPU-Typen — bei Tensor Parallelism (TP>1) gilt der kleinste VRAM ({gpu_discovery.get_min_gpu_memory_gb()} GB)")
    print(f"   🖥️  System-RAM: {gpu_discovery.system_ram_gb} GB")
    print(f"   📦 Docker SHM: {gpu_discovery.get_recommended_shm_size()}")
    print()
    
    # Check the Docker connection
    print("🔍 Prüfe Docker-Verbindung...")
    try:
        docker_mgr = DockerManager()
        print("   ✅ Docker OK")
    except RuntimeError as e:
        print(f"   ❌ {e}")
        print("\n   Bitte stellen Sie sicher, dass:")
        print("   - Docker läuft (systemctl start docker / Docker Desktop starten)")
        print("   - Sie Zugriff haben: sudo usermod -aG docker $USER")
        print("   - NVIDIA Container Toolkit installiert ist")
        return 1
    
    # Load the configuration
    print(f"📁 Lade Konfiguration aus {CONFIG_DIR}...")
    config_mgr = ConfigManager(CONFIG_DIR)
    print(f"   ✅ {len(config_mgr.config.models)} Modelle konfiguriert")
    
    # Connect the Docker manager to the config (for image versions)
    docker_mgr.set_config(config_mgr.config)
    
    # Show the configured image versions (with latest resolution)
    print("🐳 Docker Images:")
    for label, image_name in [
        ("vLLM", docker_mgr.get_vllm_image()),
        ("LiteLLM", docker_mgr.get_litellm_image()),
        ("Caddy", docker_mgr.get_caddy_image()),
    ]:
        tag = image_name.split(":")[-1] if ":" in image_name else "latest"
        try:
            img = docker_mgr.client.images.get(image_name)
            resolved = docker_mgr._resolve_image_version(img)
            if resolved and tag in ("latest", "main-latest"):
                print(f"   ✅ {label}: {tag} → {resolved}")
            elif resolved and resolved != tag:
                print(f"   ✅ {label}: {tag} ({resolved})")
            else:
                print(f"   ✅ {label}: {tag}")
        except docker.errors.ImageNotFound:
            print(f"   ❌ {label}: {image_name} — nicht installiert")
    
    # Check the MIG status and restore it if needed
    if mig_mgr.is_mig_supported():
        print("🔲 MIG-Status:")
        mig_found = False
        for gpu in gpu_discovery.gpus:
            status = mig_mgr.get_mig_status(gpu.index)
            if status["enabled"]:
                mig_found = True
                instances = status["instances"]
                profiles = [inst.profile for inst in instances]
                print(f"   ✅ GPU {gpu.index}: MIG aktiv — {len(instances)} Instanzen ({', '.join(profiles)})")
        
        if not mig_found:
            # Try to restore the saved config
            mig_config_file = CONFIG_DIR / "mig_config.json"
            if mig_config_file.exists():
                print("   🔄 Stelle gespeicherte MIG-Konfiguration wieder her...")
                ok, msg = mig_mgr.restore_mig_config(CONFIG_DIR)
                if ok:
                    print(f"   ✅ {msg}")
                else:
                    print(f"   ⚠️ {msg}")
            else:
                print("   ℹ️  MIG unterstützt, aber nicht aktiviert")
    
    # Initialise the cache manager
    print(f"📦 Initialisiere Modell-Cache in {HF_CACHE_DIR}...")
    cache_mgr = CacheManager(HF_CACHE_DIR)
    stats = cache_mgr.get_cache_stats()
    print(f"   ✅ {stats['model_count']} Modelle im Cache ({stats['total_size_str']})")
    
    # Initialise the energy monitor
    print("⚡ Initialisiere Energie-Monitor...")
    energy_mgr = EnergyMonitor(config_mgr, sample_interval=2.0, max_samples=3600)
    print("   ✅ Energie-Monitor bereit (Sampling alle 2s)")
    
    # Create the Gradio app
    print("🌐 Erstelle Web-Interface...")
    app = create_app(config_mgr, docker_mgr, cache_mgr, energy_mgr, lang="de")
    app_en = create_app(config_mgr, docker_mgr, cache_mgr, energy_mgr, lang="en")
    
    print()
    print("═" * 60)
    print(f"   🚀 Server startet auf http://{SERVER_HOST}:{SERVER_PORT}")
    print()
    print("   ⚠️  Zugriff nur über SSH-Tunnel möglich!")
    print()
    print("   SSH-Tunnel Befehl (auf Ihrem lokalen Rechner):")
    print(f"   ssh -L {SERVER_PORT}:localhost:{SERVER_PORT} user@gpu-host")
    print()
    print(f"   Dann im Browser: http://localhost:{SERVER_PORT}")
    print("═" * 60)
    print()
    
    _mount_ok = True
    try:  # Deliberately narrow: ONLY the imports - a failure during the server
        import fastapi                      # run itself must not end up in a
        import uvicorn                      # second server on the same port.
        from fastapi.responses import RedirectResponse
    except ImportError as exc:
        _mount_ok = False
        print(f"⚠️ Zweisprachiger Betrieb nicht moeglich ({exc}) — Fallback: nur Deutsch.")

    if _mount_ok:
        # Handler errors show up in the UI: mount_gradio_app() defaults to
        # show_error=True (unlike launch()).
        web = fastapi.FastAPI()

        @web.get("/")
        def _i18n_root(request: fastapi.Request):
            return RedirectResponse(_i18n_pick_lang(request.headers.get("accept-language")))

        web = _GRADIO_MODULE.mount_gradio_app(web, app, path="/de")
        web = _GRADIO_MODULE.mount_gradio_app(web, app_en, path="/en")
        # log_level="warning": no uvicorn access log for heartbeat/SSE in the journal
        uvicorn.run(web, host=SERVER_HOST, port=SERVER_PORT, log_level="warning")
    else:
        app.launch(
            server_name=SERVER_HOST,
            server_port=SERVER_PORT,
            share=False,
            show_error=True,
            quiet=False
        )
    
    return 0


if __name__ == "__main__":
    exit(main())
