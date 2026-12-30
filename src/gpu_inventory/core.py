import csv
import json
import shutil
import subprocess


def parse_nvidia_smi_csv(text):
    rows = []
    reader = csv.DictReader(line for line in text.splitlines() if line.strip())
    for raw_row in reader:
        row = {str(key).strip(): value for key, value in raw_row.items()}
        rows.append({
            "index": row.get("index", "").strip(),
            "name": row.get("name", "").strip(),
            "memory_total_mib": float(row.get("memory.total [MiB]", "0").strip().split()[0] or 0),
            "memory_used_mib": float(row.get("memory.used [MiB]", "0").strip().split()[0] or 0),
            "driver_version": row.get("driver_version", "").strip(),
            "cuda_version": row.get("cuda_version", "").strip(),
        })
    return rows


def classify_vram(memory_mib):
    gib = memory_mib / 1024
    if gib >= 40:
        return "large-local-models"
    if gib >= 24:
        return "30b-class-quants"
    if gib >= 16:
        return "13b-class-quants"
    if gib >= 8:
        return "7b-class-quants"
    if gib > 0:
        return "small-models-only"
    return "unknown"


def nvidia_smi_report():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "gpus": [], "error": "nvidia-smi not found"}
    # CUDA compatibility is not a portable per-GPU query field.
    query = "index,name,memory.total,memory.used,driver_version"
    try:
        proc = subprocess.run([exe, "--query-gpu=" + query, "--format=csv"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "gpus": [], "error": str(exc)}
    if proc.returncode != 0:
        return {"available": False, "gpus": [], "error": proc.stderr.strip()}
    gpus = parse_nvidia_smi_csv(proc.stdout)
    for gpu in gpus:
        gpu["vram_tier"] = classify_vram(gpu["memory_total_mib"])
    return {"available": True, "gpus": gpus, "error": None}


def torch_visibility():
    try:
        import torch  # type: ignore
    except ImportError:
        return {"installed": False, "cuda_available": False, "devices": []}
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            devices.append({"index": index, "name": torch.cuda.get_device_name(index), "capability": ".".join(map(str, torch.cuda.get_device_capability(index)))})
    return {"installed": True, "cuda_available": torch.cuda.is_available(), "devices": devices, "torch_version": torch.__version__, "torch_cuda": torch.version.cuda}


def build_report():
    return {"nvidia_smi": nvidia_smi_report(), "torch": torch_visibility()}
