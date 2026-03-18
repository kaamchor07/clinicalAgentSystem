import json
from pathlib import Path
import os
import psutil
import platform
import time

def generate_system_metrics_test():
    print("--- Generating system_metrics_test.json ---")
    start_time = time.time()

    metrics = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "disk_total_gb": round(psutil.disk_usage(os.getcwd()).total / (1024**3), 2),
        "disk_free_gb": round(psutil.disk_usage(os.getcwd()).free / (1024**3), 2),
        "process_ram_gb": round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 3),
    }

    # GPU (optional, if available)
    try:
        import torch
        metrics["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            metrics["cuda_device_name"] = torch.cuda.get_device_name(0)
            metrics["cuda_total_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except Exception:
        metrics["cuda_available"] = False

    metrics["timestamp"] = int(time.time())
    metrics["collection_duration_s"] = round(time.time() - start_time, 3)

    for path in [Path("system_metrics_test.json"), Path("system_metrics.json")]:
        with open(path, 'w') as f:
            json.dump(metrics, f, indent=2)
    print("Done.")

if __name__ == "__main__":
    generate_system_metrics_test()

