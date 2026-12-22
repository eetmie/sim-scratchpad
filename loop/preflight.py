"""Is this computer ready for a test suite? Disk, memory, a free GPU, and the valve models.

    python3 loop/preflight.py               # exit 0 when ready, else say what is in the way

eval.py asks before every suite: it waits (--wait) for memory and the GPU, which pass by themselves, and stops for the
rest.
On 2026-12-21 a full disk and two suites side by side (out of memory) each cost a pair of suites.
"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
sys.path.insert(0, str(ROOT))
from actuator_repo import actuator_checkout  # noqa: E402

MIN_DISK = 20 << 30  # a clean suite records about 3 GB; collect_night.py keeps the same reserve
MIN_MEMORY = 14 << 30  # the room process peaked at 12.5 GB (it009)
MIN_GPU_MIB, MAX_GPU_LOAD = 8000, 40  # free memory; mean load [%], the desktop alone stays well under it
SAMPLES = 5  # one GPU reading a second


def available_memory():
    line = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable"))
    return int(line.split()[1]) << 10


def gpu():
    """(free memory [MiB], mean load [%]) over SAMPLES seconds."""
    readings = []
    for sample in range(SAMPLES):
        if sample:
            time.sleep(1)
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        readings.append([float(value) for value in out.splitlines()[0].split(",")])
    return min(r[0] for r in readings), sum(r[1] for r in readings) / SAMPLES


def check():
    """(what needs a person, what may pass by itself), both lists of sentences."""
    stuck, busy = [], []
    logs = ROOT / "logs"
    free = shutil.disk_usage(logs if logs.exists() else ROOT).free
    if free < MIN_DISK:
        stuck.append(f"disk: {free >> 30} GB free, needs {MIN_DISK >> 30}")
    try:
        actuator_checkout()
    except FileNotFoundError as error:
        stuck.append(f"valve models: {error}")
    memory = available_memory()
    if memory < MIN_MEMORY:
        busy.append(f"memory: {memory >> 30} GB available, needs {MIN_MEMORY >> 30}")
    try:
        mib, load = gpu()
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        stuck.append(f"GPU: nvidia-smi gave no reading ({error})")
    else:
        if mib < MIN_GPU_MIB:
            busy.append(f"GPU memory: {mib:.0f} MiB free, needs {MIN_GPU_MIB}")
        if load > MAX_GPU_LOAD:
            busy.append(f"GPU in use: {load:.0f} % load")
    return stuck, busy


def main():
    stuck, busy = check()
    for reason in stuck + busy:
        print("NOT READY " + reason)
    if not stuck + busy:
        print(f"ready; valve models from {actuator_checkout()}")
    return 1 if stuck + busy else 0


if __name__ == "__main__":
    sys.exit(main())
