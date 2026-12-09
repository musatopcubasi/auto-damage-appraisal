"""CPU Inference Benchmark: PyTorch (.pt) vs ONNX Runtime (.onnx).

Runs each backend in an isolated child process to measure true Peak RSS (RAM),
Mean/P50/P95 dual-model CPU latency (damage + car parts) on 50 CarDD test images
after 3 warmup runs, model artifact sizes, and CarDD test Mask mAP50-95 parity.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMG_DIR = PROJECT_ROOT / "datasets" / "cardd_yolo" / "images" / "test"
DATA_YAML = PROJECT_ROOT / "datasets" / "cardd_yolo" / "cardd.yaml"
OUT_JSON = PROJECT_ROOT / "runs" / "benchmarks" / "onnx_vs_pytorch.json"

WEIGHTS = {
    "pytorch": {
        "damage": PROJECT_ROOT / "weights" / "damageyolo26.pt",
        "parts": PROJECT_ROOT / "weights" / "parts_segmentation.pt",
    },
    "onnx": {
        "damage": PROJECT_ROOT / "weights" / "damageyolo26.onnx",
        "parts": PROJECT_ROOT / "weights" / "parts_segmentation.onnx",
    },
}


def get_peak_rss_mb() -> float:
    """Return process Peak Working Set / RSS in MB (Windows & Linux compatible)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)
        return 0.0
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def get_cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _read_bgr(path: Path) -> np.ndarray:
    """Unicode-safe image loader (handles Windows paths like Masaüstü)."""
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def run_worker(backend: str, num_images: int, warmup: int) -> dict[str, Any]:
    from ultralytics import YOLO

    dmg_path = WEIGHTS[backend]["damage"]
    parts_path = WEIGHTS[backend]["parts"]
    assert dmg_path.exists() and parts_path.exists(), f"Missing weights for {backend}"

    dmg_model = YOLO(str(dmg_path), task="segment")
    parts_model = YOLO(str(parts_path), task="segment")

    all_imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))
    warmup_imgs = all_imgs[:warmup]
    bench_imgs = all_imgs[warmup : warmup + num_images]

    # Warmup passes (not timed)
    for p in warmup_imgs:
        img = _read_bgr(p)
        dmg_model.predict(source=img, imgsz=800, conf=0.25, device="cpu", verbose=False)
        parts_model.predict(source=img, imgsz=768, conf=0.25, device="cpu", verbose=False)

    combined_ms: list[float] = []
    damage_ms: list[float] = []
    parts_ms: list[float] = []

    for p in bench_imgs:
        img = _read_bgr(p)
        t0 = time.perf_counter()
        dmg_model.predict(source=img, imgsz=800, conf=0.25, device="cpu", verbose=False)
        t1 = time.perf_counter()
        parts_model.predict(source=img, imgsz=768, conf=0.25, device="cpu", verbose=False)
        t2 = time.perf_counter()

        damage_ms.append((t1 - t0) * 1000.0)
        parts_ms.append((t2 - t1) * 1000.0)
        combined_ms.append((t2 - t0) * 1000.0)

    dmg_mb = round(dmg_path.stat().st_size / (1024 * 1024), 1)
    parts_mb = round(parts_path.stat().st_size / (1024 * 1024), 1)

    return {
        "backend": backend,
        "num_images": len(bench_imgs),
        "warmup": warmup,
        "model_size_mb": {
            "damage": dmg_mb,
            "parts": parts_mb,
            "combined": round(dmg_mb + parts_mb, 1),
        },
        "latency_ms": {
            "combined_mean": round(float(np.mean(combined_ms)), 1),
            "combined_p50": round(float(np.percentile(combined_ms, 50)), 1),
            "combined_p95": round(float(np.percentile(combined_ms, 95)), 1),
            "damage_mean": round(float(np.mean(damage_ms)), 1),
            "parts_mean": round(float(np.mean(parts_ms)), 1),
        },
        "peak_rss_mb": get_peak_rss_mb(),
    }


def eval_map_worker(backend: str) -> dict[str, float]:
    import torch
    from ultralytics import YOLO

    dmg_path = WEIGHTS[backend]["damage"]
    model = YOLO(str(dmg_path), task="segment")
    # ONNX validates on CPU batch=1 (static export shape); PyTorch uses GPU if available (identical FP32 math)
    device = "cpu" if backend == "onnx" else ("0" if torch.cuda.is_available() else "cpu")
    batch = 1 if backend == "onnx" else 16
    val_res = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=800,
        batch=batch,
        device=device,
        verbose=False,
        plots=False,
    )
    return {
        "mask_map50": round(float(val_res.seg.map50), 4),
        "mask_map50_95": round(float(val_res.seg.map), 4),
        "box_map50": round(float(val_res.box.map50), 4),
        "box_map50_95": round(float(val_res.box.map), 4),
    }


def _letterbox_nchw(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Fast YOLO-compatible letterbox resize + RGB NCHW float32 preprocessing (no PyTorch)."""
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
    return blob[None, ...]


def run_pure_onnx_worker(num_images: int, warmup: int, threads: int) -> dict[str, Any]:
    """Pure ONNX Runtime inference worker with ZERO torch / ultralytics imports."""
    import onnxruntime as ort

    dmg_path = WEIGHTS["onnx"]["damage"]
    parts_path = WEIGHTS["onnx"]["parts"]
    assert dmg_path.exists() and parts_path.exists(), "Missing ONNX weights"

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    dmg_sess = ort.InferenceSession(str(dmg_path), sess_options=opts, providers=["CPUExecutionProvider"])
    parts_sess = ort.InferenceSession(str(parts_path), sess_options=opts, providers=["CPUExecutionProvider"])
    dmg_in = dmg_sess.get_inputs()[0].name
    parts_in = parts_sess.get_inputs()[0].name

    all_imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))
    warmup_imgs = all_imgs[:warmup]
    bench_imgs = all_imgs[warmup : warmup + num_images]

    for p in warmup_imgs:
        img = _read_bgr(p)
        dmg_sess.run(None, {dmg_in: _letterbox_nchw(img, 800)})
        parts_sess.run(None, {parts_in: _letterbox_nchw(img, 768)})

    combined_ms: list[float] = []
    damage_ms: list[float] = []
    parts_ms: list[float] = []

    for p in bench_imgs:
        img = _read_bgr(p)
        t0 = time.perf_counter()
        dmg_sess.run(None, {dmg_in: _letterbox_nchw(img, 800)})
        t1 = time.perf_counter()
        parts_sess.run(None, {parts_in: _letterbox_nchw(img, 768)})
        t2 = time.perf_counter()

        damage_ms.append((t1 - t0) * 1000.0)
        parts_ms.append((t2 - t1) * 1000.0)
        combined_ms.append((t2 - t0) * 1000.0)

    dmg_mb = round(dmg_path.stat().st_size / (1024 * 1024), 1)
    parts_mb = round(parts_path.stat().st_size / (1024 * 1024), 1)

    return {
        "backend": "pure_onnx",
        "intra_op_num_threads": threads,
        "num_images": len(bench_imgs),
        "warmup": warmup,
        "model_size_mb": {
            "damage": dmg_mb,
            "parts": parts_mb,
            "combined": round(dmg_mb + parts_mb, 1),
        },
        "latency_ms": {
            "combined_mean": round(float(np.mean(combined_ms)), 1),
            "combined_p50": round(float(np.percentile(combined_ms, 50)), 1),
            "combined_p95": round(float(np.percentile(combined_ms, 95)), 1),
            "damage_mean": round(float(np.mean(damage_ms)), 1),
            "parts_mean": round(float(np.mean(parts_ms)), 1),
        },
        "peak_rss_mb": get_peak_rss_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch (.pt) vs ONNX (.onnx) on CPU")
    parser.add_argument("--worker", choices=["pytorch", "onnx", "pure_onnx"], default=None)
    parser.add_argument("--map-worker", choices=["pytorch", "onnx"], default=None)
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skip-map", action="store_true", help="Reuse existing mAP50-95 from previous run")
    args = parser.parse_args()

    if args.worker == "pure_onnx":
        res = run_pure_onnx_worker(num_images=args.num_images, warmup=args.warmup, threads=args.threads)
        print("__BENCH_JSON__:" + json.dumps(res))
        return

    if args.worker:
        res = run_worker(args.worker, num_images=args.num_images, warmup=args.warmup)
        print("__BENCH_JSON__:" + json.dumps(res))
        return

    if args.map_worker:
        res = eval_map_worker(args.map_worker)
        print("__MAP_JSON__:" + json.dumps(res))
        return

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    import onnxruntime as ort
    import torch

    prev_map: dict[str, Any] = {}
    if args.skip_map and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for k in ("pytorch", "onnx"):
            if k in prev.get("backends", {}) and "cardd_test_accuracy" in prev["backends"][k]:
                prev_map[k] = prev["backends"][k]["cardd_test_accuracy"]

    env_info = {
        "cpu": get_cpu_name(),
        "logical_cores": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "pure_onnx_intra_op_threads": args.threads,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "input_sizes": {"damage": 800, "parts": 768},
        "warmup_images": args.warmup,
        "benchmark_images": args.num_images,
    }
    print(f"Environment: {env_info['cpu']} ({env_info['logical_cores']} logical cores)")

    results: dict[str, Any] = {"environment": env_info, "backends": {}}

    for backend in ("pytorch", "onnx", "pure_onnx"):
        print(f"\n>>> Benchmarking {backend.upper()} on CPU ({args.num_images} images, {args.warmup} warmup)...")
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                backend,
                "--num-images",
                str(args.num_images),
                "--warmup",
                str(args.warmup),
                "--threads",
                str(args.threads),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        bench_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("__BENCH_JSON__:")][-1]
        data = json.loads(bench_line.split("__BENCH_JSON__:", 1)[1])

        map_key = "onnx" if backend == "pure_onnx" else backend
        if map_key in prev_map:
            data["cardd_test_accuracy"] = prev_map[map_key]
        else:
            print(f">>> Evaluating CarDD Test mAP50-95 parity for {backend.upper()}...")
            map_proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--map-worker",
                    map_key,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            map_line = [ln for ln in map_proc.stdout.splitlines() if ln.startswith("__MAP_JSON__:")][-1]
            data["cardd_test_accuracy"] = json.loads(map_line.split("__MAP_JSON__:", 1)[1])
            prev_map[map_key] = data["cardd_test_accuracy"]

        results["backends"][backend] = data
        lat = data["latency_ms"]
        acc = data["cardd_test_accuracy"]
        print(
            f"    {backend.upper()} -> Mean={lat['combined_mean']} ms | P95={lat['combined_p95']} ms | "
            f"Peak RAM={data['peak_rss_mb']} MB | Size={data['model_size_mb']['combined']} MB | "
            f"Mask mAP50-95={acc['mask_map50_95']}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved ONNX benchmark JSON to: {OUT_JSON}")


if __name__ == "__main__":
    main()
