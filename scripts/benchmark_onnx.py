"""Fair End-to-End CPU Inference Benchmark: PyTorch (.pt) vs Ultralytics-ONNX vs Production Pure ONNX.

Methodological guarantees:
  1. Every backend runs in an isolated child process for true Peak RSS (MB) measurement.
  2. Every backend runs FULL end-to-end segmentation:
     Preprocess -> Forward Pass -> Confidence Filter + NMS -> Mask Prototype Decoding + Resize.
  3. Thread count is explicitly pinned (`torch.set_num_threads(threads)` / `intra_op_num_threads=threads`).
  4. `Pure ONNX Runtime` benchmarks the exact production class (`app.onnx_seg.OnnxYoloSegmenter`)
     used by `app/vision.py`, and computes its own independent Mask mAP50 / mAP50-95 on CarDD test.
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEST_IMG_DIR = PROJECT_ROOT / "datasets" / "cardd_yolo" / "images" / "test"
TEST_LBL_DIR = PROJECT_ROOT / "datasets" / "cardd_yolo" / "labels" / "test"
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
    """Return process Peak Working Set / RSS in MB (Windows 64-bit & Linux safe)."""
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
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def run_ultralytics_worker(backend: str, num_images: int, warmup: int, threads: int) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    dmg_path = WEIGHTS[backend]["damage"]
    parts_path = WEIGHTS[backend]["parts"]
    assert dmg_path.exists() and parts_path.exists(), f"Missing weights for {backend}"

    dmg_model = YOLO(str(dmg_path), task="segment")
    parts_model = YOLO(str(parts_path), task="segment")

    all_imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))
    warmup_imgs = all_imgs[:warmup]
    bench_imgs = all_imgs[warmup : warmup + num_images]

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
        "threads": threads,
        "includes_full_postprocessing": True,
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


def run_pure_onnx_worker(num_images: int, warmup: int, threads: int) -> dict[str, Any]:
    """Full end-to-end production Pure ONNX Runtime benchmark (Preprocess + Inference + NMS + Masks)."""
    from app.onnx_seg import OnnxYoloSegmenter

    dmg_path = WEIGHTS["onnx"]["damage"]
    parts_path = WEIGHTS["onnx"]["parts"]
    assert dmg_path.exists() and parts_path.exists(), "Missing ONNX weights"

    dmg_seg = OnnxYoloSegmenter(dmg_path, imgsz=800, intra_op_threads=threads)
    parts_seg = OnnxYoloSegmenter(parts_path, imgsz=768, intra_op_threads=threads)

    all_imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))
    warmup_imgs = all_imgs[:warmup]
    bench_imgs = all_imgs[warmup : warmup + num_images]

    for p in warmup_imgs:
        img = _read_bgr(p)
        dmg_seg.predict(img, conf=0.25)
        parts_seg.predict(img, conf=0.25)

    combined_ms: list[float] = []
    damage_ms: list[float] = []
    parts_ms: list[float] = []

    for p in bench_imgs:
        img = _read_bgr(p)
        t0 = time.perf_counter()
        dmg_seg.predict(img, conf=0.25)
        t1 = time.perf_counter()
        parts_seg.predict(img, conf=0.25)
        t2 = time.perf_counter()

        damage_ms.append((t1 - t0) * 1000.0)
        parts_ms.append((t2 - t1) * 1000.0)
        combined_ms.append((t2 - t0) * 1000.0)

    dmg_mb = round(dmg_path.stat().st_size / (1024 * 1024), 1)
    parts_mb = round(parts_path.stat().st_size / (1024 * 1024), 1)

    return {
        "backend": "pure_onnx",
        "threads": threads,
        "includes_full_postprocessing": True,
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


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def eval_pure_onnx_map_worker(threads: int) -> dict[str, float]:
    """Independently compute Mask mAP50 and Mask mAP50-95 for OnnxYoloSegmenter on CarDD test."""
    from app.onnx_seg import OnnxYoloSegmenter

    seg = OnnxYoloSegmenter(WEIGHTS["onnx"]["damage"], imgsz=800, intra_op_threads=threads)
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    num_classes = seg.num_classes

    # Per-class lists of (conf, tp_array_len_10) and total GT count
    stats_conf: list[list[float]] = [[] for _ in range(num_classes)]
    stats_tp: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    gt_counts = np.zeros(num_classes, dtype=np.int64)

    for img_path in sorted(TEST_IMG_DIR.glob("*.jpg")):
        img = _read_bgr(img_path)
        h, w = img.shape[:2]

        # Load ground-truth polygon masks
        lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
        gt_by_cls: dict[int, list[np.ndarray]] = {}
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                cid = int(parts[0])
                coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
                coords[:, 0] *= w
                coords[:, 1] *= h
                canvas = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(canvas, [np.round(coords).astype(np.int32).reshape((-1, 1, 2))], 1)
                gt_by_cls.setdefault(cid, []).append(canvas > 0)
                gt_counts[cid] += 1

        pred = seg.predict(img, conf=0.01, iou=0.70, max_det=100)
        if len(pred.scores) == 0:
            continue

        order = np.argsort(-pred.scores)
        for cid in range(num_classes):
            cls_indices = [int(i) for i in order if int(pred.class_ids[i]) == cid]
            if not cls_indices:
                continue
            gt_masks = gt_by_cls.get(cid, [])
            matched = np.zeros((len(iou_thresholds), len(gt_masks)), dtype=bool)

            for i in cls_indices:
                p_mask = pred.masks[i]
                p_score = float(pred.scores[i])
                tp_row = np.zeros(len(iou_thresholds), dtype=np.float32)

                if gt_masks and p_mask.any():
                    ious = np.zeros(len(gt_masks), dtype=np.float32)
                    for g_idx, g_mask in enumerate(gt_masks):
                        inter = int(np.logical_and(p_mask, g_mask).sum())
                        if inter > 0:
                            union = int(np.logical_or(p_mask, g_mask).sum())
                            ious[g_idx] = inter / float(union)
                    for t_idx, thr in enumerate(iou_thresholds):
                        best_g = -1
                        best_iou = float(thr)
                        for g_idx in range(len(gt_masks)):
                            if not matched[t_idx, g_idx] and ious[g_idx] >= best_iou:
                                best_iou = float(ious[g_idx])
                                best_g = g_idx
                        if best_g >= 0:
                            matched[t_idx, best_g] = True
                            tp_row[t_idx] = 1.0

                stats_conf[cid].append(p_score)
                stats_tp[cid].append(tp_row)

    ap_matrix = np.zeros((num_classes, len(iou_thresholds)), dtype=np.float64)
    for cid in range(num_classes):
        n_gt = int(gt_counts[cid])
        if n_gt == 0 or len(stats_conf[cid]) == 0:
            continue
        confs = np.array(stats_conf[cid], dtype=np.float32)
        tps = np.stack(stats_tp[cid], axis=0)  # (M, 10)
        order = np.argsort(-confs)
        tps = tps[order]
        for t_idx in range(len(iou_thresholds)):
            tp_cum = np.cumsum(tps[:, t_idx])
            fp_cum = np.cumsum(1.0 - tps[:, t_idx])
            rec = tp_cum / float(n_gt)
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            ap_matrix[cid, t_idx] = _compute_ap_101(rec, prec)

    return {
        "mask_map50": round(float(ap_matrix[:, 0].mean()), 4),
        "mask_map50_95": round(float(ap_matrix.mean()), 4),
        "independent_eval": True,
    }


def eval_ultralytics_map_worker(backend: str) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    dmg_path = WEIGHTS[backend]["damage"]
    model = YOLO(str(dmg_path), task="segment")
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
        "independent_eval": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair E2E CPU Benchmark: PyTorch vs ONNX Runtime")
    parser.add_argument("--worker", choices=["pytorch", "onnx", "pure_onnx"], default=None)
    parser.add_argument("--map-worker", choices=["pytorch", "onnx", "pure_onnx"], default=None)
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--reuse-ultralytics-map", action="store_true")
    args = parser.parse_args()

    if args.worker == "pure_onnx":
        print("__BENCH_JSON__:" + json.dumps(run_pure_onnx_worker(args.num_images, args.warmup, args.threads)))
        return
    if args.worker:
        print("__BENCH_JSON__:" + json.dumps(run_ultralytics_worker(args.worker, args.num_images, args.warmup, args.threads)))
        return
    if args.map_worker == "pure_onnx":
        print("__MAP_JSON__:" + json.dumps(eval_pure_onnx_map_worker(args.threads)))
        return
    if args.map_worker:
        print("__MAP_JSON__:" + json.dumps(eval_ultralytics_map_worker(args.map_worker)))
        return

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    import onnxruntime as ort
    import torch

    prev_map: dict[str, Any] = {}
    if args.reuse_ultralytics_map and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for k in ("pytorch", "onnx"):
            if k in prev.get("backends", {}) and "cardd_test_accuracy" in prev["backends"][k]:
                prev_map[k] = prev["backends"][k]["cardd_test_accuracy"]

    env_info = {
        "cpu": get_cpu_name(),
        "logical_cores": os.cpu_count(),
        "pinned_threads": args.threads,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "input_sizes": {"damage": 800, "parts": 768},
        "warmup_images": args.warmup,
        "benchmark_images": args.num_images,
        "full_e2e_postprocessing": True,
    }
    print(f"Environment: {env_info['cpu']} (pinned threads={args.threads})")

    results: dict[str, Any] = {"environment": env_info, "backends": {}}

    for backend in ("pytorch", "onnx", "pure_onnx"):
        print(f"\n>>> Benchmarking {backend.upper()} E2E on CPU ({args.num_images} images, threads={args.threads})...")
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

        if backend in prev_map:
            data["cardd_test_accuracy"] = prev_map[backend]
        else:
            print(f">>> Independently evaluating CarDD Test Mask mAP50-95 for {backend.upper()}...")
            map_proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--map-worker",
                    backend,
                    "--threads",
                    str(args.threads),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            map_line = [ln for ln in map_proc.stdout.splitlines() if ln.startswith("__MAP_JSON__:")][-1]
            data["cardd_test_accuracy"] = json.loads(map_line.split("__MAP_JSON__:", 1)[1])

        results["backends"][backend] = data
        lat = data["latency_ms"]
        acc = data["cardd_test_accuracy"]
        print(
            f"    {backend.upper()} -> Mean={lat['combined_mean']} ms | P95={lat['combined_p95']} ms | "
            f"Peak RAM={data['peak_rss_mb']} MB | Size={data['model_size_mb']['combined']} MB | "
            f"Mask mAP50={acc['mask_map50']} | Mask mAP50-95={acc['mask_map50_95']}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved fair E2E benchmark JSON to: {OUT_JSON}")


if __name__ == "__main__":
    main()
