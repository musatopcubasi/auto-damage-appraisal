"""Standardized End-to-End CPU Benchmark: PyTorch (.pt) vs Ultralytics-ONNX vs Production Pure ONNX.

Methodological parity guarantees:
  1. Isolated child processes for true Peak RSS (MB) measurement.
  2. Identical inference parameters across ALL 3 backends:
       - Latency benchmark: conf=0.25, iou=0.70, max_det=100, imgsz=800/768, warmup=3, N=50.
       - Accuracy evaluation: conf=0.001, iou=0.70, max_det=100, imgsz=800 over all 374 CarDD test images.
  3. Single shared official `pycocotools` COCOeval(iouType="segm") against CarDD's official
     `instances_test2017.json` for ALL 3 backends (same RLE encoder, same evaluator).
  4. Explicit thread documentation:
       - PyTorch: `torch.set_num_threads(threads)`
       - Pure ONNX: `SessionOptions.intra_op_num_threads = threads`
       - Ultralytics-ONNX: `torch.set_num_threads(threads)` (internal ORT session uses Ultralytics defaults)
  5. Direct preprocessing & mask-decoding parity check (mean matched Mask IoU: PyTorch vs Pure ONNX).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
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

TEST_IMG_DIR = PROJECT_ROOT / "CarDD_release" / "CarDD_COCO" / "test2017"
COCO_TEST_JSON = PROJECT_ROOT / "CarDD_release" / "CarDD_COCO" / "annotations" / "instances_test2017.json"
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

# Shared inference hyperparameters
BENCH_CONF = 0.25
BENCH_IOU = 0.70
BENCH_MAX_DET = 100

EVAL_CONF = 0.001
EVAL_IOU = 0.70
EVAL_MAX_DET = 100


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
        dmg_model.predict(
            source=img, imgsz=800, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET, retina_masks=True, device="cpu", verbose=False
        )
        parts_model.predict(
            source=img, imgsz=768, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET, retina_masks=True, device="cpu", verbose=False
        )

    combined_ms: list[float] = []
    damage_ms: list[float] = []
    parts_ms: list[float] = []

    for p in bench_imgs:
        img = _read_bgr(p)
        t0 = time.perf_counter()
        dmg_model.predict(
            source=img, imgsz=800, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET, retina_masks=True, device="cpu", verbose=False
        )
        t1 = time.perf_counter()
        parts_model.predict(
            source=img, imgsz=768, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET, retina_masks=True, device="cpu", verbose=False
        )
        t2 = time.perf_counter()

        damage_ms.append((t1 - t0) * 1000.0)
        parts_ms.append((t2 - t1) * 1000.0)
        combined_ms.append((t2 - t0) * 1000.0)

    dmg_mb = round(dmg_path.stat().st_size / (1024 * 1024), 1)
    parts_mb = round(parts_path.stat().st_size / (1024 * 1024), 1)

    return {
        "backend": backend,
        "thread_config": f"torch.set_num_threads({threads})"
        + (" (internal ORT session uses Ultralytics default)" if backend == "onnx" else ""),
        "params": {"conf": BENCH_CONF, "iou": BENCH_IOU, "max_det": BENCH_MAX_DET, "retina_masks": True},
        "num_images": len(bench_imgs),
        "warmup": warmup,
        "model_size_mb": {"damage": dmg_mb, "parts": parts_mb, "combined": round(dmg_mb + parts_mb, 1)},
        "latency_ms": {
            "combined_mean": round(float(np.mean(combined_ms)), 1),
            "combined_p50": round(float(np.percentile(combined_ms, 50)), 1),
            "combined_p95": round(float(np.percentile(combined_ms, 95)), 1),
            "damage_mean": round(float(np.mean(damage_ms)), 1),
            "parts_mean": round(float(np.mean(parts_ms)), 1),
        },
        "peak_rss_mb": get_peak_rss_mb(),
    }


def run_pure_onnx_worker(backend_mode: str, num_images: int, warmup: int, threads: int) -> dict[str, Any]:
    """Full end-to-end production benchmark (ONNX Runtime / OpenVINO FP32 / OpenVINO Auto)."""
    from app.onnx_seg import OnnxYoloSegmenter

    dmg_path = WEIGHTS["onnx"]["damage"]
    parts_path = WEIGHTS["onnx"]["parts"]
    assert dmg_path.exists() and parts_path.exists(), "Missing ONNX weights"

    if backend_mode == "openvino_auto":
        dmg_seg = OnnxYoloSegmenter(dmg_path, imgsz=800, backend="openvino", force_fp32=False)
        parts_seg = OnnxYoloSegmenter(parts_path, imgsz=768, backend="openvino", force_fp32=False)
        thr_cfg = "openvino LATENCY hint (auto precision)"
    elif backend_mode == "openvino_fp32":
        dmg_seg = OnnxYoloSegmenter(dmg_path, imgsz=800, backend="openvino", force_fp32=True)
        parts_seg = OnnxYoloSegmenter(parts_path, imgsz=768, backend="openvino", force_fp32=True)
        thr_cfg = "openvino LATENCY hint (forced FP32)"
    else:
        dmg_seg = OnnxYoloSegmenter(dmg_path, imgsz=800, intra_op_threads=threads, backend="onnxruntime")
        parts_seg = OnnxYoloSegmenter(parts_path, imgsz=768, intra_op_threads=threads, backend="onnxruntime")
        thr_cfg = f"ort.SessionOptions.intra_op_num_threads={threads}, inter_op=1"

    all_imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))
    warmup_imgs = all_imgs[:warmup]
    bench_imgs = all_imgs[warmup : warmup + num_images]

    for p in warmup_imgs:
        img = _read_bgr(p)
        dmg_seg.predict(img, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET)
        parts_seg.predict(img, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET)

    combined_ms: list[float] = []
    damage_ms: list[float] = []
    parts_ms: list[float] = []

    for p in bench_imgs:
        img = _read_bgr(p)
        t0 = time.perf_counter()
        dmg_seg.predict(img, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET)
        t1 = time.perf_counter()
        parts_seg.predict(img, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET)
        t2 = time.perf_counter()

        damage_ms.append((t1 - t0) * 1000.0)
        parts_ms.append((t2 - t1) * 1000.0)
        combined_ms.append((t2 - t0) * 1000.0)

    dmg_mb = round(dmg_path.stat().st_size / (1024 * 1024), 1)
    parts_mb = round(parts_path.stat().st_size / (1024 * 1024), 1)

    return {
        "backend": backend_mode,
        "thread_config": thr_cfg,
        "params": {"conf": BENCH_CONF, "iou": BENCH_IOU, "max_det": BENCH_MAX_DET, "retina_masks": True},
        "num_images": len(bench_imgs),
        "warmup": warmup,
        "model_size_mb": {"damage": dmg_mb, "parts": parts_mb, "combined": round(dmg_mb + parts_mb, 1)},
        "latency_ms": {
            "combined_mean": round(float(np.mean(combined_ms)), 1),
            "combined_p50": round(float(np.percentile(combined_ms, 50)), 1),
            "combined_p95": round(float(np.percentile(combined_ms, 95)), 1),
            "damage_mean": round(float(np.mean(damage_ms)), 1),
            "parts_mean": round(float(np.mean(parts_ms)), 1),
        },
        "peak_rss_mb": get_peak_rss_mb(),
    }


def eval_coco_worker(backend: str, threads: int) -> dict[str, Any]:
    """Shared official pycocotools COCOeval(iouType='segm') for ALL 3 backends."""
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(COCO_TEST_JSON))

    cat_ids = sorted(coco_gt.getCatIds())  # [1, 2, 3, 4, 5, 6] matching YOLO class 0..5
    img_ids = sorted(coco_gt.getImgIds())

    if backend in {"pure_onnx", "openvino_fp32", "openvino_auto"}:
        from app.onnx_seg import OnnxYoloSegmenter

        if backend == "openvino_auto":
            seg_model: Any = OnnxYoloSegmenter(WEIGHTS["onnx"]["damage"], imgsz=800, backend="openvino", force_fp32=False)
        elif backend == "openvino_fp32":
            seg_model = OnnxYoloSegmenter(WEIGHTS["onnx"]["damage"], imgsz=800, backend="openvino", force_fp32=True)
        else:
            seg_model = OnnxYoloSegmenter(WEIGHTS["onnx"]["damage"], imgsz=800, intra_op_threads=threads, backend="onnxruntime")
    else:
        import torch
        from ultralytics import YOLO
        from app.vision import extract_binary_masks

        torch.set_num_threads(threads)
        seg_model = YOLO(str(WEIGHTS[backend]["damage"]), task="segment")
        eval_device = "0" if (backend == "pytorch" and torch.cuda.is_available()) else "cpu"

    coco_dets: list[dict[str, Any]] = []
    for img_id in img_ids:
        info = coco_gt.loadImgs([img_id])[0]
        img = _read_bgr(TEST_IMG_DIR / info["file_name"])
        h, w = img.shape[:2]

        if backend in {"pure_onnx", "openvino_fp32", "openvino_auto"}:
            pred = seg_model.predict(img, conf=EVAL_CONF, iou=EVAL_IOU, max_det=EVAL_MAX_DET)
            cids = pred.class_ids.tolist()
            scores = pred.scores.tolist()
            masks = pred.masks
        else:
            res = seg_model.predict(
                source=img,
                imgsz=800,
                conf=EVAL_CONF,
                iou=EVAL_IOU,
                max_det=EVAL_MAX_DET,
                device=eval_device,
                verbose=False,
            )[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            masks = extract_binary_masks(res, (h, w))
            cids = [int(c) for c in res.boxes.cls.tolist()]
            scores = [float(s) for s in res.boxes.conf.tolist()]

        for cid, score, mask in zip(cids, scores, masks):
            if mask is None or not mask.any():
                continue
            rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            coco_dets.append(
                {
                    "image_id": int(img_id),
                    "category_id": int(cat_ids[int(cid)]),
                    "segmentation": rle,
                    "score": float(score),
                }
            )

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(coco_dets)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="segm")
        coco_eval.params.maxDets = [1, 10, EVAL_MAX_DET]
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    return {
        "evaluator": "pycocotools.COCOeval(iouType='segm')",
        "eval_params": {"conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": EVAL_MAX_DET},
        "num_detections": len(coco_dets),
        "mask_map50_95": round(float(coco_eval.stats[0]), 4),
        "mask_map50": round(float(coco_eval.stats[1]), 4),
        "mask_map75": round(float(coco_eval.stats[2]), 4),
    }


def verify_mask_parity_worker(threads: int, num_images: int = 15) -> dict[str, Any]:
    """Verify preprocessing & mask-decoding equivalence between PyTorch and Pure ONNX."""
    import torch
    from ultralytics import YOLO
    from app.onnx_seg import OnnxYoloSegmenter
    from app.vision import extract_binary_masks

    torch.set_num_threads(threads)
    pt_model = YOLO(str(WEIGHTS["pytorch"]["damage"]), task="segment")
    onnx_seg = OnnxYoloSegmenter(WEIGHTS["onnx"]["damage"], imgsz=800, intra_op_threads=threads)

    matched_ious: list[float] = []
    pt_total = 0
    onnx_total = 0

    for p in sorted(TEST_IMG_DIR.glob("*.jpg"))[:num_images]:
        img = _read_bgr(p)
        h, w = img.shape[:2]

        pt_res = pt_model.predict(
            source=img, imgsz=800, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET, device="cpu", verbose=False
        )[0]
        onnx_pred = onnx_seg.predict(img, conf=BENCH_CONF, iou=BENCH_IOU, max_det=BENCH_MAX_DET)

        pt_masks = extract_binary_masks(pt_res, (h, w)) if pt_res.boxes is not None else []
        pt_cids = [int(c) for c in pt_res.boxes.cls.tolist()] if pt_res.boxes is not None else []
        pt_total += len(pt_cids)
        onnx_total += len(onnx_pred.class_ids)

        for cid, pm in zip(pt_cids, pt_masks):
            best = 0.0
            for ocid, om in zip(onnx_pred.class_ids.tolist(), onnx_pred.masks):
                if int(ocid) != cid:
                    continue
                inter = int(np.logical_and(pm, om).sum())
                if inter > 0:
                    union = int(np.logical_or(pm, om).sum())
                    best = max(best, inter / float(union))
            if best > 0.0:
                matched_ious.append(best)

    return {
        "sample_images": num_images,
        "pytorch_detections": pt_total,
        "pure_onnx_detections": onnx_total,
        "matched_masks": len(matched_ious),
        "mean_mask_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardized E2E CPU & pycocotools Benchmark")
    parser.add_argument("--worker", choices=["pytorch", "onnx", "pure_onnx", "openvino_fp32", "openvino_auto"], default=None)
    parser.add_argument("--coco-worker", choices=["pytorch", "onnx", "pure_onnx", "openvino_fp32", "openvino_auto"], default=None)
    parser.add_argument("--parity-worker", action="store_true")
    parser.add_argument("--include-openvino", action="store_true", help="Include OpenVINO FP32 & Auto backends in main loop")
    parser.add_argument("--num-images", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=3, help="Interleaved latency rounds to eliminate thermal bias")
    parser.add_argument("--skip-coco", action="store_true", help="Reuse deterministic pycocotools scores from previous JSON")
    args = parser.parse_args()

    if args.worker in {"pure_onnx", "openvino_fp32", "openvino_auto"}:
        print("__BENCH_JSON__:" + json.dumps(run_pure_onnx_worker(args.worker, args.num_images, args.warmup, args.threads)))
        return
    if args.worker:
        print("__BENCH_JSON__:" + json.dumps(run_ultralytics_worker(args.worker, args.num_images, args.warmup, args.threads)))
        return
    if args.coco_worker:
        print("__COCO_JSON__:" + json.dumps(eval_coco_worker(args.coco_worker, args.threads)))
        return
    if args.parity_worker:
        print("__PARITY_JSON__:" + json.dumps(verify_mask_parity_worker(args.threads)))
        return

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    import onnxruntime as ort
    import torch

    prev_data: dict[str, Any] = {}
    if args.skip_coco and OUT_JSON.exists():
        prev_data = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    env_info = {
        "cpu": get_cpu_name(),
        "logical_cores": os.cpu_count(),
        "pinned_threads": args.threads,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "input_sizes": {"damage": 800, "parts": 768},
        "latency_params": {"conf": BENCH_CONF, "iou": BENCH_IOU, "max_det": BENCH_MAX_DET},
        "coco_eval_params": {"conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": EVAL_MAX_DET},
        "warmup_images": args.warmup,
        "benchmark_images": args.num_images,
        "interleaved_rounds": args.rounds,
        "evaluator": "pycocotools.COCOeval(iouType='segm')",
    }
    print(f"Environment: {env_info['cpu']} (threads={args.threads}, rounds={args.rounds}, iou={BENCH_IOU})")

    if args.skip_coco and "mask_parity" in prev_data:
        parity = prev_data["mask_parity"]
    else:
        p_proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--parity-worker", "--threads", str(args.threads)],
            capture_output=True,
            text=True,
            check=True,
        )
        parity_line = [ln for ln in p_proc.stdout.splitlines() if ln.startswith("__PARITY_JSON__:")][-1]
        parity = json.loads(parity_line.split("__PARITY_JSON__:", 1)[1])
    print(f"Mask Parity (PyTorch vs Pure ONNX, N={parity['sample_images']}): Mean Mask IoU = {parity['mean_mask_iou']}")

    # Interleaved rotation across rounds to cancel thermal/turbo drift
    base_order = ["pytorch", "onnx", "pure_onnx"]
    if args.include_openvino:
        base_order.extend(["openvino_fp32", "openvino_auto"])
    round_runs: dict[str, list[dict[str, Any]]] = {b: [] for b in base_order}

    for r_idx in range(args.rounds):
        shift = r_idx % len(base_order)
        order = base_order[shift:] + base_order[:shift]
        print(f"\n=== Round {r_idx + 1}/{args.rounds} order: {' -> '.join(order)} ===")
        for backend in order:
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
            round_runs[backend].append(data)
            print(
                f"  [{backend:<9}] Mean={data['latency_ms']['combined_mean']:6.1f} ms | "
                f"P95={data['latency_ms']['combined_p95']:6.1f} ms | Peak RAM={data['peak_rss_mb']:6.1f} MB"
            )

    results: dict[str, Any] = {"environment": env_info, "mask_parity": parity, "backends": {}}

    for backend in base_order:
        runs = round_runs[backend]
        means = [x["latency_ms"]["combined_mean"] for x in runs]
        p50s = [x["latency_ms"]["combined_p50"] for x in runs]
        p95s = [x["latency_ms"]["combined_p95"] for x in runs]
        rams = [x["peak_rss_mb"] for x in runs]

        agg: dict[str, Any] = {
            "backend": backend,
            "thread_config": runs[0]["thread_config"],
            "params": runs[0]["params"],
            "rounds": args.rounds,
            "model_size_mb": runs[0]["model_size_mb"],
            "latency_ms": {
                "combined_mean": round(float(np.mean(means)), 1),
                "combined_mean_std": round(float(np.std(means)), 1),
                "combined_p50": round(float(np.mean(p50s)), 1),
                "combined_p95": round(float(np.mean(p95s)), 1),
                "combined_p95_std": round(float(np.std(p95s)), 1),
                "per_round_mean": means,
                "per_round_p95": p95s,
            },
            "peak_rss_mb": round(float(np.mean(rams)), 1),
        }

        if args.skip_coco and backend in prev_data.get("backends", {}) and "coco_segm_eval" in prev_data["backends"][backend]:
            agg["coco_segm_eval"] = prev_data["backends"][backend]["coco_segm_eval"]
        else:
            print(f"\n>>> Running unified pycocotools COCOeval(segm) on 374 CarDD test images for {backend.upper()}...")
            coco_proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--coco-worker",
                    backend,
                    "--threads",
                    str(args.threads),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            coco_line = [ln for ln in coco_proc.stdout.splitlines() if ln.startswith("__COCO_JSON__:")][-1]
            agg["coco_segm_eval"] = json.loads(coco_line.split("__COCO_JSON__:", 1)[1])

        results["backends"][backend] = agg
        lat = agg["latency_ms"]
        acc = agg["coco_segm_eval"]
        print(
            f"\nSUMMARY {backend.upper():<9} -> Mean={lat['combined_mean']} ± {lat['combined_mean_std']} ms | "
            f"P95={lat['combined_p95']} ± {lat['combined_p95_std']} ms | Peak RAM={agg['peak_rss_mb']} MB | "
            f"COCO AP50={acc['mask_map50']} | AP50-95={acc['mask_map50_95']}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved unified benchmark JSON to: {OUT_JSON}")


if __name__ == "__main__":
    main()
