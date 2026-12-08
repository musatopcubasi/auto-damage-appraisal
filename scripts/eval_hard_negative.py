"""Hard-Negative Training Ablation Benchmark.

Evaluates 3 damage segmentation models on:
1) Independent CarDD `test` split (374 damaged vehicle images):
   Mask Precision, Mask Recall, Mask mAP50, Mask mAP50-95.
2) Unseen undamaged vehicles (`datasets/clean_cars_eval`, 150 Stanford Cars test images):
   False-Positive Rate (FPR %), False Detections per Clean Car (FP/img),
   evaluated both at raw conf=0.25 and production class-specific thresholds.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.vision import DAMAGE_CONF_THRESHOLDS  # noqa: E402


DATA_YAML = PROJECT_ROOT / "datasets" / "cardd_yolo" / "cardd.yaml"
CLEAN_DIR = PROJECT_ROOT / "datasets" / "clean_cars_eval"
OUT_JSON = PROJECT_ROOT / "runs" / "benchmarks" / "hard_negative_ablation.json"

MODELS = [
    (
        "YOLO11m-seg (Baseline)",
        PROJECT_ROOT / "runs" / "damage_seg" / "yolo11m_seg_800" / "weights" / "best.pt",
    ),
    (
        "YOLO11m-seg (+ Hard-Neg)",
        PROJECT_ROOT / "weights" / "damagebestfineyolo11.pt",
    ),
    (
        "YOLO26m-seg (+ Hard-Neg)",
        PROJECT_ROOT / "weights" / "damageyolo26.pt",
    ),
]


def evaluate_clean_images(
    model: YOLO,
    image_paths: list[Path],
    device: str,
    imgsz: int = 800,
    base_conf: float = 0.25,
) -> dict[str, Any]:
    raw_fp_images = 0
    raw_total_fps = 0
    raw_by_class: Counter[str] = Counter()

    prod_fp_images = 0
    prod_total_fps = 0
    prod_by_class: Counter[str] = Counter()

    for img_path in image_paths:
        res = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=base_conf,
            device=device,
            verbose=False,
        )[0]

        if res.boxes is None or len(res.boxes) == 0:
            continue

        img_raw_fps = 0
        img_prod_fps = 0
        for cls_id, conf in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            cls_name = res.names[int(cls_id)]
            img_raw_fps += 1
            raw_by_class[cls_name] += 1

            min_prod_conf = max(base_conf, DAMAGE_CONF_THRESHOLDS.get(cls_name, base_conf))
            if float(conf) >= min_prod_conf:
                img_prod_fps += 1
                prod_by_class[cls_name] += 1

        if img_raw_fps > 0:
            raw_fp_images += 1
            raw_total_fps += img_raw_fps
        if img_prod_fps > 0:
            prod_fp_images += 1
            prod_total_fps += img_prod_fps

    n = len(image_paths)
    return {
        "num_clean_images": n,
        "raw_conf_025": {
            "fp_images": raw_fp_images,
            "fpr_pct": round((raw_fp_images / n) * 100.0, 2),
            "total_fps": raw_total_fps,
            "fp_per_image": round(raw_total_fps / n, 3),
            "by_class": dict(raw_by_class),
        },
        "prod_thresholds": {
            "fp_images": prod_fp_images,
            "fpr_pct": round((prod_fp_images / n) * 100.0, 2),
            "total_fps": prod_total_fps,
            "fp_per_image": round(prod_total_fps / n, 3),
            "by_class": dict(prod_by_class),
        },
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    device = "0" if torch.cuda.is_available() else "cpu"
    clean_images = sorted(CLEAN_DIR.glob("*.jpg"))
    assert len(clean_images) > 0, f"No clean images found in {CLEAN_DIR}"
    print(f"Device: {device} | Clean eval images: {len(clean_images)} | CarDD YAML: {DATA_YAML}")

    results: list[dict[str, Any]] = []
    for label, weight_path in MODELS:
        assert weight_path.exists(), f"Missing weights: {weight_path}"
        print(f"\n>>> Evaluating: {label} ({weight_path.name})")
        model = YOLO(str(weight_path))

        val_res = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=800,
            device=device,
            verbose=False,
            plots=False,
        )
        mask_p = float(val_res.seg.mp)
        mask_r = float(val_res.seg.mr)
        mask_map50 = float(val_res.seg.map50)
        mask_map50_95 = float(val_res.seg.map)
        box_map50 = float(val_res.box.map50)
        box_map50_95 = float(val_res.box.map)

        clean_metrics = evaluate_clean_images(model, clean_images, device=device, imgsz=800)

        row = {
            "model": label,
            "weights": weight_path.name,
            "cardd_test": {
                "mask_precision": round(mask_p, 4),
                "mask_recall": round(mask_r, 4),
                "mask_map50": round(mask_map50, 4),
                "mask_map50_95": round(mask_map50_95, 4),
                "box_map50": round(box_map50, 4),
                "box_map50_95": round(box_map50_95, 4),
            },
            "clean_cars": clean_metrics,
        }
        results.append(row)
        print(
            f"    CarDD Test -> Mask P={mask_p:.3f} R={mask_r:.3f} "
            f"mAP50={mask_map50:.3f} mAP50-95={mask_map50_95:.3f}"
        )
        print(
            f"    Clean Cars (raw 0.25) -> FPR={clean_metrics['raw_conf_025']['fpr_pct']}% "
            f"({clean_metrics['raw_conf_025']['fp_images']}/{len(clean_images)}), "
            f"FP/img={clean_metrics['raw_conf_025']['fp_per_image']}"
        )
        print(
            f"    Clean Cars (prod thr) -> FPR={clean_metrics['prod_thresholds']['fpr_pct']}% "
            f"({clean_metrics['prod_thresholds']['fp_images']}/{len(clean_images)}), "
            f"FP/img={clean_metrics['prod_thresholds']['fp_per_image']}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark JSON to: {OUT_JSON}")


if __name__ == "__main__":
    main()
