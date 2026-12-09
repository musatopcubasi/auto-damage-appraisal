"""Dual-ONNX vehicle damage (YOLO26m-seg) and body-panel (parts_segmentation) inference pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.onnx_seg import OnnxYoloSegmenter, SegPrediction, draw_seg_overlay


PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DMG_PT = PROJECT_ROOT / "weights" / "damageyolo26.pt"
_PARTS_PT = PROJECT_ROOT / "weights" / "parts_segmentation.pt"
_DMG_ONNX = PROJECT_ROOT / "weights" / "damageyolo26.onnx"
_PARTS_ONNX = PROJECT_ROOT / "weights" / "parts_segmentation.onnx"
# Prefer local .pt (PyTorch GPU/CPU) when available; fall back to .onnx (OpenVINO / ORT) in Docker/EC2
DEFAULT_DAMAGE_WEIGHTS = _DMG_PT if _DMG_PT.exists() else _DMG_ONNX
DEFAULT_PARTS_WEIGHTS = _PARTS_PT if _PARTS_PT.exists() else _PARTS_ONNX
DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "vision"

DAMAGE_TR: dict[str, str] = {
    "dent": "Göçük",
    "scratch": "Çizik",
    "crack": "Çatlak / Yırtık",
    "glass shatter": "Cam Kırığı",
    "lamp broken": "Far / Lamba Kırığı",
    "tire flat": "Patlak Lastik",
}

# Class-specific confidence thresholds to suppress false positives on intact tires, glass, and lamps
DAMAGE_CONF_THRESHOLDS: dict[str, float] = {
    "dent": 0.25,
    "scratch": 0.25,
    "crack": 0.25,
    "lamp broken": 0.50,
    "glass shatter": 0.60,
    "tire flat": 0.70,
}

# Map 33 car-part segmentation classes to normalized Turkish KB part groups
PART_GROUP_TR: dict[str, str] = {
    "front-bumper": "Tampon",
    "back-bumper": "Tampon",
    "hood": "Kaput",
    "trunk": "Bagaj",
    "roof": "Tavan",
    "grille": "Ön Panjur",
    "license-plate": "Plaka",
    "left_front-door": "Kapı",
    "left_back-door": "Kapı",
    "right_front-door": "Kapı",
    "right_back-door": "Kapı",
    "left_fender": "Çamurluk",
    "right_fender": "Çamurluk",
    "left_quarter-panel": "Çamurluk",
    "right_quarter-panel": "Çamurluk",
    "left_rocker-panel": "Marşpiyel",
    "right_rocker-panel": "Marşpiyel",
    "left_headlight": "Far / Stop",
    "right_headlight": "Far / Stop",
    "left_tail-light": "Far / Stop",
    "right_tail-light": "Far / Stop",
    "windshield": "Cam",
    "back-windshield": "Cam",
    "left_front-window": "Cam",
    "left_back-window": "Cam",
    "right_front-window": "Cam",
    "right_back-window": "Cam",
    "left_mirror": "Ayna",
    "right_mirror": "Ayna",
    "left_front-wheel": "Tekerlek",
    "left_back-wheel": "Tekerlek",
    "right_front-wheel": "Tekerlek",
    "right_back-wheel": "Tekerlek",
}

# Domain-valid part groups & intrinsic fallback for self-identifying optical/glass/tire damage classes
ALLOWED_PARTS_FOR_DAMAGE: dict[str, set[str]] = {
    "lamp broken": {"Far / Stop"},
    "glass shatter": {"Cam"},
    "tire flat": {"Tekerlek"},
}

INTRINSIC_PART_FOR_DAMAGE: dict[str, str] = {
    "lamp broken": "Far / Stop",
    "glass shatter": "Cam",
    "tire flat": "Tekerlek",
}


def classify_severity(area_pct: float) -> str:
    """Classify 2D damage area percentage into severity tiers (aligned with knowledge_base/02)."""
    if area_pct < 5.0:
        return "Küçük"
    if area_pct <= 20.0:
        return "Orta"
    return "Büyük"


def extract_binary_masks(result, target_hw: tuple[int, int]) -> list[np.ndarray]:
    """Extract boolean masks aligned to the original (H, W) image coordinates."""
    h, w = target_hw
    if result.masks is None:
        return []
    # result.masks.xy is in original image pixel coordinates, avoiding 800/768 letterbox shift.
    if getattr(result.masks, "xy", None) is not None and len(result.masks.xy) > 0:
        masks: list[np.ndarray] = []
        for poly in result.masks.xy:
            canvas = np.zeros((h, w), dtype=np.uint8)
            if poly is not None and len(poly) >= 3:
                pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(canvas, [pts], 1)
            masks.append(canvas > 0)
        return masks

    if result.masks.data is None:
        return []
    raw_masks = result.masks.data.detach().cpu().numpy()
    masks = []
    for m in raw_masks:
        resized = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        masks.append(resized > 0.5)
    return masks


class VehicleDamageAnalyzer:
    """Runs damage and car-part segmentation models and intersects masks into structured JSON."""

    def __init__(
        self,
        damage_weights: str | Path = DEFAULT_DAMAGE_WEIGHTS,
        parts_weights: str | Path = DEFAULT_PARTS_WEIGHTS,
        device: str | None = None,
        damage_imgsz: int = 800,
        parts_imgsz: int = 768,
    ) -> None:
        self.damage_weights = Path(damage_weights)
        self.parts_weights = Path(parts_weights)
        if not self.damage_weights.exists():
            raise FileNotFoundError(f"Damage model weights not found: {self.damage_weights}")
        if not self.parts_weights.exists():
            raise FileNotFoundError(f"Car-parts model weights not found: {self.parts_weights}")

        self.damage_imgsz = damage_imgsz
        self.parts_imgsz = parts_imgsz
        self._use_pure_onnx = (
            self.damage_weights.suffix.lower() == ".onnx"
            and self.parts_weights.suffix.lower() == ".onnx"
            and (device is None or str(device).lower() == "cpu")
        )

        if self._use_pure_onnx:
            self.device = "cpu"
            self.damage_model: Any = OnnxYoloSegmenter(self.damage_weights, imgsz=self.damage_imgsz)
            self.parts_model: Any = OnnxYoloSegmenter(self.parts_weights, imgsz=self.parts_imgsz)
        else:
            import torch
            from ultralytics import YOLO

            self.device = device if device is not None else ("0" if torch.cuda.is_available() else "cpu")
            self.damage_model = YOLO(str(self.damage_weights), task="segment")
            self.parts_model = YOLO(str(self.parts_weights), task="segment")

    def warmup(self) -> None:
        """Warm up ONNX Runtime sessions once at server startup."""
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        if self._use_pure_onnx:
            self.damage_model.predict(dummy, conf=0.25)
            self.parts_model.predict(dummy, conf=0.25)
        else:
            self.damage_model.predict(source=dummy, imgsz=self.damage_imgsz, device=self.device, verbose=False)
            self.parts_model.predict(source=dummy, imgsz=self.parts_imgsz, device=self.device, verbose=False)

    def _run_models(
        self, img_bgr: np.ndarray, damage_conf: float, parts_conf: float
    ) -> tuple[SegPrediction, SegPrediction, Any]:
        """Run both models and return normalized SegPrediction objects (plus optional raw Ultralytics result)."""
        if self._use_pure_onnx:
            d_pred = self.damage_model.predict(img_bgr, conf=damage_conf)
            p_pred = self.parts_model.predict(img_bgr, conf=parts_conf)
            return d_pred, p_pred, None

        h, w = img_bgr.shape[:2]
        dmg_res = self.damage_model.predict(
            source=img_bgr, imgsz=self.damage_imgsz, conf=damage_conf, device=self.device, verbose=False
        )[0]
        part_res = self.parts_model.predict(
            source=img_bgr, imgsz=self.parts_imgsz, conf=parts_conf, device=self.device, verbose=False
        )[0]

        def _to_seg(res) -> SegPrediction:
            masks = extract_binary_masks(res, (h, w))
            if res.boxes is None or len(masks) != len(res.boxes):
                return SegPrediction(
                    boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
                    scores=np.zeros((0,), dtype=np.float32),
                    class_ids=np.zeros((0,), dtype=np.int32),
                    masks=[],
                    names=dict(res.names),
                )
            return SegPrediction(
                boxes_xyxy=res.boxes.xyxy.detach().cpu().numpy().astype(np.float32),
                scores=res.boxes.conf.detach().cpu().numpy().astype(np.float32),
                class_ids=res.boxes.cls.detach().cpu().numpy().astype(np.int32),
                masks=masks,
                names=dict(res.names),
            )

        return _to_seg(dmg_res), _to_seg(part_res), dmg_res

    def analyze(
        self,
        image_path: str | Path,
        damage_conf: float = 0.25,
        parts_conf: float = 0.25,
        min_overlap_ratio: float = 0.15,
        save_vis_path: str | Path | None = None,
    ) -> dict[str, Any]:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        arr = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Unable to decode image: {image_path}")
        h, w = img_bgr.shape[:2]
        total_image_pixels = h * w

        t0 = time.perf_counter()
        dmg_pred, part_pred, raw_dmg_res = self._run_models(img_bgr, damage_conf, parts_conf)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        # 1) Extract detected vehicle body-panel masks
        parts: list[dict[str, Any]] = []
        for idx, (cls_id, conf, mask) in enumerate(
            zip(part_pred.class_ids.tolist(), part_pred.scores.tolist(), part_pred.masks)
        ):
            raw_name = part_pred.names[int(cls_id)]
            group_tr = PART_GROUP_TR.get(raw_name, raw_name)
            area_px = int(mask.sum())
            if area_px == 0:
                continue
            parts.append(
                {
                    "part_idx": idx,
                    "raw_name": raw_name,
                    "group_tr": group_tr,
                    "conf": float(conf),
                    "area_px": area_px,
                    "mask": mask,
                }
            )

        # 2) Intersect damage masks with body-panel masks
        raw_detections: list[dict[str, Any]] = []
        uncertain_detections: list[dict[str, Any]] = []
        # Group multiple damages occurring on the same physical part instance
        grouped_by_part: dict[int | str | None, dict[str, Any]] = {}

        for cls_id, conf, d_mask in zip(
            dmg_pred.class_ids.tolist(), dmg_pred.scores.tolist(), dmg_pred.masks
        ):
            en_name = dmg_pred.names[int(cls_id)]
            min_cls_conf = max(damage_conf, DAMAGE_CONF_THRESHOLDS.get(en_name, damage_conf))
            if conf < min_cls_conf:
                continue

            d_pixels = int(d_mask.sum())
            if d_pixels == 0:
                continue

            # Compute pixel overlap against all detected parts
            overlaps: list[tuple[dict[str, Any], int, float, np.ndarray]] = []
            for p in parts:
                inter_mask = d_mask & p["mask"]
                inter_px = int(inter_mask.sum())
                if inter_px > 0:
                    overlaps.append((p, inter_px, inter_px / d_pixels, inter_mask))

            overlaps.sort(key=lambda x: x[1], reverse=True)

            # Keep parts with >= min_overlap_ratio overlap; fallback to highest overlap
            matched = [ov for ov in overlaps if ov[2] >= min_overlap_ratio]
            if not matched and overlaps:
                matched = [overlaps[0]]

            tr_name = DAMAGE_TR.get(en_name, en_name)

            # Self-identifying classes (lamp broken, glass shatter, tire flat):
            # Prefer exact part match if parts_segmentation found it (for SVG left/right mapping),
            # otherwise bypass parts_segmentation and assign directly to the intrinsic part group.
            intrinsic_group = INTRINSIC_PART_FOR_DAMAGE.get(en_name)
            if intrinsic_group is not None:
                allowed = ALLOWED_PARTS_FOR_DAMAGE[en_name]
                valid_overlaps = [ov for ov in overlaps if ov[0]["group_tr"] in allowed]
                if valid_overlaps:
                    matched = [valid_overlaps[0]]
                else:
                    area_pct_img = round((d_pixels / total_image_pixels) * 100.0, 2)
                    raw_detections.append(
                        {
                            "parca": intrinsic_group,
                            "parca_detay": None,
                            "hasar_turu": tr_name,
                            "hasar_turu_en": en_name,
                            "guven": round(float(conf), 3),
                            "parca_hasar_orani_pct": None,
                            "gorsel_hasar_orani_pct": area_pct_img,
                            "siddet": "Büyük",
                        }
                    )
                    bucket = grouped_by_part.setdefault(
                        f"intrinsic::{intrinsic_group}",
                        {
                            "parca": intrinsic_group,
                            "parca_detay": None,
                            "part_area_px": total_image_pixels,
                            "is_unknown": False,
                            "force_severity": "Büyük",
                            "union_mask": np.zeros((h, w), dtype=bool),
                            "damages": {},
                        },
                    )
                    bucket["union_mask"] |= d_mask
                    d_entry = bucket["damages"].setdefault(
                        en_name, {"tr": tr_name, "max_conf": 0.0, "mask": np.zeros((h, w), dtype=bool)}
                    )
                    d_entry["max_conf"] = max(d_entry["max_conf"], float(conf))
                    d_entry["mask"] |= d_mask
                    continue

            if not matched:
                area_pct_img = round((d_pixels / total_image_pixels) * 100.0, 2)
                raw_detections.append(
                    {
                        "parca": "Bilinmeyen Parça",
                        "parca_detay": None,
                        "hasar_turu": tr_name,
                        "hasar_turu_en": en_name,
                        "guven": round(float(conf), 3),
                        "parca_hasar_orani_pct": None,
                        "gorsel_hasar_orani_pct": area_pct_img,
                        "siddet": "Belirsiz",
                    }
                )
                bucket = grouped_by_part.setdefault(
                    None,
                    {
                        "parca": "Bilinmeyen Parça",
                        "parca_detay": None,
                        "part_area_px": total_image_pixels,
                        "is_unknown": True,
                        "union_mask": np.zeros((h, w), dtype=bool),
                        "damages": {},
                    },
                )
                bucket["union_mask"] |= d_mask
                d_entry = bucket["damages"].setdefault(
                    en_name, {"tr": tr_name, "max_conf": 0.0, "mask": np.zeros((h, w), dtype=bool)}
                )
                d_entry["max_conf"] = max(d_entry["max_conf"], float(conf))
                d_entry["mask"] |= d_mask
                continue

            for p, inter_px, overlap_ratio, inter_mask in matched:
                raw_part_pct = (inter_px / p["area_px"]) * 100.0
                raw_detections.append(
                    {
                        "parca": p["group_tr"],
                        "parca_detay": p["raw_name"],
                        "hasar_turu": tr_name,
                        "hasar_turu_en": en_name,
                        "guven": round(float(conf), 3),
                        "hasar_ortusme_orani": round(overlap_ratio, 3),
                        "parca_hasar_orani_pct": round(raw_part_pct, 2),
                        "siddet": classify_severity(raw_part_pct),
                    }
                )

                bucket = grouped_by_part.setdefault(
                    p["part_idx"],
                    {
                        "parca": p["group_tr"],
                        "parca_detay": p["raw_name"],
                        "part_area_px": p["area_px"],
                        "is_unknown": False,
                        "union_mask": np.zeros((h, w), dtype=bool),
                        "damages": {},
                    },
                )
                bucket["union_mask"] |= inter_mask
                d_entry = bucket["damages"].setdefault(
                    en_name, {"tr": tr_name, "max_conf": 0.0, "mask": np.zeros((h, w), dtype=bool)}
                )
                d_entry["max_conf"] = max(d_entry["max_conf"], float(conf))
                d_entry["mask"] |= inter_mask

        # 3) Build per-part aggregated summary for downstream RAG
        hasarli_parcalar: list[dict[str, Any]] = []
        for bucket in grouped_by_part.values():
            p_area = bucket["part_area_px"]
            is_unknown = bucket["is_unknown"]
            forced_sev = bucket.get("force_severity")
            raw_total_pct = (int(bucket["union_mask"].sum()) / p_area) * 100.0
            hasarlar = []
            for en_name, info in bucket["damages"].items():
                raw_d_pct = (int(info["mask"].sum()) / p_area) * 100.0
                hasarlar.append(
                    {
                        "hasar_turu": info["tr"],
                        "hasar_turu_en": en_name,
                        "guven": round(info["max_conf"], 3),
                        "alan_orani_pct": round(raw_d_pct, 2),
                        "siddet": forced_sev or ("Belirsiz" if is_unknown else classify_severity(raw_d_pct)),
                    }
                )
            hasarlar.sort(key=lambda x: x["alan_orani_pct"], reverse=True)
            entry: dict[str, Any] = {
                "parca": bucket["parca"],
                "parca_detay": bucket["parca_detay"],
                "oran_turu": "gorsel_alani" if (is_unknown or forced_sev) else "parca_yuzeyi",
                "toplam_hasar_orani_pct": round(raw_total_pct, 2),
                "genel_siddet": forced_sev or ("Belirsiz" if is_unknown else classify_severity(raw_total_pct)),
                "hasarlar": hasarlar,
            }
            hasarli_parcalar.append(entry)

        hasarli_parcalar.sort(
            key=lambda x: (x["parca"] == "Bilinmeyen Parça", -x["toplam_hasar_orani_pct"])
        )

        # Optionally save annotated visualization image
        saved_vis = None
        if save_vis_path is not None:
            save_vis_path = Path(save_vis_path)
            save_vis_path.parent.mkdir(parents=True, exist_ok=True)
            vis_img = draw_seg_overlay(img_bgr, dmg_pred) if raw_dmg_res is None else raw_dmg_res.plot()
            ok, encoded = cv2.imencode(".jpg", vis_img)
            if ok:
                save_vis_path.write_bytes(encoded.tobytes())
            saved_vis = str(save_vis_path)

        return {
            "gorsel": image_path.name,
            "boyut": {"genislik": w, "yukseklik": h},
            "islem_suresi_ms": elapsed_ms,
            "modeller": {
                "hasar": self.damage_weights.name,
                "parca": self.parts_weights.name,
            },
            "hasar_tespit_edildi": len(hasarli_parcalar) > 0,
            "hasarli_parca_sayisi": len(hasarli_parcalar),
            "tespit_edilen_tum_parcalar": sorted({p["group_tr"] for p in parts}),
            "hasarli_parcalar": hasarli_parcalar,
            "belirsiz_tespitler": uncertain_detections,
            "ham_tespitler": raw_detections,
            "kaydedilen_gorsel": saved_vis,
        }


def merge_vision_outputs(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge and deduplicate multi-angle vision.py outputs by physical part identifier."""
    if len(outputs) == 1:
        return outputs[0]

    total_ms = round(sum(o.get("islem_suresi_ms", 0.0) for o in outputs), 1)
    all_parts_seen: set[str] = set()
    all_uncertain: list[dict[str, Any]] = []
    all_raw: list[dict[str, Any]] = []
    merged_parts: dict[str, dict[str, Any]] = {}

    for out in outputs:
        gorsel = out.get("gorsel", "")
        all_parts_seen.update(out.get("tespit_edilen_tum_parcalar", []))
        for u in out.get("belirsiz_tespitler", []):
            all_uncertain.append({**u, "gorsel": gorsel})
        for r in out.get("ham_tespitler", []):
            all_raw.append({**r, "gorsel": gorsel})

        for item in out.get("hasarli_parcalar", []):
            # Deduplicate the same physical panel (e.g. left_front-door) across multiple photos
            key = item.get("parca_detay") or f"__unknown__{item.get('parca')}"
            is_unknown = item.get("parca") == "Bilinmeyen Parça"
            bucket = merged_parts.setdefault(
                key,
                {
                    "parca": item["parca"],
                    "parca_detay": item.get("parca_detay"),
                    "oran_turu": item.get("oran_turu", "parca_yuzeyi"),
                    "toplam_hasar_orani_pct": 0.0,
                    "is_unknown": is_unknown,
                    "goruldugu_gorseller": [],
                    "damages": {},
                },
            )
            if gorsel and gorsel not in bucket["goruldugu_gorseller"]:
                bucket["goruldugu_gorseller"].append(gorsel)
            bucket["toplam_hasar_orani_pct"] = max(
                bucket["toplam_hasar_orani_pct"], float(item.get("toplam_hasar_orani_pct", 0.0))
            )
            for dmg in item.get("hasarlar", []):
                en = dmg["hasar_turu_en"]
                prev = bucket["damages"].get(en)
                if prev is None:
                    bucket["damages"][en] = dict(dmg)
                else:
                    prev["guven"] = max(float(prev["guven"]), float(dmg["guven"]))
                    if float(dmg["alan_orani_pct"]) > float(prev["alan_orani_pct"]):
                        prev["alan_orani_pct"] = dmg["alan_orani_pct"]
                        prev["siddet"] = dmg["siddet"]

    hasarli_parcalar: list[dict[str, Any]] = []
    for bucket in merged_parts.values():
        hasarlar = sorted(
            bucket["damages"].values(), key=lambda x: float(x["alan_orani_pct"]), reverse=True
        )
        total_pct = round(bucket["toplam_hasar_orani_pct"], 2)
        hasarli_parcalar.append(
            {
                "parca": bucket["parca"],
                "parca_detay": bucket["parca_detay"],
                "oran_turu": bucket["oran_turu"],
                "toplam_hasar_orani_pct": total_pct,
                "genel_siddet": "Belirsiz" if bucket["is_unknown"] else classify_severity(total_pct),
                "goruldugu_gorseller": bucket["goruldugu_gorseller"],
                "hasarlar": hasarlar,
            }
        )

    hasarli_parcalar.sort(
        key=lambda x: (x["parca"] == "Bilinmeyen Parça", -x["toplam_hasar_orani_pct"])
    )

    return {
        "gorsel": ", ".join(o.get("gorsel", "") for o in outputs),
        "gorsel_sayisi": len(outputs),
        "islem_suresi_ms": total_ms,
        "modeller": outputs[0].get("modeller", {}),
        "hasar_tespit_edildi": len(hasarli_parcalar) > 0,
        "hasarli_parca_sayisi": len(hasarli_parcalar),
        "tespit_edilen_tum_parcalar": sorted(all_parts_seen),
        "hasarli_parcalar": hasarli_parcalar,
        "belirsiz_tespitler": all_uncertain,
        "ham_tespitler": all_raw,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Combined Damage + Car-Parts Segmentation CLI (JSON output)")
    parser.add_argument("image", help="Path to the input vehicle image")
    parser.add_argument("--damage-weights", default=str(DEFAULT_DAMAGE_WEIGHTS))
    parser.add_argument("--parts-weights", default=str(DEFAULT_PARTS_WEIGHTS))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-json", default=None, help="Optional output JSON file path")
    parser.add_argument("--save-vis", action="store_true", help="Save annotated image under runs/vision")
    args = parser.parse_args()

    img_path = Path(args.image)
    vis_path = DEFAULT_OUT_DIR / f"{img_path.stem}_vis.jpg" if args.save_vis else None

    analyzer = VehicleDamageAnalyzer(
        damage_weights=args.damage_weights,
        parts_weights=args.parts_weights,
        device=args.device,
    )
    output = analyzer.analyze(img_path, damage_conf=args.conf, save_vis_path=vis_path)

    json_str = json.dumps(output, ensure_ascii=False, indent=2)
    print(json_str)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_str, encoding="utf-8")


if __name__ == "__main__":
    main()
