# Model Card — Auto Damage Appraisal (Eksper Ön Onay)

## 1. System & Model Overview

This repository combines two computer vision segmentation models with a schema-constrained LLM reasoning layer:

| Component | Architecture / Artifact | Input Resolution | Role |
| :--- | :--- | :---: | :--- |
| **Damage Segmentation** | `YOLO26m-seg` (`weights/damageyolo26.onnx`) | `800×800` | Detects 6 damage types (`dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, `tire flat`) |
| **Vehicle Part Segmentation** | `YOLOv8m-seg` (`weights/parts_segmentation.onnx`) | `768×768` | Segments 33 body-panel, glass, lamp, and wheel classes |
| **Reasoning & Synthesis** | OpenAI Responses API + Hybrid RAG (`run_eksper.py`) | Structured JSON + KB chunks | Produces strict Pydantic-validated JSON decisions (`TR` / `EN`) backed by `knowledge_base/` |

---

## 2. Training Data, Sources & Licensing

| Source | Usage | Split | License / Provenance Notice |
| :--- | :--- | :---: | :--- |
| **CarDD** *(Car Damage Detection)* | Primary 6-class damage segmentation training & test evaluation | `2,816` train / `810` val / `374` test | Academic research dataset (`Wang et al.`); subject to original CarDD non-commercial research terms where applicable |
| **Stanford Cars** *(Undamaged Vehicles)* | Empty-label hard-negative background augmentation + FP evaluation | `350` train / `80` val / `150` test | Stanford AI Lab dataset; used strictly for non-damaged hard-negative regularization |
| **Car Parts Segmentation** | Body-panel localization (`33` classes) | Pretrained ONNX weights | Derived from `mitbersh/car-parts-segmentation` |
| **Curated Insurance KB** | Deterministic + semantic repair rules (`knowledge_base/01`–`04`) | `4` Markdown docs | Curated summaries grounded in SEDDK, TSB, and AZT references ([`knowledge_base/SOURCES.md`](knowledge_base/SOURCES.md)) |
| **Application Code** | FastAPI server, OpenVINO/ORT wrapper, RAG, UI, tests | Repository code | **MIT License** ([`LICENSE`](LICENSE)) |

> **Weight Licensing Note:** The MIT License in [`LICENSE`](LICENSE) governs the source code in this repository. Downstream commercial deployments must verify third-party dataset and pretrained weight terms (CarDD, Ultralytics AGPL/Enterprise if re-exporting `.pt` weights, and OpenAI API terms).

---

## 3. Quantitative Performance Summary

- **CarDD Independent Test Set (`N=374`, `YOLO26m-seg`):**
  - Mask Precision: `0.782` | Mask Recall: `0.749` | Mask `mAP50`: `0.772` | Mask `mAP50-95`: `0.576`
  - Official `pycocotools` (`segm`, OpenVINO CPU Auto Precision): `AP@50 = 0.7703` | `AP@50:95 = 0.5665`
- **Clean Vehicles False-Positive Rate (`N=150` unseen Stanford Cars):**
  - Raw `conf=0.25`: `0.67%` (`1/150`) | Production class thresholds: **`0.0%` (`0/150`)**
- **Cloud CPU Latency (`AWS EC2 m7i-flex.large`, 2 vCPU, full E2E 800+768px):**
  - OpenVINO CPU (Auto Precision): **`449.3 ± 1.3 ms`** mean (`458.5 ms` P95), **`626.7 MB`** Peak RSS RAM
- Raw evaluation JSONs and charts are published under [`docs/benchmarks/`](docs/benchmarks/).

---

## 4. Intended Use, Limitations & Out-of-Scope Applications

### Intended Use
- **Preliminary photo-based screening & triage** to assist claim intake or demonstrate multi-stage vision + Hybrid RAG workflows.

### Known Limitations
1. **Low-contrast surface scuffs:** Faint hairline scratches or light-colored door scuffs on bright/white paint in flat overcast lighting may fall below detection thresholds (e.g., confidence `< 0.25`) and be missed.
2. **2D pixel area ≠ physical measurements:** Severity thresholds (`Küçük` `<5%`, `Orta` `5%–20%`, `Büyük` `>20%`) measure 2D mask intersection relative to the segmented panel area in the camera frame — they are sensitive to camera distance and shooting angle and do **not** measure physical depth or centimeter dimensions.
3. **Self-identifying class fallback:** `lamp broken`, `glass shatter`, and `tire flat` fall back directly to their intrinsic group (`Far / Stop`, `Cam`, `Tekerlek`) with `genel_siddet: "Büyük"` if `parts_segmentation` misses the underlying component mask, meaning left/right localization may be omitted in edge cases.
4. **Hidden & structural damage:** Internal brackets, frame rails, sensors/ADAS calibration, suspension alignment, and mechanical failures cannot be observed from exterior photos and require physical disassembly inspection (`sokum_kontrol`).

### Out-of-Scope Uses
- Automated, legally binding insurance claim approval/denial without a licensed adjuster's physical inspection.
- Safety-critical structural integrity certification after severe collisions.
