# Vehicle Insurance Preliminary Appraisal System (Eksper Ön Onay)

[![CI](https://github.com/musatopcubasi/auto-damage-appraisal/actions/workflows/ci.yml/badge.svg)](https://github.com/musatopcubasi/auto-damage-appraisal/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-18181b)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-18181b)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-18181b)

An end-to-end, production-hardened **computer vision + cross-lingual Hybrid RAG** system for preliminary automotive insurance appraisal. Given 1–6 multi-angle photos of a vehicle, it runs dual ONNX segmentation models on CPU, intersects damage masks with 33 body-panel classes, deduplicates overlapping panels across angles, retrieves relevant Turkish insurance & repair standards (SEDDK, TSB, AZT), and synthesizes a concise, explainable preliminary appraisal report in **Turkish (`TR`) or English (`EN`)** with an interactive top-down vehicle body diagram.

---

## System Architecture

```mermaid
flowchart LR
    U["Multi-Photo Upload (1-6 JPG/PNG)<br/>TR | EN Minimalist Web UI"] --> SEC["FastAPI Security Layer<br/>Magic-Byte, 8MB/8000px Guard<br/>IP Rate-Limit & Queue Lock"]
    SEC --> V1["ONNX Damage Model<br/>YOLO26m-seg (800px, 6 classes)"]
    SEC --> V2["ONNX Car Parts Model<br/>33 body-panel classes (768px)"]
    V1 --> INTER["Polygon Mask Intersection<br/>& Multi-Angle Deduplication"]
    V2 --> INTER
    INTER --> RAG["Cross-Lingual Hybrid RAG<br/>Deterministic Part Lookup +<br/>OpenAI Embeddings (SHA-256 Cache)"]
    KB[("Curated Turkish Statutory KB<br/>SEDDK / TSB / AZT / Labor Guides")] --> RAG
    RAG --> LLM["OpenAI Responses API<br/>Strict 7-Tag JSON (TR or EN)"]
    LLM --> UI["Interactive Top-Down SVG Diagram<br/>+ Collapsible RAG Evidence Panel"]
```

---

## Key Features

- **Dual ONNX CPU Segmentation:** Zero-padding-shift polygon alignment (`result.masks.xy` + `cv2.fillPoly`) between `damageyolo26.onnx` (`800px`) and `parts_segmentation.onnx` (`768px`).
- **Multi-Angle Deduplication:** Upload 1 to 6 photos from different angles; overlapping panels are merged by `parca_detay` keeping the clearest severity estimate.
- **Cross-Lingual Hybrid RAG:** Retrieves curated Turkish insurance & appraisal rules (`knowledge_base/01`–`04`, backed by 13 official PDFs listed in `knowledge_base/SOURCES.md`) using deterministic part matching + cosine vector search (`text-embedding-3-small`), and outputs structured reports in **Turkish or English**.
- **Explainable AI & Legal Honesty:** Collapsible **RAG Sources & Technical Rationale** panel exposes per-panel reasoning and exact retrieved knowledge-base sections. Strictly distinguishes 2D pixel-area proxy percentages from physical cm/mm measurements and never fabricates currency prices or law articles.
- **Interactive Vehicle Body Diagram:** Top-down SVG appraisal diagram color-coded by decision severity with bidirectional hover highlighting between the table and car panels, plus clean print/PDF export.
- **Production Hardening:** Strict `.jpg/.jpeg/.png` whitelist, magic-byte & `cv2.imdecode` validation, 8 MB / 8000×8000 decompression-bomb guard, per-IP rate limiting (`3/min`, `15/day`), global daily cap (`100/day`), and single-concurrency inference lock (`asyncio.Semaphore(1)` + bounded queue).

---

## Datasets & Training Strategy (3-Source Pipeline)

To achieve accurate panel-level localization without triggering false alarms on clean vehicles, the vision pipeline combines **3 distinct data sources**:

| # | Dataset / Source | Role in Pipeline | Split & Classes | Why It Matters |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **CarDD** *(Car Damage Detection)* | Primary damage segmentation training | `2,816` train / `810` val / `374` test — 6 classes (`dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, `tire flat`) | Converted from COCO polygons to YOLO-seg format (`scripts/prepare_cardd_yolo.py`) for pixel-accurate damage masks. |
| **2** | **Stanford Cars** *(Undamaged Negatives)* | Hard-negative background augmentation | `350` train / `80` val clean vehicle images (empty `.txt` labels) | **False-Positive (FP) Reduction:** Teaches the damage model to ignore glossy reflections, shadows, and normal body lines on undamaged cars. |
| **3** | **Car Parts Segmentation** *(`mitbersh/car-parts-segmentation`)* | Parallel body-panel segmentation branch | 33 vehicle component classes (`parts_segmentation.onnx`) | Localizes left/right doors, bolted front `fender` vs. welded `quarter-panel`, bumpers, lamps, and glass so damage masks can be mapped to exact panels. |

---

## Model Ablation & Benchmark Results

Damage segmentation models were trained on **CarDD + Stanford Cars hard negatives** on 2× NVIDIA T4 GPUs:

### Architecture Comparison (Validation Set)

| Model | Backbone / Setup | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `YOLO11m-seg` | Fine-tuned on CarDD + Stanford Cars negatives | 0.762 | 0.606 | 0.754 | 0.571 |
| **`YOLO26m-seg` (Production)** | **100 epochs on CarDD + Stanford Cars negatives** | **0.784** | **0.624** | **0.778** | **0.593** |

### Hard-Negative Training Ablation (Independent Test Sets)

Evaluated on **374 unseen damaged vehicles** (`CarDD test` split) and **150 unseen undamaged vehicles** (`Stanford Cars test` split, never used during training) at `imgsz=800` via [`scripts/eval_hard_negative.py`](scripts/eval_hard_negative.py):

| Metric | `YOLO11m-seg` (Baseline, CarDD only) | `YOLO11m-seg` (+ Hard-Negatives) | **`YOLO26m-seg` (+ Hard-Negatives, Prod)** |
| :--- | :---: | :---: | :---: |
| **CarDD Test — Mask Precision** | 0.681 | **0.793** | 0.782 |
| **CarDD Test — Mask Recall** | 0.603 | 0.737 | **0.749** |
| **CarDD Test — Mask mAP50** | 0.649 | **0.780** | 0.772 |
| **CarDD Test — Mask mAP50-95** | 0.474 | **0.581** | 0.576 |
| **Clean Cars FPR (raw `conf=0.25`)** | 56.0% (`84/150`) | 6.0% (`9/150`) | **0.67% (`1/150`)** |
| **Clean Cars FP / image (raw `conf=0.25`)** | 0.767 | 0.060 | **0.007** |
| **Clean Cars FPR (prod class thresholds)** | 20.0% (`30/150`) | 4.0% (`6/150`) | **0.0% (`0/150`)** |
| **Clean Cars FP / image (prod thresholds)** | 0.260 | 0.040 | **0.000** |

> **Key Takeaway:** Without hard-negative background images, the baseline model flagged **56.0%** of undamaged vehicles as damaged (mostly confusing glossy headlights, wheels, and reflections for `lamp broken`, `tire flat`, and `scratch`). Adding Stanford Cars hard negatives cut raw FPR by **9.3×** on `YOLO11m-seg` while simultaneously improving test Recall (`0.603 → 0.737`). Moving to **`YOLO26m-seg`** further reduced raw FPR to **0.67%** (**0.0%** with class-specific production thresholds) while achieving the highest test Recall (**0.749**).

### Per-Class Mask mAP50 (`YOLO26m-seg`, Validation Set)

| Class | `glass shatter` | `tire flat` | `lamp broken` | `dent` | `scratch` | `crack` | **All (mean)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mask mAP50** | 0.993 | 0.972 | 0.910 | 0.620 | 0.601 | 0.572 | **0.778** |

### Production End-to-End CPU Inference Benchmark (`PyTorch` vs `ONNX Runtime`)

Models were trained on 2× T4 GPUs, while production inference targets **GPU-less CPU cloud instances** (e.g., AWS EC2 `t3.small` / `t3.medium`) to minimize hosting cost. Benchmarked in isolated child processes via [`scripts/benchmark_onnx.py`](scripts/benchmark_onnx.py) on **AMD Ryzen 9 8940HX** (High Performance mode) under **standardized, equalized conditions**:
- **Latency & Peak RAM:** **3 interleaved rounds** (`A→B→C`, `B→C→A`, `C→A→B`), `N=50` CarDD `test` images per round (`150` timed dual-model inferences per backend), `3` warmup images, `conf=0.25`, `iou=0.70`, `max_det=100`, `retina_masks=True` (original-resolution masks across all 3 backends), `imgsz=800` (damage) + `768` (car parts) — **full end-to-end segmentation**.
- **Accuracy (Shared Official Evaluator):** All 3 backends evaluated with the **exact same `pycocotools.COCOeval(iouType="segm")`** against `CarDD_release/CarDD_COCO/annotations/instances_test2017.json` (all 374 test images, `conf=0.001`, `iou=0.70`, `max_det=100`, original-resolution RLE masks).
- **Preprocessing & Mask Parity:** Direct pixel-level comparison between `PyTorch` and `Pure ONNX` across 15 test images confirmed **Mean Matched Mask IoU = `0.9594`**.
- **Thread Configuration:** `PyTorch` (`torch.set_num_threads(16)`), `Pure ONNX` (`intra_op_num_threads=16, inter_op=1`), `Ultralytics + ONNX` (`torch.set_num_threads(16)`; internal ORT session uses Ultralytics default threading).

| Runtime Backend (Full E2E, `retina_masks=True`) | Mean Latency (`3 rounds`) | P95 Tail Latency (`3 rounds`) | Peak RAM (RSS) | Model Size (Combined) | Official `pycocotools` `segm AP@50` / `AP@50:95` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PyTorch (.pt)`** (`torch 2.15`, `16` threads) | **`238.9 ± 0.4 ms`** | **`268.4 ± 1.3 ms`** | `1,300.1 MB` | **74.3 MB** | `0.7695` / `0.5676` |
| **`Ultralytics + ONNX (.onnx)`** *(legacy wrapper)* | `348.5 ± 1.5 ms` | `368.4 ± 0.5 ms` | `1,908.7 MB` | `130.1 MB` | `0.7718` / `0.5677` |
| **`Pure ONNX Runtime (.onnx)`** *(Production [`app/onnx_seg.py`](app/onnx_seg.py), zero PyTorch)* | `323.3 ± 0.2 ms` | `347.1 ± 1.5 ms` | **`1,236.4 MB`** | `130.1 MB` | **`0.7701` / `0.5652`** |

> **Key Takeaway (Honest Engineering Trade-off):** Under strictly equalized conditions (`retina_masks=True`, `≤ ±1.5 ms` variance across 3 interleaved rounds), modern **PyTorch 2.15 (oneDNN)** achieved the fastest raw CPU latency on 16-core AVX-512 (`238.9 ms` vs `323.3 ms`). However, **Pure ONNX Runtime (`app/onnx_seg.py`)** was selected for containerized deployment because it outperforms the legacy `Ultralytics + ONNX` wrapper on both speed (`348.5 → 323.3 ms`) and memory (**`-672.3 MB` Peak RAM**, `1,908.7 → 1,236.4 MB`), achieves the lowest Peak RAM (`1,236.4 MB`), removes the ~1.5 GB `torch`/`ultralytics` dependency from `requirements-prod.txt` & Docker, and maintains official `pycocotools` `segm AP@50:95` parity (`0.5652` vs `0.5676`, Δ `-0.0024`).

---

## Quickstart

### 1. Local Setup

```bash
git clone https://github.com/musatopcubasi/auto-damage-appraisal.git
cd auto-damage-appraisal

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements-prod.txt
cp .env.example .env
# Add your OPENAI_API_KEY in .env

python app/main.py
```

Open `http://127.0.0.1:8000` (Swagger API docs available at `http://127.0.0.1:8000/docs`).

### 2. Docker / AWS EC2 Deployment

```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY and optional rate-limit overrides

docker compose up -d --build
```

The container runs as a non-root user (`appuser`) with a built-in `/api/health` healthcheck, `restart: unless-stopped`, and a 2 GB memory cap suitable for small CPU instances (e.g., AWS EC2 `t3.small` / `t3.medium`).

---

## Running Tests

The test suite runs completely offline (zero OpenAI API calls and zero ONNX weight loading required) and verifies multi-photo deduplication, deterministic RAG retrieval, file/magic-byte security, rate limiting, and bilingual routing:

```bash
pip install pytest httpx
pytest -v
```

---

## Project Structure

```text
.
├── app/
│   ├── main.py              # Hardened FastAPI server, rate-limiting & queue control
│   ├── onnx_seg.py          # Production pure ONNX Runtime YOLO-seg engine (zero PyTorch)
│   ├── vision.py            # Dual-model mask intersection & multi-angle deduplication
│   ├── rag.py               # Hybrid RAG engine (chunking, embeddings cache, debug CLI)
│   └── static/index.html    # Minimalist shadcn/ui bilingual (TR/EN) web frontend
├── knowledge_base/
│   ├── 01_mevzuat_ve_kasko_kurallari.md
│   ├── 02_olcum_metodolojisi_ve_siddet_esikleri.md
│   ├── 03_parca_bazli_hasar_karar_matrisi.md
│   ├── 04_iscilik_ve_sure_tahmin_rehberi.md
│   └── SOURCES.md           # Official regulatory & technical reference manifest
├── tests/
│   ├── test_vision_merge.py # Severity thresholds & multi-angle deduplication tests
│   ├── test_rag.py          # Curated KB loading & deterministic retrieval tests
│   └── test_api_security.py # Magic-byte, size, extension, rate-limit & TR/EN tests
├── weights/
│   ├── damageyolo26.onnx
│   └── parts_segmentation.onnx
├── .github/workflows/ci.yml # Automated pytest GitHub Actions workflow
├── run_eksper.py            # Concise TR/EN structured JSON appraisal runner
├── Dockerfile               # Lightweight CPU-only production container
├── docker-compose.yml       # Single-command EC2 deployment config
└── requirements-prod.txt    # CPU-only production dependencies
```

---

## Disclaimer

This system provides a **photo-based preliminary appraisal** for decision-support and demonstration purposes only. Final repair scope, hidden structural damage, physical measurements, and policy coverage must always be confirmed by a licensed automotive insurance adjuster.
