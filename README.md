# Vehicle Insurance Preliminary Appraisal System (Eksper Ön Onay)

[![CI](https://github.com/musatopcubasi/auto-damage-appraisal/actions/workflows/ci.yml/badge.svg)](https://github.com/musatopcubasi/auto-damage-appraisal/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-18181b)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-18181b)
![OpenVINO](https://img.shields.io/badge/OpenVINO-CPU-18181b)
[![License: MIT](https://img.shields.io/badge/License-MIT-18181b.svg)](LICENSE)

An end-to-end, production-hardened **computer vision + cross-lingual Hybrid RAG** system for preliminary automotive insurance appraisal. Given 1–6 multi-angle photos of a vehicle, it runs dual segmentation models, intersects damage masks with 33 body-panel classes, deduplicates overlapping panels across angles, retrieves relevant Turkish insurance & repair standards (SEDDK, TSB, AZT), and synthesizes a concise, explainable preliminary appraisal report in **Turkish (`TR`) or English (`EN`)** with an interactive top-down vehicle body diagram.

<p align="center">
  <img src="docs/demo.gif" alt="Auto Damage Appraisal Demo (EN mode: multi-angle upload, interactive body diagram, and RAG evidence panel)" width="960" />
</p>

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
- **Explainable AI & Legal Honesty:** Collapsible **RAG Sources & Technical Rationale** panel exposes per-panel reasoning and exact retrieved knowledge-base sections, enforced end-to-end via strict Pydantic JSON schemas (`responses.parse` + `Literal` decision tags). Strictly distinguishes 2D pixel-area proxy percentages from physical cm/mm measurements and never fabricates currency prices or law articles.
- **Interactive Vehicle Body Diagram:** Top-down SVG appraisal diagram color-coded by decision severity with bidirectional hover highlighting between the table and car panels, plus clean print/PDF export.
- **Production Hardening:** Strict `.jpg/.jpeg/.png` whitelist, streaming 8 MB upload cutoff, pre-decode PNG/JPEG header dimension guard (`8000×8000` / `40 MP`), `cv2.imdecode` validation, trusted-proxy IP checks (`TRUSTED_PROXY_IPS`), bounded IP rate-limit buckets (`3/min`, `15/day`), global daily cap (`100/day`), and single-concurrency inference lock (`asyncio.Semaphore(1)` + bounded queue).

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

### Production Cloud CPU Benchmark (`AWS EC2 m7i-flex.large` — Intel Xeon Sapphire Rapids)

Models were trained on 2× T4 GPUs, while cloud production inference targets **GPU-less CPU instances** to minimize hosting cost. Benchmarks were run directly on **AWS EC2 `m7i-flex.large`** (**2 vCPU Intel Xeon Sapphire Rapids, 8 GiB RAM**, Ubuntu 24.04 LTS) in isolated child processes via [`scripts/benchmark_onnx.py`](scripts/benchmark_onnx.py) (`--include-openvino`):
- **Latency & Peak RAM:** `conf=0.25`, `iou=0.70`, `max_det=100`, `retina_masks=True` (original-resolution masks across all backends), `imgsz=800` (damage) + `768` (car parts), `3` warmup images — **full end-to-end segmentation**. Primary rows reflect **3 interleaved rounds × 30 images**; thread-sweep (`intra_op=1`, `N=15`) and precision-ablation (`OpenVINO FP32`, `N=30`) follow-ups are noted explicitly.
- **Accuracy (Shared Official Evaluator):** Evaluated with the **exact same `pycocotools.COCOeval(iouType="segm")`** against `CarDD_release/CarDD_COCO/annotations/instances_test2017.json` (all 374 test images, `conf=0.001`, `iou=0.70`, `max_det=100`, original-resolution RLE masks).
- **Local vs. Cloud Execution:** Local runs automatically use `.pt` weights (`PyTorch` GPU/CPU) when present; containerized EC2 / GitHub deployments ship only `.onnx` weights and run **OpenVINO CPU** (with automatic `onnxruntime` fallback on import or compilation failure) at zero PyTorch overhead.

| Runtime Backend (`AWS EC2 m7i-flex.large`, 2 vCPU, Full E2E) | Mean Latency | P95 Tail Latency | Peak RAM (RSS) | Model Size (Combined) | Official `pycocotools` `segm AP@50` / `AP@50:95` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PyTorch CPU (.pt)`** (`threads=2`, Intel oneDNN, `3×30`) | `1,395.8 ± 8.1 ms` | `1,533.0 ± 5.8 ms` | `1,030.0 MB` | **74.3 MB** | `0.7695` / `0.5676` |
| **`Ultralytics + ONNX (.onnx)`** *(legacy wrapper, `3×30`)* | `1,923.5 ± 3.9 ms` | `1,984.7 ± 10.0 ms` | `1,717.1 MB` | `130.1 MB` | `0.7718` / `0.5677` |
| **`Pure ONNX Runtime (.onnx)`** (`intra_op=1`, `N=15` sweep) | `1,972.7 ms` | `2,006.4 ms` | `1,301.1 MB` | `130.1 MB` | `0.7701` / `0.5652` |
| **`OpenVINO CPU (Forced FP32)`** (`N=30`, `Mask IoU=1.0000` vs ORT) | `1,845.2 ms` | `1,892.7 ms` | — | `130.1 MB` | `0.7701` / `0.5652` *(FP32 exact)* |
| **`OpenVINO CPU (Auto Precision)`** *(Production [`app/onnx_seg.py`](app/onnx_seg.py), `3×30`)* | **`449.3 ± 1.3 ms`** | **`458.5 ± 1.6 ms`** | **`626.7 MB`** | `130.1 MB` | **`0.7703` / `0.5665`** |

> **Key Takeaway (Runtime + Precision Ablation):** Stage-level profiling showed **98.7%** of Pure ONNX Runtime latency sat inside `CPUExecutionProvider` (MLAS) rather than postprocessing (`33 ms` total). Comparing `OpenVINO Forced FP32` (`1,845.2 ms`) against `OpenVINO Auto Precision` (`449.3 ± 1.3 ms`) proves the **4.1× speedup** on AWS EC2 `m7i-flex.large` comes from OpenVINO's automatic lower-precision execution on 4th Gen Intel Xeon Sapphire Rapids rather than runtime switching alone — achieving **3.11× faster latency than PyTorch CPU**, **626.7 MB Peak RAM** (`-63.5%` vs. Ultralytics-ONNX, `-39.2%` vs. PyTorch), zero PyTorch in Docker, and full official `pycocotools` `segm AP@50:95` parity (`0.5665` vs `0.5676`, Δ `-0.0011`). *(Methodology note: speedup ratios reflect each runtime's tuned/recommended CPU thread configuration; primary rows use 3×30 interleaved rounds while `Pure ONNX` `N=15` and `OpenVINO FP32` `N=30` are follow-up diagnostic sweeps.)*

### Benchmark Artifacts & Visual Evidence

Raw metrics, training configurations, and charts are published in [`docs/benchmarks/`](docs/benchmarks/) (and see [`MODEL_CARD.md`](MODEL_CARD.md) for dataset provenance and limitations):

<p align="center">
  <img src="docs/benchmarks/hard_negative_ablation.png" alt="Hard-negative training ablation chart" width="880" />
</p>
<p align="center">
  <img src="docs/benchmarks/ec2_inference_benchmark.png" alt="AWS EC2 m7i-flex.large inference latency and peak RAM chart" width="880" />
</p>

- [`docs/benchmarks/hard_negative_ablation.json`](docs/benchmarks/hard_negative_ablation.json) — Full per-class false-positive breakdown & CarDD test metrics
- [`docs/benchmarks/ec2_m7i_flex_benchmark.json`](docs/benchmarks/ec2_m7i_flex_benchmark.json) — AWS EC2 `m7i-flex.large` backend latency, RSS RAM, and COCOeval parity data
- [`docs/benchmarks/yolo11m_seg_800_args.yaml`](docs/benchmarks/yolo11m_seg_800_args.yaml) & [`docs/benchmarks/yolo11m_seg_800_results.csv`](docs/benchmarks/yolo11m_seg_800_results.csv) — Baseline YOLO training hyperparameters and epoch-level curves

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
│   ├── onnx_seg.py          # Production OpenVINO / ONNX Runtime YOLO-seg engine (zero PyTorch)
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
├── run_eksper.py            # Concise TR/EN Pydantic Structured Outputs appraisal runner
├── MODEL_CARD.md            # Model provenance, metrics, and known limitations
├── Dockerfile               # Lightweight CPU-only production container
├── docker-compose.yml       # Single-command EC2 deployment config
└── requirements-prod.txt    # Bounded CPU-only production dependencies
```

---

## Disclaimer

This system provides a **photo-based preliminary appraisal** for decision-support and demonstration purposes only. Final repair scope, hidden structural damage, physical measurements, and policy coverage must always be confirmed by a licensed automotive insurance adjuster.
