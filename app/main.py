"""Production-hardened FastAPI service for preliminary vehicle damage appraisal
(file validation, per-IP/daily rate limiting, and bounded inference concurrency)."""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import tempfile
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.vision import VehicleDamageAnalyzer, merge_vision_outputs  # noqa: E402
from run_eksper import run_concise_report  # noqa: E402


STATIC_DIR = Path(__file__).resolve().parent / "static"

# Strict file upload policy: JPG / JPEG / PNG only
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_FILES = 6
MAX_FILE_SIZE_BYTES = 8 * 1024 * 1024  # 8 MB per file
MAX_IMAGE_DIM = 8000  # Decompression bomb guard

# Rate-limit and concurrency settings (overridable via .env)
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "3"))
RATE_LIMIT_PER_DAY_IP = int(os.getenv("RATE_LIMIT_PER_DAY_IP", "15"))
DAILY_MAX_REPORTS = int(os.getenv("DAILY_MAX_REPORTS", "100"))
MAX_WAITING_QUEUE = int(os.getenv("MAX_WAITING_QUEUE", "3"))

_analyzer: VehicleDamageAnalyzer | None = None
_inference_semaphore = asyncio.Semaphore(1)
_active_or_waiting = 0
_queue_lock = asyncio.Lock()

# In-memory rate-limit counters
_ip_minute_hits: dict[str, deque[float]] = defaultdict(deque)
_ip_daily_hits: dict[str, int] = defaultdict(int)
_daily_global_hits = 0
_current_day = date.today()


def get_analyzer() -> VehicleDamageAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = VehicleDamageAnalyzer()
    return _analyzer


def get_client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_and_record_rate_limit(client_ip: str) -> None:
    """Enforce per-IP minute/daily limits and the global daily report quota."""
    global _daily_global_hits, _current_day

    today = date.today()
    if today != _current_day:
        _ip_daily_hits.clear()
        _daily_global_hits = 0
        _current_day = today

    if _daily_global_hits >= DAILY_MAX_REPORTS:
        raise HTTPException(
            status_code=429,
            detail="Günlük demo analiz kotası doldu. Lütfen yarın tekrar deneyin.",
        )

    now = time.monotonic()
    q = _ip_minute_hits[client_ip]
    while q and (now - q[0]) > 60.0:
        q.popleft()

    if len(q) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(
            status_code=429,
            detail=f"Çok fazla istek gönderdiniz. Dakikada en fazla {RATE_LIMIT_PER_MIN} analiz yapabilirsiniz.",
        )

    if _ip_daily_hits[client_ip] >= RATE_LIMIT_PER_DAY_IP:
        raise HTTPException(
            status_code=429,
            detail=f"Günlük kişisel limitinize ({RATE_LIMIT_PER_DAY_IP} analiz) ulaştınız.",
        )

    q.append(now)
    _ip_daily_hits[client_ip] += 1
    _daily_global_hits += 1


def validate_image_bytes(raw_bytes: bytes, ext: str, filename: str) -> None:
    """Verify file size, JPEG/PNG magic bytes, OpenCV decode integrity, and dimensions."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail=f"Boş dosya: {filename}")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{filename} 8 MB sınırını aşıyor. Lütfen daha küçük bir fotoğraf yükleyin.",
        )

    is_jpeg = raw_bytes[:3] == b"\xff\xd8\xff"
    is_png = raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    if ext in {".jpg", ".jpeg"} and not is_jpeg:
        raise HTTPException(status_code=400, detail=f"Geçersiz JPEG dosya içeriği: {filename}")
    if ext == ".png" and not is_png:
        raise HTTPException(status_code=400, detail=f"Geçersiz PNG dosya içeriği: {filename}")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail=f"Bozuk veya okunamayan görsel: {filename}")
    h, w = img.shape[:2]
    if h == 0 or w == 0 or h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM:
        raise HTTPException(
            status_code=400,
            detail=f"Desteklenmeyen görsel çözünürlüğü ({w}x{h}): {filename}",
        )


def _process_sync(
    validated_files: list[tuple[str, str, bytes]],
    t_start: float,
    lang: str = "tr",
) -> dict[str, Any]:
    norm_lang = "en" if lang == "en" else "tr"
    analyzer = get_analyzer()
    per_image_outputs: list[dict[str, Any]] = []
    images_payload: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        for idx, (filename, ext, raw_bytes) in enumerate(validated_files):
            in_path = tmp_path / f"img_{idx:02d}{ext}"
            vis_path = tmp_path / f"vis_{idx:02d}.jpg"
            in_path.write_bytes(raw_bytes)

            out = analyzer.analyze(in_path, save_vis_path=vis_path)
            out["gorsel"] = filename
            per_image_outputs.append(out)

            annotated_b64 = ""
            if vis_path.exists():
                annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(vis_path.read_bytes()).decode("ascii")

            images_payload.append(
                {
                    "filename": filename,
                    "hasar_sayisi": out.get("hasarli_parca_sayisi", 0),
                    "annotated_image": annotated_b64,
                }
            )

        merged_vision = merge_vision_outputs(per_image_outputs)

        if not merged_vision.get("hasar_tespit_edildi"):
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            no_dmg_note = (
                "No visible body panel, glass, lamp, or tire damage was detected in the uploaded photos."
                if norm_lang == "en"
                else "Yüklenen fotoğraflarda belirgin bir kaporta, cam, far veya lastik hasarı tespit edilmedi."
            )
            return {
                "hasar_tespit_edildi": False,
                "lang": norm_lang,
                "gorsel_sayisi": len(validated_files),
                "islem_suresi_ms": total_ms,
                "images": images_payload,
                "rag_kaynaklari": [],
                "rapor": {
                    "tahmini_teslim_gun": "-",
                    "tahmini_iscilik_saat": "-",
                    "parca_kararlari": [],
                    "sokum_kontrol": [],
                    "not": no_dmg_note,
                },
            }

        rag_payload: dict[str, Any] = run_concise_report(vision_output=merged_vision, lang=norm_lang)

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    return {
        "hasar_tespit_edildi": True,
        "lang": norm_lang,
        "gorsel_sayisi": len(validated_files),
        "model": rag_payload.get("model"),
        "retrieval_mode": rag_payload.get("retrieval_mode"),
        "rag_kaynaklari": rag_payload.get("rag_kaynaklari", []),
        "islem_suresi_ms": total_ms,
        "images": images_payload,
        "rapor": rag_payload.get("rapor"),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_analyzer().warmup()
    yield


app = FastAPI(title="Auto Damage Appraisal API", version="1.2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze_images(
    request: Request,
    files: list[UploadFile] = File(...),
    lang: str = Form("tr"),
) -> JSONResponse:
    global _active_or_waiting
    norm_lang = "en" if str(lang).lower().strip() == "en" else "tr"

    if not files:
        raise HTTPException(status_code=400, detail="Lütfen en az bir fotoğraf seçin.")
    if len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Tek seferde en fazla {MAX_FILES} fotoğraf yükleyebilirsiniz.",
        )

    # 1) Validate extension, file size, magic bytes, and actual image decode
    validated_files: list[tuple[str, str, bytes]] = []
    for upload in files:
        if not upload.filename:
            raise HTTPException(status_code=400, detail="Geçersiz dosya adı.")
        safe_name = Path(upload.filename).name
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Desteklenmeyen format ({safe_name}). Yalnızca JPG, JPEG veya PNG yükleyebilirsiniz.",
            )
        raw_bytes = await upload.read()
        validate_image_bytes(raw_bytes, ext, safe_name)
        validated_files.append((safe_name, ext, raw_bytes))

    # 2) Enforce per-IP rate limits and global daily quota
    client_ip = get_client_ip(request)
    check_and_record_rate_limit(client_ip)

    # 3) Bounded queue and single-concurrency lock (CPU/OOM protection)
    async with _queue_lock:
        if _active_or_waiting >= (1 + MAX_WAITING_QUEUE):
            raise HTTPException(
                status_code=503,
                detail="Sunucu şu an yoğun. Lütfen birkaç saniye sonra tekrar deneyin.",
            )
        _active_or_waiting += 1

    t_start = time.perf_counter()
    try:
        async with _inference_semaphore:
            result = await asyncio.to_thread(_process_sync, validated_files, t_start, norm_lang)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analiz hatası: {exc}") from exc
    finally:
        async with _queue_lock:
            _active_or_waiting -= 1

    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
