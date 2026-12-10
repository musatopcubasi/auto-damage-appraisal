"""Production-hardened FastAPI service for preliminary vehicle damage appraisal
(file validation, per-IP/daily rate limiting, and bounded inference concurrency)."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import os
import struct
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
UPLOAD_CHUNK_SIZE = 64 * 1024  # 64 KB streaming chunk size
MAX_IMAGE_DIM = 8000  # Decompression bomb width/height guard
MAX_IMAGE_PIXELS = 40_000_000  # 40 MP total pixel budget
_MAX_TRACKED_IPS = 2000

# Only trust forwarded IP headers when peer matches configured reverse proxies
def _parse_trusted_proxies(raw: str) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        try:
            nets.append(ipaddress.ip_network(token, strict=False))
        except ValueError:
            continue
    return nets


_trusted_proxy_networks = _parse_trusted_proxies(os.getenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1"))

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


def _is_trusted_proxy(peer_ip: str | None) -> bool:
    if not peer_ip:
        return False
    try:
        addr = ipaddress.ip_address(peer_ip.strip())
    except ValueError:
        return False
    return any(addr in net for net in _trusted_proxy_networks)


def get_client_ip(request: Request) -> str:
    peer_ip = request.client.host if request.client else None
    if _is_trusted_proxy(peer_ip):
        cf_ip = request.headers.get("cf-connecting-ip")
        if cf_ip and cf_ip.strip():
            return cf_ip.strip()
        xff = request.headers.get("x-forwarded-for")
        if xff and xff.split(",")[0].strip():
            return xff.split(",")[0].strip()
    return peer_ip or "unknown"


def _prune_stale_ip_buckets(now: float) -> int:
    """Evict expired IP minute-window entries to prevent unbounded memory growth."""
    stale_ips = [ip for ip, dq in _ip_minute_hits.items() if not dq or (now - dq[-1]) > 60.0]
    for ip in stale_ips:
        del _ip_minute_hits[ip]
    if len(_ip_minute_hits) > _MAX_TRACKED_IPS:
        overflow = len(_ip_minute_hits) - _MAX_TRACKED_IPS
        oldest = sorted(_ip_minute_hits.items(), key=lambda item: item[1][-1] if item[1] else 0.0)[:overflow]
        for ip, _ in oldest:
            del _ip_minute_hits[ip]
    return len(stale_ips)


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
    if len(_ip_minute_hits) >= 256:
        _prune_stale_ip_buckets(now)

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


async def read_upload_bounded(upload: UploadFile, max_bytes: int, filename: str) -> bytes:
    """Stream upload in chunks so oversized payloads abort before full RAM allocation."""
    buf = bytearray()
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} 8 MB sınırını aşıyor. Lütfen daha küçük bir fotoğraf yükleyin.",
            )
    return bytes(buf)


_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
})


def _parse_image_dimensions_from_header(raw_bytes: bytes, ext: str) -> tuple[int, int] | None:
    """Inspect PNG IHDR or JPEG SOF header dimensions before full pixel decode."""
    if ext == ".png":
        if len(raw_bytes) >= 24 and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n" and raw_bytes[12:16] == b"IHDR":
            w, h = struct.unpack(">II", raw_bytes[16:24])
            return (w, h)
        return None

    if ext in {".jpg", ".jpeg"} and len(raw_bytes) >= 4 and raw_bytes[:2] == b"\xff\xd8":
        pos = 2
        n = len(raw_bytes)
        while pos < n:
            while pos < n and raw_bytes[pos] != 0xFF:
                pos += 1
            while pos < n and raw_bytes[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = raw_bytes[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if marker == 0xDA:  # Start of Scan
                break
            if pos + 2 > n:
                break
            seg_len = struct.unpack(">H", raw_bytes[pos : pos + 2])[0]
            if seg_len < 2 or pos + seg_len > n:
                break
            if marker in _JPEG_SOF_MARKERS and pos + 7 <= n:
                h, w = struct.unpack(">HH", raw_bytes[pos + 3 : pos + 7])
                return (w, h)
            pos += seg_len
    return None


def validate_image_bytes(raw_bytes: bytes, ext: str, filename: str) -> None:
    """Verify file size, JPEG/PNG magic bytes, pre-decode dimensions, and OpenCV decode."""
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

    header_dims = _parse_image_dimensions_from_header(raw_bytes, ext)
    if header_dims is not None:
        hw, hh = header_dims
        if hw == 0 or hh == 0 or hw > MAX_IMAGE_DIM or hh > MAX_IMAGE_DIM or (hw * hh) > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=400,
                detail=f"Desteklenmeyen görsel çözünürlüğü ({hw}x{hh}): {filename}",
            )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail=f"Bozuk veya okunamayan görsel: {filename}")
    h, w = img.shape[:2]
    if h == 0 or w == 0 or h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM or (w * h) > MAX_IMAGE_PIXELS:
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
        raw_bytes = await read_upload_bounded(upload, MAX_FILE_SIZE_BYTES, safe_name)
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
