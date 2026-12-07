"""API security, validation, rate-limiting, and bilingual parameter tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_mod


def _make_valid_jpeg_bytes(width: int = 64, height: int = 64) -> bytes:
    img = np.full((height, width, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    # Reset in-memory rate-limit counters before each test
    main_mod._ip_minute_hits.clear()
    main_mod._ip_daily_hits.clear()
    main_mod._daily_global_hits = 0

    # Skip heavy ONNX model loading during CI unit tests
    class DummyAnalyzer:
        def warmup(self) -> None:
            return None

    monkeypatch.setattr(main_mod, "get_analyzer", lambda: DummyAnalyzer())

    with TestClient(main_mod.app) as c:
        yield c


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_index_serves_bilingual_ui(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "langTrBtn" in res.text
    assert "langEnBtn" in res.text


def test_rejects_disallowed_extension_webp(client: TestClient) -> None:
    res = client.post(
        "/api/analyze",
        files=[("files", ("photo.webp", b"RIFF0000WEBP", "image/webp"))],
    )
    assert res.status_code == 400


def test_rejects_fake_jpeg_magic_bytes(client: TestClient) -> None:
    res = client.post(
        "/api/analyze",
        files=[("files", ("fake.jpg", b"not-a-real-jpeg-file", "image/jpeg"))],
    )
    assert res.status_code == 400


def test_rejects_oversized_file(client: TestClient) -> None:
    oversized = b"\xff\xd8\xff" + (b"\x00" * (main_mod.MAX_FILE_SIZE_BYTES + 10))
    res = client.post(
        "/api/analyze",
        files=[("files", ("huge.jpg", oversized, "image/jpeg"))],
    )
    assert res.status_code == 413


def test_rejects_more_than_max_files(client: TestClient) -> None:
    jpg = _make_valid_jpeg_bytes()
    files = [("files", (f"img_{i}.jpg", jpg, "image/jpeg")) for i in range(main_mod.MAX_FILES + 1)]
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 400


def test_rate_limit_blocks_fourth_request_and_forwards_lang(client: TestClient, monkeypatch) -> None:
    captured_langs: list[str] = []

    def fake_process_sync(validated_files, t_start, lang="tr"):
        captured_langs.append(lang)
        return {
            "hasar_tespit_edildi": False,
            "lang": lang,
            "gorsel_sayisi": len(validated_files),
            "islem_suresi_ms": 12.3,
            "images": [],
            "rag_kaynaklari": [],
            "rapor": {
                "tahmini_teslim_gun": "-",
                "tahmini_iscilik_saat": "-",
                "parca_kararlari": [],
                "sokum_kontrol": [],
                "not": "No damage",
            },
        }

    monkeypatch.setattr(main_mod, "_process_sync", fake_process_sync)
    jpg = _make_valid_jpeg_bytes()

    # First 3 requests succeed (RATE_LIMIT_PER_MIN defaults to 3)
    for idx in range(main_mod.RATE_LIMIT_PER_MIN):
        lang_val = "en" if idx == 0 else "tr"
        res = client.post(
            "/api/analyze",
            files=[("files", ("car.jpg", jpg, "image/jpeg"))],
            data={"lang": lang_val},
        )
        assert res.status_code == 200
        assert res.json()["lang"] == lang_val

    assert captured_langs[0] == "en"

    # 4th request within the same minute must return 429 Too Many Requests
    blocked = client.post(
        "/api/analyze",
        files=[("files", ("car.jpg", jpg, "image/jpeg"))],
        data={"lang": "en"},
    )
    assert blocked.status_code == 429
