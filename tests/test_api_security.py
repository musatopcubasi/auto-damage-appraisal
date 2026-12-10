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


def test_untrusted_proxy_headers_ignored_trusted_honored() -> None:
    class FakeClient:
        def __init__(self, host: str) -> None:
            self.host = host

    class FakeRequest:
        def __init__(self, peer_host: str, headers: dict[str, str]) -> None:
            self.client = FakeClient(peer_host)
            self.headers = headers

    # Spoofed CF/XFF headers from an untrusted peer must be ignored
    untrusted_req = FakeRequest(
        "198.51.100.42",
        {"cf-connecting-ip": "1.2.3.4", "x-forwarded-for": "5.6.7.8"},
    )
    assert main_mod.get_client_ip(untrusted_req) == "198.51.100.42"

    # Trusted proxy peer (default 127.0.0.1) honors cf-connecting-ip / x-forwarded-for
    trusted_cf_req = FakeRequest(
        "127.0.0.1",
        {"cf-connecting-ip": "203.0.113.10", "x-forwarded-for": "5.6.7.8"},
    )
    assert main_mod.get_client_ip(trusted_cf_req) == "203.0.113.10"

    trusted_xff_req = FakeRequest(
        "127.0.0.1",
        {"x-forwarded-for": "203.0.113.11, 10.0.0.1"},
    )
    assert main_mod.get_client_ip(trusted_xff_req) == "203.0.113.11"


def test_predecode_png_bomb_rejected_before_imdecode(client: TestClient, monkeypatch) -> None:
    import struct

    def forbid_imdecode(*_args, **_kwargs):
        raise AssertionError("cv2.imdecode should not be called when header exceeds pixel/dim guard")

    monkeypatch.setattr(main_mod.cv2, "imdecode", forbid_imdecode)

    # Minimal 25-byte PNG header claiming 20000x20000 pixels
    bomb_png = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", 20000, 20000)
        + b"\x08\x02\x00\x00\x00"
    )
    res = client.post(
        "/api/analyze",
        files=[("files", ("bomb.png", bomb_png, "image/png"))],
    )
    assert res.status_code == 400


def test_prune_stale_ip_buckets_evicts_expired_entries() -> None:
    from collections import deque

    main_mod._ip_minute_hits.clear()
    main_mod._ip_minute_hits["old.ip"] = deque([100.0])
    main_mod._ip_minute_hits["fresh.ip"] = deque([190.0])

    removed = main_mod._prune_stale_ip_buckets(now=200.0)
    assert removed == 1
    assert "old.ip" not in main_mod._ip_minute_hits
    assert "fresh.ip" in main_mod._ip_minute_hits
    main_mod._ip_minute_hits.clear()

