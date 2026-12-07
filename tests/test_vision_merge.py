"""Unit tests for multi-photo vision output merging and deduplication."""

from __future__ import annotations

from app.vision import classify_severity, merge_vision_outputs


def test_classify_severity_thresholds() -> None:
    assert classify_severity(2.5) == "Küçük"
    assert classify_severity(5.0) == "Orta"
    assert classify_severity(20.0) == "Orta"
    assert classify_severity(20.1) == "Büyük"


def test_merge_single_image_passthrough() -> None:
    single = {
        "gorsel": "angle1.jpg",
        "islem_suresi_ms": 720.0,
        "hasar_tespit_edildi": True,
        "hasarli_parca_sayisi": 1,
        "tespit_edilen_tum_parcalar": ["Kapı"],
        "hasarli_parcalar": [
            {
                "parca": "Kapı",
                "parca_detay": "left_front-door",
                "oran_turu": "parca_yuzeyi",
                "toplam_hasar_orani_pct": 12.4,
                "genel_siddet": "Orta",
                "hasarlar": [
                    {
                        "hasar_turu": "Göçük",
                        "hasar_turu_en": "dent",
                        "guven": 0.88,
                        "alan_orani_pct": 12.4,
                        "siddet": "Orta",
                    }
                ],
            }
        ],
        "belirsiz_tespitler": [],
        "ham_tespitler": [],
    }
    assert merge_vision_outputs([single]) is single


def test_merge_deduplicates_same_part_across_angles() -> None:
    img1 = {
        "gorsel": "front_left.jpg",
        "islem_suresi_ms": 700.0,
        "hasar_tespit_edildi": True,
        "hasarli_parca_sayisi": 1,
        "tespit_edilen_tum_parcalar": ["Kapı", "Tampon"],
        "hasarli_parcalar": [
            {
                "parca": "Kapı",
                "parca_detay": "left_front-door",
                "oran_turu": "parca_yuzeyi",
                "toplam_hasar_orani_pct": 9.5,
                "genel_siddet": "Orta",
                "hasarlar": [
                    {
                        "hasar_turu": "Göçük",
                        "hasar_turu_en": "dent",
                        "guven": 0.72,
                        "alan_orani_pct": 9.5,
                        "siddet": "Orta",
                    }
                ],
            }
        ],
        "belirsiz_tespitler": [],
        "ham_tespitler": [],
    }
    img2 = {
        "gorsel": "side_left.jpg",
        "islem_suresi_ms": 710.0,
        "hasar_tespit_edildi": True,
        "hasarli_parca_sayisi": 2,
        "tespit_edilen_tum_parcalar": ["Kapı", "Çamurluk"],
        "hasarli_parcalar": [
            {
                "parca": "Kapı",
                "parca_detay": "left_front-door",
                "oran_turu": "parca_yuzeyi",
                "toplam_hasar_orani_pct": 24.2,
                "genel_siddet": "Büyük",
                "hasarlar": [
                    {
                        "hasar_turu": "Göçük",
                        "hasar_turu_en": "dent",
                        "guven": 0.91,
                        "alan_orani_pct": 24.2,
                        "siddet": "Büyük",
                    }
                ],
            },
            {
                "parca": "Çamurluk",
                "parca_detay": "left_fender",
                "oran_turu": "parca_yuzeyi",
                "toplam_hasar_orani_pct": 16.0,
                "genel_siddet": "Orta",
                "hasarlar": [
                    {
                        "hasar_turu": "Çizik",
                        "hasar_turu_en": "scratch",
                        "guven": 0.81,
                        "alan_orani_pct": 16.0,
                        "siddet": "Orta",
                    }
                ],
            },
        ],
        "belirsiz_tespitler": [],
        "ham_tespitler": [],
    }

    merged = merge_vision_outputs([img1, img2])
    assert merged["hasar_tespit_edildi"] is True
    assert merged["hasarli_parca_sayisi"] == 2
    assert merged["islem_suresi_ms"] == 1410.0

    by_detail = {p["parca_detay"]: p for p in merged["hasarli_parcalar"]}
    assert set(by_detail.keys()) == {"left_front-door", "left_fender"}
    # Should keep the clearer angle with larger damage ratio (24.2% > 9.5%)
    assert by_detail["left_front-door"]["toplam_hasar_orani_pct"] == 24.2
    assert by_detail["left_front-door"]["genel_siddet"] == "Büyük"


def test_merge_no_damage_across_multiple_images() -> None:
    empty_a = {
        "gorsel": "clean1.jpg",
        "islem_suresi_ms": 650.0,
        "hasar_tespit_edildi": False,
        "hasarli_parca_sayisi": 0,
        "tespit_edilen_tum_parcalar": ["Kaput"],
        "hasarli_parcalar": [],
        "belirsiz_tespitler": [],
        "ham_tespitler": [],
    }
    empty_b = {**empty_a, "gorsel": "clean2.jpg"}
    merged = merge_vision_outputs([empty_a, empty_b])
    assert merged["hasar_tespit_edildi"] is False
    assert merged["hasarli_parca_sayisi"] == 0
    assert merged["hasarli_parcalar"] == []
