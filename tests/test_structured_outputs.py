"""Offline tests for Pydantic Structured Outputs schemas and run_concise_report."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import run_eksper


def test_tr_schema_validates_and_dumps_not_alias() -> None:
    payload = {
        "tahmini_teslim_gun": "3-5 iş günü",
        "tahmini_iscilik_saat": "8-12 saat",
        "parca_kararlari": [
            {
                "parca": "Sol Ön Kapı",
                "parca_kodu": "left_front-door",
                "karar": "Boya",
                "hasar": "Orta Çizik",
                "tahmini_sure": "2-3 iş günü",
                "neden": "Yüzeysel panel çiziği boya onarımı gerektirir.",
            }
        ],
        "sokum_kontrol": ["Kapı içi trim ve fitil kontrolü"],
        "not": "Kesin karar fiziki eksper incelemesine tabidir.",
    }
    model = run_eksper.AppraisalReportTR.model_validate(payload)
    dumped = model.model_dump(by_alias=True)
    assert dumped["not"] == payload["not"]
    assert dumped["parca_kararlari"][0]["karar"] == "Boya"

    json_schema = run_eksper.AppraisalReportTR.model_json_schema()
    assert json_schema["additionalProperties"] is False
    assert "not" in json_schema["properties"]
    assert "not" in json_schema["required"]


def test_schema_rejects_invalid_karar_tag_and_extra_fields() -> None:
    bad_tag = {
        "tahmini_teslim_gun": "2-3 gün",
        "tahmini_iscilik_saat": "4 saat",
        "parca_kararlari": [
            {
                "parca": "Front Bumper",
                "parca_kodu": "front-bumper",
                "karar": "Maybe Repair",
                "hasar": "Scratch",
                "tahmini_sure": "1-2 business days",
                "neden": "Invalid action tag test.",
            }
        ],
        "sokum_kontrol": [],
        "not": "Adjuster inspection required.",
    }
    with pytest.raises(ValidationError):
        run_eksper.AppraisalReportEN.model_validate(bad_tag)

    extra_field = {
        "tahmini_teslim_gun": "2-3 gün",
        "tahmini_iscilik_saat": "4 saat",
        "parca_kararlari": [],
        "sokum_kontrol": [],
        "not": "Note",
        "unexpected_key": 123,
    }
    with pytest.raises(ValidationError):
        run_eksper.AppraisalReportTR.model_validate(extra_field)


def test_run_concise_report_uses_responses_parse_bilingual(monkeypatch) -> None:
    calls: list[dict] = []

    class FakeResponsesAPI:
        def parse(self, **kwargs):
            calls.append(kwargs)
            fmt = kwargs["text_format"]
            if fmt is run_eksper.AppraisalReportEN:
                parsed = fmt.model_validate(
                    {
                        "tahmini_teslim_gun": "2-4 business days",
                        "tahmini_iscilik_saat": "6-10 hours",
                        "parca_kararlari": [
                            {
                                "parca": "Left Front Fender",
                                "parca_kodu": "left_fender",
                                "karar": "Paint",
                                "hasar": "Medium Scratch",
                                "tahmini_sure": "2 business days",
                                "neden": "Outer coat scratch within paint repair threshold.",
                            }
                        ],
                        "sokum_kontrol": ["Check fender liner clips"],
                        "not": "Physical inspection confirms final scope.",
                    }
                )
            else:
                parsed = fmt.model_validate(
                    {
                        "tahmini_teslim_gun": "2-4 iş günü",
                        "tahmini_iscilik_saat": "6-10 saat",
                        "parca_kararlari": [
                            {
                                "parca": "Sol Ön Çamurluk",
                                "parca_kodu": "left_fender",
                                "karar": "Boya",
                                "hasar": "Orta Çizik",
                                "tahmini_sure": "2 iş günü",
                                "neden": "Dış yüzey çiziği boya kapsamındadır.",
                            }
                        ],
                        "sokum_kontrol": ["Davlumbaz klips kontrolü"],
                        "not": "Nihai karar fiziki eksper onayına tabidir.",
                    }
                )

            class FakeResp:
                output_parsed = parsed

            return FakeResp()

    class FakeClient:
        responses = FakeResponsesAPI()

    monkeypatch.setattr(run_eksper.EksperRAG, "_get_client", lambda self: FakeClient())
    monkeypatch.setattr(run_eksper.EksperRAG, "has_api_key", property(lambda self: False))

    vision_sample = {
        "gorsel": "test_car.jpg",
        "hasar_tespit_edildi": True,
        "hasarli_parca_sayisi": 1,
        "hasarli_parcalar": [
            {
                "parca": "Çamurluk",
                "parca_detay": "left_fender",
                "hasarlar": [
                    {
                        "hasar_turu": "Çizik",
                        "hasar_turu_en": "scratch",
                        "alan_orani_yuzde": 8.2,
                        "siddet": "Orta",
                        "guven": 0.72,
                    }
                ],
                "toplam_alan_orani_yuzde": 8.2,
                "max_guven": 0.72,
                "genel_siddet": "Orta",
            }
        ],
    }

    res_tr = run_eksper.run_concise_report(vision_sample, lang="tr")
    assert calls[0]["text_format"] is run_eksper.AppraisalReportTR
    assert res_tr["rapor"]["parca_kararlari"][0]["karar"] == "Boya"
    assert res_tr["rapor"]["not"] == "Nihai karar fiziki eksper onayına tabidir."

    res_en = run_eksper.run_concise_report(vision_sample, lang="en")
    assert calls[1]["text_format"] is run_eksper.AppraisalReportEN
    assert res_en["rapor"]["parca_kararlari"][0]["karar"] == "Paint"
    assert res_en["rapor"]["not"] == "Physical inspection confirms final scope."
