"""Concise structured JSON preliminary appraisal runner for production UI & CLI.

Note: `app/rag.py` is preserved intact for detailed debug/audit Markdown reports.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag import EksperRAG  # noqa: E402


DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "final"

DecisionTagTR = Literal[
    "Değişen",
    "Boya",
    "Lokal Boya",
    "PDR",
    "Plastik Onarım + Boya",
    "Pasta-Cila",
    "Fiziki Kontrol",
]

DecisionTagEN = Literal[
    "Replace",
    "Paint",
    "Spot Paint",
    "PDR",
    "Plastic Repair + Paint",
    "Polish",
    "Physical Inspection",
]


class PartDecisionTR(BaseModel):
    """Structured per-panel repair/replace decision in Turkish."""

    model_config = ConfigDict(extra="forbid")

    parca: str
    parca_kodu: str | None
    karar: DecisionTagTR
    hasar: str
    tahmini_sure: str
    neden: str


class AppraisalReportTR(BaseModel):
    """Strict Structured Output schema for Turkish preliminary appraisal reports."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    tahmini_teslim_gun: str
    tahmini_iscilik_saat: str
    parca_kararlari: list[PartDecisionTR]
    sokum_kontrol: list[str]
    not_: str = Field(alias="not")


class PartDecisionEN(BaseModel):
    """Structured per-panel repair/replace decision in English."""

    model_config = ConfigDict(extra="forbid")

    parca: str
    parca_kodu: str | None
    karar: DecisionTagEN
    hasar: str
    tahmini_sure: str
    neden: str


class AppraisalReportEN(BaseModel):
    """Strict Structured Output schema for English preliminary appraisal reports."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    tahmini_teslim_gun: str
    tahmini_iscilik_saat: str
    parca_kararlari: list[PartDecisionEN]
    sokum_kontrol: list[str]
    not_: str = Field(alias="not")

CONCISE_SYSTEM_PROMPT_TR = """Sen Türkiye sigorta ve oto ekspertiz standartlarına hâkim bir Eksper Ön Onay Asistanısın.
Yalnızca sana verilen CONTEXT belgelerine ve YOLO JSON çıktısına dayanarak, ÇOK KISA, NET ve doğrudan aksiyon etiketi veren bir JSON yanıt üret.

KURALLAR:
1. Yalnızca geçerli JSON döndür (kod bloğu ```json ... ``` veya ek açıklama yazma).
2. Kesin TL fiyat veya kesin cm ölçümü UYDURMA.
3. Her parça için `karar` alanı SADECE şu 7 net etiketten biri olmalıdır (uzun cümle veya "değerlendirilsin" gibi yuvarlak ifadeler yazma):
   - "Değişen"
   - "Boya"
   - "Lokal Boya"
   - "PDR"
   - "Plastik Onarım + Boya"
   - "Pasta-Cila"
   - "Fiziki Kontrol"
4. Etiket seçim rehberi:
   - Kapı/Kaput/Bagaj/Ön Çamurluk (`fender`): `Büyük` göçük (>%20), cıvatalı ön çamurlukta göçük >=%15 veya metal sacda yırtık (`crack`) -> "Değişen".
   - Orta göçük (%5-%20, ön çamurluk <15%) veya Orta/Büyük çizik -> "Boya".
   - Küçük çizik (<%5, Zone A hariç) -> "Lokal Boya" veya "Pasta-Cila".
   - Küçük boyasız göçük (<%5, marşpiyel hariç) -> "PDR".
   - Tampon çizik (Orta/Büyük) -> "Boya" veya "Lokal Boya"; Tampon çatlak/göçük (onarılabilir) -> "Plastik Onarım + Boya"; Tampon büyük yırtık/kopma -> "Değişen".
   - Cam kırığı (`glass shatter`), Far/Stop kırığı (`lamp broken`) -> "Değişen".
   - `Bilinmeyen Parça` -> "Fiziki Kontrol".
5. Parça adını net ve kısa Türkçe yaz (ör. "Sol Ön Kapı", "Sol Arka Kapı", "Sağ Ön Çamurluk", "Ön Tampon").
6. Her parça için `parca_kodu` alanına YOLO JSON'ındaki `parca_detay` değerini (ör. "left_front-door", "front-bumper", "right_fender", "left_quarter-panel") AYNEN kopyala (`null` ise `null` yaz).

DÖNDÜRÜLECEK JSON ŞEMASI:
{
  "tahmini_teslim_gun": "Örn: 4-7 iş günü",
  "tahmini_iscilik_saat": "Örn: 10-20 saat",
  "parca_kararlari": [
    {
      "parca": "Sol Ön Kapı",
      "parca_kodu": "left_front-door",
      "karar": "Değişen",
      "hasar": "Büyük Göçük",
      "tahmini_sure": "2-5 iş günü",
      "neden": "Kısa 1 cümle teknik gerekçe"
    }
  ],
  "sokum_kontrol": ["En fazla 3 kısa madde"],
  "not": "1 kısa cümle fiziki eksper teyit notu"
}
"""

CONCISE_SYSTEM_PROMPT = CONCISE_SYSTEM_PROMPT_TR

CONCISE_SYSTEM_PROMPT_EN = """You are a Vehicle Insurance Preliminary Appraisal Assistant specialized in automotive damage assessment and Turkish insurance/AZT repair standards.
Based strictly on the provided CONTEXT documents (which are in Turkish) and the YOLO JSON output, produce a VERY CONCISE, CLEAR JSON response in ENGLISH with direct action tags.

RULES:
1. Return ONLY valid JSON (no ```json ... ``` code fences or extra commentary).
2. NEVER fabricate exact currency prices or exact physical cm measurements.
3. For every part, the `karar` field MUST be strictly one of these 7 action tags in English:
   - "Replace"
   - "Paint"
   - "Spot Paint"
   - "PDR"
   - "Plastic Repair + Paint"
   - "Polish"
   - "Physical Inspection"
4. Tag selection guide:
   - Door/Hood/Trunk/Front Fender (`fender`): `Büyük` (Major) dent (>20%), bolted front fender dent >=15%, or metal tear (`crack`) -> "Replace".
   - Medium dent (5%-20%, front fender <15%) or Medium/Major scratch -> "Paint".
   - Minor scratch (<5%, outside Zone A) -> "Spot Paint" or "Polish".
   - Minor paintless dent (<5%, excluding rocker panel) -> "PDR".
   - Bumper scratch (Medium/Major) -> "Paint" or "Spot Paint"; Bumper repairable crack/dent -> "Plastic Repair + Paint"; Bumper severe tear/detachment -> "Replace".
   - Glass shatter (`glass shatter`), Headlight/Taillight broken (`lamp broken`) -> "Replace".
   - `Bilinmeyen Parça` (Unknown Part) -> "Physical Inspection".
5. Write `parca` as a clear, concise English part name (e.g., "Left Front Door", "Left Rear Door", "Right Front Fender", "Front Bumper").
6. For every part, copy the exact `parca_detay` string from the YOLO JSON (e.g., "left_front-door", "front-bumper", "right_fender", "left_quarter-panel") into `parca_kodu` (`null` if `null`).
7. Write ALL human-readable fields (`tahmini_teslim_gun`, `tahmini_iscilik_saat`, `parca`, `karar`, `hasar`, `tahmini_sure`, `neden`, `sokum_kontrol`, `not`) in natural, professional ENGLISH.

JSON SCHEMA TO RETURN:
{
  "tahmini_teslim_gun": "e.g., 4-7 business days",
  "tahmini_iscilik_saat": "e.g., 10-20 hours",
  "parca_kararlari": [
    {
      "parca": "Left Front Door",
      "parca_kodu": "left_front-door",
      "karar": "Replace",
      "hasar": "Major Dent",
      "tahmini_sure": "2-5 business days",
      "neden": "Short 1-sentence technical rationale in English"
    }
  ],
  "sokum_kontrol": ["Up to 3 concise disassembly check items in English"],
  "not": "1 short sentence noting final scope requires physical adjuster inspection"
}
"""


def run_concise_report(
    vision_output: dict[str, Any],
    model: str | None = None,
    image_path: Path | None = None,
    include_image: bool = False,
    lang: str = "tr",
) -> dict[str, Any]:
    norm_lang = "en" if str(lang).lower().strip() == "en" else "tr"
    rag = EksperRAG(model=model)
    retrieved = rag.retrieve(vision_output, top_k_semantic=4)
    user_prompt = rag.build_user_prompt(vision_output, retrieved)
    if norm_lang == "en":
        user_prompt += "\n\nIMPORTANT: Produce the entire JSON values strictly in ENGLISH following the English action tags."
    instructions = CONCISE_SYSTEM_PROMPT_EN if norm_lang == "en" else CONCISE_SYSTEM_PROMPT_TR

    client = rag._get_client()
    if include_image and image_path is not None and image_path.exists():
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        ext = image_path.suffix.lower().lstrip(".") or "jpeg"
        mime = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
        user_content: Any = [
            {"type": "input_text", "text": user_prompt},
            {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"},
        ]
    else:
        user_content = user_prompt

    schema_cls = AppraisalReportEN if norm_lang == "en" else AppraisalReportTR
    resp = client.responses.parse(
        model=rag.model,
        instructions=instructions,
        input=[{"role": "user", "content": user_content}],
        text_format=schema_cls,
    )
    parsed_model = getattr(resp, "output_parsed", None)
    if parsed_model is None:
        raw_text = (getattr(resp, "output_text", None) or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.lower().startswith("json"):
                raw_text = raw_text[4:].strip()
        if not raw_text:
            raise ValueError("Model did not return a structured appraisal report.")
        parsed_model = schema_cls.model_validate_json(raw_text)

    parsed = parsed_model.model_dump(by_alias=True)
    rag_kaynaklari = [
        {
            "kaynak": ch.source_file,
            "baslik": ch.heading,
        }
        for ch in retrieved
    ]
    retrieval_mode = (
        "hybrid_openai_embeddings"
        if rag._embeddings is not None
        else "hybrid_local_keyword"
    )
    return {
        "gorsel": vision_output.get("gorsel"),
        "model": rag.model,
        "lang": norm_lang,
        "retrieval_mode": retrieval_mode,
        "rag_kaynaklari": rag_kaynaklari,
        "rapor": parsed,
    }


def print_summary_card(payload: dict[str, Any]) -> None:
    r = payload["rapor"]
    print("\n" + "=" * 56)
    print(f"EKSPER ÖN ONAYI  |  {payload.get('gorsel')}  ({payload.get('model')})")
    print("=" * 56)
    for item in r.get("parca_kararlari", []):
        parca = item.get("parca", "-")
        karar = item.get("karar", "-")
        hasar = item.get("hasar", "")
        sure = item.get("tahmini_sure", "")
        print(f"  {parca:<22} -> {karar:<22} ({hasar} | {sure})")
    print("-" * 56)
    print(f"Tahmini Teslim : {r.get('tahmini_teslim_gun')}  |  İşçilik: {r.get('tahmini_iscilik_saat')}")
    if r.get("sokum_kontrol"):
        print("Söküm Kontrol  : " + " • ".join(r["sokum_kontrol"]))
    if r.get("not"):
        print(f"Not            : {r['not']}")
    print("=" * 56)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Concise Preliminary Appraisal Runner (Vision + Hybrid RAG)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", dest="image_path", help="Input vehicle photo path (Vision + RAG)")
    group.add_argument("--json", dest="json_path", help="Pre-computed vision.py JSON path")
    parser.add_argument("--model", default=None, help="OpenAI model name (default: .env / gpt-6-luna)")
    parser.add_argument("--lang", choices=["tr", "en"], default="tr", help="Output language: tr or en")
    parser.add_argument("--include-image", action="store_true", help="Attach image bytes to the LLM prompt")
    parser.add_argument("--save-dir", default=str(DEFAULT_OUT_DIR), help="Directory to save JSON output")
    args = parser.parse_args()

    image_for_llm: Path | None = None
    if args.image_path:
        from app.vision import VehicleDamageAnalyzer

        img_path = Path(args.image_path)
        image_for_llm = img_path
        vision_output = VehicleDamageAnalyzer().analyze(img_path)
        stem = img_path.stem
    else:
        jp = Path(args.json_path)
        vision_output = json.loads(jp.read_text(encoding="utf-8"))
        stem = jp.stem
        candidate = PROJECT_ROOT / str(vision_output.get("gorsel", ""))
        if candidate.exists():
            image_for_llm = candidate

    payload = run_concise_report(
        vision_output=vision_output,
        model=args.model,
        image_path=image_for_llm,
        include_image=args.include_image,
        lang=args.lang,
    )

    print_summary_card(payload)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}_ozet.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
