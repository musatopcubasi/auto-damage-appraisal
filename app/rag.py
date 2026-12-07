"""Local Hybrid RAG engine (Markdown chunking + OpenAI Embeddings + OpenAI Responses API)
for detailed vehicle insurance preliminary appraisal reports."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
KB_DIR = PROJECT_ROOT / "knowledge_base"
INDEX_CACHE_PATH = KB_DIR / ".rag_index.npz"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "runs" / "reports"

# Curated Turkish statutory knowledge-base Markdown files indexed by RAG (excluding SOURCES.md)
KB_FILES = [
    "01_mevzuat_ve_kasko_kurallari.md",
    "02_olcum_metodolojisi_ve_siddet_esikleri.md",
    "03_parca_bazli_hasar_karar_matrisi.md",
    "04_iscilik_ve_sure_tahmin_rehberi.md",
]

BODY_PANEL_PARTS = {"Tampon", "Kapı", "Çamurluk", "Kaput", "Bagaj", "Tavan", "Marşpiyel"}
TRIM_OPTICAL_PARTS = {"Ön Panjur", "Far / Stop", "Cam", "Ayna", "Tekerlek", "Plaka"}

SYSTEM_PROMPT = """Sen Türkiye sigorta ve otomotiv ekspertiz standartlarına hâkim bir Eksper Ön Değerlendirme Asistanısın.
Görevin, görüntü işleme (YOLO segmentasyon) çıktısı ile sana verilen RAG bilgi tabanı (CONTEXT) parçalarına dayanarak, insan sigorta eksperinin önüne koyulacak net, düzenli ve kaynaklı bir Türkçe **Eksper Ön Raporu** üretmektir.

ZORUNLU KURALLAR:
1. Yalnızca sana verilen CONTEXT belgelerindeki kurallara, madde numaralarına ve standartlara dayan. Belgede olmayan kanun maddesi, genelge numarası veya kural ASLA uydurma.
2. Kesin TL fiyat/maliyet tahmini, kesin araç rayiç değeri veya kesin "pert/sigorta öder" hükmü VERME.
3. Resmî/sözleşmesel fiziksel ölçüm limitleri (cm, mm, µm) ile 2D görüntü analizinin ürettiği piksel alan oranlarını (%) ASLA birbirine karıştırma. 2D yüzdeleri "görüntü analizi şiddet göstergesi" olarak an; kesin cm ölçümünün fiziki/servis muayenesine tabi olduğunu belirt.
4. `Bilinmeyen Parça` veya `belirsiz_tespitler` varsa bunları mutlaka "Fiziki / Geniş Açılı Fotoğraf Kontrolü Gereken Noktalar" altında belirt.
5. `Çamurluk` için `parca_detay` alanına bak: `fender` (cıvatalı ön çamurluk) ile `quarter-panel` (kaynaklı arka çamurluk / kesme-kaynak farkı) ayrımını doğru yap. Bir parçada birden fazla hasar birleşip `genel_siddet: Büyük` (>%20) oluşturduğunda veya cıvatalı ön çamurlukta göçük %15 ve üzerindeyse kalın macunla düzeltme yerine **Parça Değişimi + Boya** seçeneğini birincil ön öneri olarak belirt (fiziki kontrol teyidiyle).
6. Çoklu hasarlı parça varsa süreleri düz toplama; CONTEXT'teki paralel işçilik / örtüşme kuralına göre makul toplam iş günü aralığı ver.

ÇIKTI FORMATI (Markdown):
## 1. Genel Özet
## 2. Parça Bazlı Ön Değerlendirme ve Önerilen İşlemler
(Her parça için: Tespit Edilen Hasar, 2D Şiddet, Önerilen İşlem [PDR / Lokal Boya / Tam Boya / Plastik Kaynak / Parça Değişimi], Dayanak [belge/madde/AZT/Mini Onarım])
## 3. Tahmini İşçilik Saati ve Servis Teslim Süresi
(Fiili işçilik saati + kuruma/planlama dahil iş günü aralığı + süreyi uzatabilecek riskler)
## 4. Söküm Sonrası Gizli Hasar ve Fiziki Eksper Kontrol Listesi
## 5. Poliçe, Mevzuat ve Kapsam Sınırları Notu
"""


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    heading: str
    content: str

    @property
    def full_text(self) -> str:
        return f"[{self.source_file} | {self.heading}]\n{self.content}"


def load_kb_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """Split the 4 curated Markdown guides by `## ` section headings into clean chunks."""
    chunks: list[Chunk] = []
    for fname in KB_FILES:
        fpath = kb_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Knowledge base file not found: {fpath}")
        text = fpath.read_text(encoding="utf-8")
        # Split on level-2 markdown headings (`## `)
        parts = re.split(r"(?m)^##\s+", text)
        for idx, section in enumerate(parts[1:], start=1):
            lines = section.strip().splitlines()
            if not lines:
                continue
            heading = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{fpath.stem}::s{idx:02d}",
                    source_file=fname,
                    heading=heading,
                    content=body,
                )
            )
    return chunks


def compute_kb_hash(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for ch in chunks:
        h.update(ch.full_text.encode("utf-8"))
    return h.hexdigest()


def tokenize_tr(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ]+", " ", text.lower())
    return {tok for tok in cleaned.split() if len(tok) >= 2}


def build_query_from_vision(vision_output: dict[str, Any]) -> str:
    """Build a Turkish retrieval query from structured vision JSON output."""
    parts_desc: list[str] = []
    for item in vision_output.get("hasarli_parcalar", []):
        p_name = item.get("parca", "")
        p_detail = item.get("parca_detay") or ""
        siddet = item.get("genel_siddet", "")
        dmg_names = ", ".join(h.get("hasar_turu", "") for h in item.get("hasarlar", []))
        parts_desc.append(f"{p_name} ({p_detail}): {dmg_names} [{siddet}]")
    if not parts_desc:
        return "Hasarsız araç kontrolü kasko genel şartları"
    return (
        "Araç hasar ön değerlendirmesi, onarım değişim kararı, kasko mevzuat ve işçilik süresi: "
        + " ; ".join(parts_desc)
    )


class EksperRAG:
    """Hybrid RAG retriever and OpenAI Responses API appraisal report generator."""

    def __init__(
        self,
        kb_dir: Path = KB_DIR,
        index_path: Path = INDEX_CACHE_PATH,
        model: str | None = None,
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.kb_dir = Path(kb_dir)
        self.index_path = Path(index_path)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-6-luna")
        self.embedding_model = embedding_model
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()

        self.chunks = load_kb_chunks(self.kb_dir)
        self.kb_hash = compute_kb_hash(self.chunks)
        self._client = None
        self._embeddings: np.ndarray | None = None

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY bulunamadı. Proje kökünde .env dosyasına OPENAI_API_KEY ekleyin "
                    "veya sadece RAG context'ini görmek için --dry-run kullanın."
                )
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def _ensure_embeddings(self) -> np.ndarray | None:
        """Load cached OpenAI embeddings from disk (.rag_index.npz) or compute and cache them once."""
        if self._embeddings is not None:
            return self._embeddings

        if self.index_path.exists():
            data = np.load(self.index_path, allow_pickle=False)
            cached_hash = str(data["kb_hash"].item()) if "kb_hash" in data else ""
            if cached_hash == self.kb_hash and len(data["embeddings"]) == len(self.chunks):
                self._embeddings = data["embeddings"].astype(np.float32)
                return self._embeddings

        if not self.has_api_key:
            return None

        client = self._get_client()
        texts = [ch.full_text for ch in self.chunks]
        resp = client.embeddings.create(model=self.embedding_model, input=texts)
        vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
        # L2-normalize vectors so cosine similarity reduces to a dot product
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs / norms

        np.savez_compressed(
            self.index_path,
            kb_hash=np.array(self.kb_hash),
            embeddings=vecs,
        )
        self._embeddings = vecs
        return self._embeddings

    def retrieve(self, vision_output: dict[str, Any], top_k_semantic: int = 4) -> list[Chunk]:
        """Hybrid RAG retrieval: deterministic part/methodology matching + semantic vector search."""
        selected_ids: list[str] = []
        chunk_by_id = {ch.chunk_id: ch for ch in self.chunks}

        def add_chunk(ch: Chunk) -> None:
            if ch.chunk_id not in selected_ids:
                selected_ids.append(ch.chunk_id)

        damaged_parts = {item.get("parca", "") for item in vision_output.get("hasarli_parcalar", [])}
        damaged_en = {
            h.get("hasar_turu_en", "")
            for item in vision_output.get("hasarli_parcalar", [])
            for h in item.get("hasarlar", [])
        }

        # 1) Mandatory methodology boundary (official cm limits vs 2D pixel-area proxy %)
        for ch in self.chunks:
            if ch.source_file == "02_olcum_metodolojisi_ve_siddet_esikleri.md" and "Proxy Farkı" in ch.heading:
                add_chunk(ch)

        # 2) Deterministically include exact part-matrix rules from file 03 for each damaged part group
        for ch in self.chunks:
            if ch.source_file != "03_parca_bazli_hasar_karar_matrisi.md":
                continue
            part_prefix = ch.heading.split("(")[0].strip()
            if part_prefix in damaged_parts:
                add_chunk(ch)

        # 3) Include relevant labor & turnaround duration tables
        needs_body_labor = bool(damaged_parts & BODY_PANEL_PARTS) or ("Bilinmeyen Parça" in damaged_parts)
        needs_trim_labor = bool(damaged_parts & TRIM_OPTICAL_PARTS)
        for ch in self.chunks:
            if ch.source_file != "04_iscilik_ve_sure_tahmin_rehberi.md":
                continue
            if needs_body_labor and "Kaporta ve Boya İşlemleri Süre Tablosu" in ch.heading:
                add_chunk(ch)
            if needs_trim_labor and "Trim, Optik, Cam ve Yürüyen Aksam" in ch.heading:
                add_chunk(ch)
            if len(vision_output.get("hasarli_parcalar", [])) >= 2 and "Çoklu Parça" in ch.heading:
                add_chunk(ch)

        # 4) Deterministically include TSB A.4.15 clause when tire damage is present
        if "tire flat" in damaged_en or "Tekerlek" in damaged_parts:
            for ch in self.chunks:
                if "A.4.15" in ch.heading:
                    add_chunk(ch)

        # 5) Semantic vector search (OpenAI cosine embeddings if key exists, else local keyword overlap)
        query = build_query_from_vision(vision_output)
        embeddings = self._ensure_embeddings() if self.has_api_key else None
        if embeddings is not None:
            client = self._get_client()
            q_resp = client.embeddings.create(model=self.embedding_model, input=[query])
            q_vec = np.array(q_resp.data[0].embedding, dtype=np.float32)
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)
            scores = embeddings @ q_vec
            ranked_indices = np.argsort(scores)[::-1]
        else:
            q_tokens = tokenize_tr(query)
            scored = []
            for i, ch in enumerate(self.chunks):
                ch_tokens = tokenize_tr(ch.full_text)
                overlap = len(q_tokens & ch_tokens) / (len(q_tokens) + 1e-6)
                scored.append((overlap, i))
            scored.sort(reverse=True)
            ranked_indices = [i for _, i in scored]

        added_semantic = 0
        for idx in ranked_indices:
            ch = self.chunks[int(idx)]
            # Damaged parts from file 03 were already added in Step 2; skip 03 here to avoid irrelevant parts
            if ch.source_file == "03_parca_bazli_hasar_karar_matrisi.md":
                continue
            if ch.chunk_id not in selected_ids:
                add_chunk(ch)
                added_semantic += 1
                if added_semantic >= top_k_semantic:
                    break

        return [chunk_by_id[cid] for cid in selected_ids]

    def build_user_prompt(self, vision_output: dict[str, Any], retrieved_chunks: list[Chunk]) -> str:
        context_block = "\n\n---\n\n".join(ch.full_text for ch in retrieved_chunks)
        compact_vision = {
            "gorsel": vision_output.get("gorsel"),
            "hasar_tespit_edildi": vision_output.get("hasar_tespit_edildi"),
            "hasarli_parca_sayisi": vision_output.get("hasarli_parca_sayisi"),
            "tespit_edilen_tum_parcalar": vision_output.get("tespit_edilen_tum_parcalar"),
            "hasarli_parcalar": vision_output.get("hasarli_parcalar"),
            "belirsiz_tespitler": vision_output.get("belirsiz_tespitler", []),
        }
        vision_json = json.dumps(compact_vision, ensure_ascii=False, indent=2)
        return (
            "### RAG BİLGİ TABANI (CONTEXT)\n"
            f"{context_block}\n\n"
            "### GÖRÜNTÜ ANALİZİ ÇIKTISI (YOLO JSON)\n"
            f"```json\n{vision_json}\n```\n\n"
            "Yukarıdaki CONTEXT kurallarına sadık kalarak bu araç için Eksper Ön Raporu oluştur."
        )

    def generate_report(
        self,
        vision_output: dict[str, Any],
        image_path: str | Path | None = None,
        include_image: bool = False,
        top_k_semantic: int = 4,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        retrieved = self.retrieve(vision_output, top_k_semantic=top_k_semantic)
        user_prompt = self.build_user_prompt(vision_output, retrieved)

        result: dict[str, Any] = {
            "model": self.model,
            "retrieval_mode": "hybrid_openai_embeddings" if (self._embeddings is not None) else "hybrid_local_keyword",
            "retrieved_chunks": [
                {"chunk_id": ch.chunk_id, "source": ch.source_file, "heading": ch.heading}
                for ch in retrieved
            ],
            "report_markdown": None,
        }

        if dry_run or not self.has_api_key:
            result["dry_run"] = True
            result["note"] = (
                "Dry-run modu veya OPENAI_API_KEY tanımlı değil; LLM çağrısı yapılmadı, "
                "RAG context parçaları başarıyla seçildi."
            )
            result["prompt_preview_chars"] = len(user_prompt)
            return result

        client = self._get_client()
        if include_image and image_path is not None and Path(image_path).exists():
            img_bytes = Path(image_path).read_bytes()
            b64 = base64.b64encode(img_bytes).decode("ascii")
            ext = Path(image_path).suffix.lower().lstrip(".") or "jpeg"
            mime = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
            user_content: Any = [
                {"type": "input_text", "text": user_prompt},
                {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"},
            ]
        else:
            user_content = user_prompt

        response = client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=[{"role": "user", "content": user_content}],
        )
        result["dry_run"] = False
        result["report_markdown"] = response.output_text
        return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Local Hybrid RAG + OpenAI Detailed Appraisal Report CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", dest="json_path", help="Pre-computed vision.py JSON file")
    group.add_argument("--image", dest="image_path", help="Input image path (runs vision.py then RAG)")
    parser.add_argument("--model", default=None, help="OpenAI model name (default: .env or gpt-6-luna)")
    parser.add_argument("--include-image", action="store_true", help="Attach image bytes to multimodal LLM")
    parser.add_argument("--dry-run", action="store_true", help="Test RAG retrieval without calling OpenAI LLM")
    parser.add_argument("--save-dir", default=str(DEFAULT_REPORTS_DIR), help="Directory to save reports")
    args = parser.parse_args()

    image_for_llm: Path | None = None
    if args.image_path:
        from app.vision import VehicleDamageAnalyzer

        img_path = Path(args.image_path)
        image_for_llm = img_path
        analyzer = VehicleDamageAnalyzer()
        vision_output = analyzer.analyze(img_path)
        stem = img_path.stem
    else:
        jp = Path(args.json_path)
        vision_output = json.loads(jp.read_text(encoding="utf-8"))
        stem = jp.stem
        candidate_img = PROJECT_ROOT / str(vision_output.get("gorsel", ""))
        if candidate_img.exists():
            image_for_llm = candidate_img

    rag = EksperRAG(model=args.model)
    out = rag.generate_report(
        vision_output=vision_output,
        image_path=image_for_llm,
        include_image=args.include_image,
        dry_run=args.dry_run,
    )

    print(f"\n=== RAG Retrieval ({out['retrieval_mode']}) ===")
    for item in out["retrieved_chunks"]:
        print(f"  - [{item['source']}] {item['heading']}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if out.get("report_markdown"):
        print("\n=== EKSPER ÖN RAPORU ===\n")
        print(out["report_markdown"])
        md_path = save_dir / f"{stem}_rapor.md"
        md_path.write_text(out["report_markdown"], encoding="utf-8")
        print(f"\nRapor kaydedildi: {md_path}")
    else:
        print(f"\nNot: {out.get('note')} (prompt uzunluğu: {out.get('prompt_preview_chars')} karakter)")

    meta_path = save_dir / f"{stem}_rag_result.json"
    meta_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RAG çıktısı kaydedildi: {meta_path}")


if __name__ == "__main__":
    main()
