"""Offline unit tests for Hybrid RAG chunking and deterministic retrieval."""

from __future__ import annotations

from app.rag import EksperRAG, KB_FILES, load_kb_chunks


def test_load_kb_chunks_loads_all_curated_markdown_files() -> None:
    chunks = load_kb_chunks()
    assert len(chunks) >= 20
    loaded_files = {c.source_file for c in chunks}
    assert loaded_files == set(KB_FILES)


def test_deterministic_rag_retrieves_damaged_part_without_leaking_others() -> None:
    # Run completely offline without calling OpenAI embeddings API
    rag = EksperRAG()
    rag.api_key = ""

    vision_output = {
        "gorsel": "bumper_test.jpg",
        "hasar_tespit_edildi": True,
        "hasarli_parca_sayisi": 1,
        "hasarli_parcalar": [
            {
                "parca": "Tampon",
                "parca_detay": "front-bumper",
                "oran_turu": "parca_yuzeyi",
                "toplam_hasar_orani_pct": 14.5,
                "genel_siddet": "Orta",
                "hasarlar": [
                    {
                        "hasar_turu": "Çatlak",
                        "hasar_turu_en": "crack",
                        "guven": 0.82,
                        "alan_orani_pct": 14.5,
                        "siddet": "Orta",
                    }
                ],
            }
        ],
        "belirsiz_tespitler": [],
    }

    retrieved = rag.retrieve(vision_output, top_k_semantic=3)
    assert len(retrieved) >= 3

    part_matrix_chunks = [
        c for c in retrieved if c.source_file == "03_parca_bazli_hasar_karar_matrisi.md"
    ]
    assert len(part_matrix_chunks) == 1
    assert "Tampon" in part_matrix_chunks[0].heading

    prompt = rag.build_user_prompt(vision_output, retrieved)
    assert "front-bumper" in prompt
    assert "03_parca_bazli_hasar_karar_matrisi.md" in prompt
