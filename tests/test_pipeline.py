"""Testes automatizados do Assistente RAG Auditável (corpus sintético, zero acesso externo).

Valida:
1. Portabilidade estrita (nenhum caminho absoluto C:\\Users ou segredo hardcoded em src/);
2. Ingestão e chunking com overlap e preservação completa de metadados auditáveis;
3. Busca híbrida (BM25 + Vetorial + RRF + Reranker) e filtragem por metadados;
4. Citações obrigatórias no formato [Fonte: CODIGO | DATA | Chunk N] e métricas de grounding;
5. Guardrail de abstenção contra alucinação para perguntas fora do escopo;
6. Métricas de ranking (Hit@K, MRR, NDCG) e importação segura do app Streamlit (src/app.py).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.config import PROJECT_ROOT
from src.evaluate import compute_ranking_metrics
from src.generator import ABSTENTION_MESSAGE, generate_grounded_answer
from src.ingest_chunk import build_document_record, chunk_documents
from src.retriever import (
    HybridRAGRetriever,
    LexicalOverlapReranker,
    TfidfDenseEmbedder,
    format_citation_tag,
)


def _make_synthetic_docs() -> list[dict]:
    raw_items = [
        {
            "doc_id": "1001",
            "codigo_proposicao": "PLP 68/2024",
            "sigla_tipo": "PLP",
            "numero": 68,
            "ano": 2024,
            "data_apresentacao": "2024-04-25",
            "ementa": (
                "Institui o Imposto sobre Bens e Serviços (IBS), a Contribuição Social sobre "
                "Bens e Serviços (CBS) e o Imposto Seletivo (IS), regulamentando a reforma tributária."
            ),
            "ementa_detalhada": (
                "Define alíquotas de referência, cesta básica nacional com alíquota zero e cashback "
                "tributário para famílias de baixa renda inscritas no CadÚnico."
            ),
            "keywords": "Reforma tributária, IBS, CBS, cesta básica, cashback",
            "temas": ["Finanças Públicas e Orçamento", "Economia"],
            "autores": ["Poder Executivo (Órgão do Poder Executivo)"],
            "orgao_atual": "PLEN",
            "situacao": "Aguardando Sanção",
            "regime": "Urgência constitucional",
            "despacho_atual": "Encaminhado ao Plenário para votação em turno único.",
            "url_oficial": "https://www.camara.leg.br/proposicoesWeb/fichadetramitacao?idProposicao=1001",
            "tramitacoes": [
                {
                    "data": "2024-07-10",
                    "orgao": "PLEN",
                    "descricao": "Aprovação em Plenário",
                    "despacho": "Aprovado o substitutivo do relator com destaque para cesta básica.",
                }
            ],
        },
        {
            "doc_id": "1002",
            "codigo_proposicao": "PL 2338/2023",
            "sigla_tipo": "PL",
            "numero": 2338,
            "ano": 2023,
            "data_apresentacao": "2023-05-03",
            "ementa": (
                "Dispõe sobre o marco legal do uso, desenvolvimento e governança de sistemas "
                "de Inteligência Artificial (IA) no Brasil com classificação por níveis de risco."
            ),
            "ementa_detalhada": (
                "Estabelece direitos de explicabilidade, auditoria algorítmica para sistemas de "
                "alto risco, supervisão humana e proteção de direitos autorais."
            ),
            "keywords": "Inteligência Artificial, alto risco, auditoria algorítmica, transparência",
            "temas": ["Ciência, Tecnologia e Inovação", "Direito Digital"],
            "autores": ["Senado Federal (Órgão do Poder Legislativo)"],
            "orgao_atual": "CCTI",
            "situacao": "Em Tramitação na Comissão",
            "regime": "Prioridade",
            "despacho_atual": "Distribuído à Comissão de Ciência, Tecnologia e Inovação.",
            "url_oficial": "https://www.camara.leg.br/proposicoesWeb/fichadetramitacao?idProposicao=1002",
            "tramitacoes": [],
        },
        {
            "doc_id": "1003",
            "codigo_proposicao": "PEC 45/2025",
            "sigla_tipo": "PEC",
            "numero": 45,
            "ano": 2025,
            "data_apresentacao": "2025-02-14",
            "ementa": (
                "Altera a Constituição Federal para instituir piso salarial nacional e plano "
                "de carreira integrado para profissionais da atenção primária no SUS."
            ),
            "ementa_detalhada": (
                "Prevê cofinanciamento obrigatório entre União, Estados e Municípios para "
                "unidades básicas de saúde em regiões remotas."
            ),
            "keywords": "SUS, saúde pública, atenção primária, piso salarial",
            "temas": ["Saúde"],
            "autores": ["Comissão Especial de Saúde (Comissão)"],
            "orgao_atual": "CCJC",
            "situacao": "Aguardando Parecer na CCJC",
            "regime": "Especial",
            "despacho_atual": "À CCJC para análise de admissibilidade constitucional.",
            "url_oficial": "https://www.camara.leg.br/proposicoesWeb/fichadetramitacao?idProposicao=1003",
            "tramitacoes": [],
        },
    ]
    return [build_document_record(r) for r in raw_items]


def test_portability_no_hardcoded_local_paths_or_secrets() -> None:
    """Garante zero caminhos absolutos locais e zero credenciais hardcoded em src/."""
    src_dir = PROJECT_ROOT / "src"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 6
    forbidden = ("C:\\Users", "C:/Users", "/Users/", "gsk_", "sk-or-", "AIza")
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Padrão proibido '{token}' encontrado em {py_file.name}"


def test_chunking_preserves_auditable_metadata_and_overlap() -> None:
    """Valida metadados obrigatórios, cabeçalho contextual e parâmetros de overlap."""
    docs = _make_synthetic_docs()
    chunks = chunk_documents(docs, chunk_size=260, chunk_overlap=50)
    assert len(chunks) >= len(docs) * 2
    for ch in chunks:
        assert ch["codigo_proposicao"] in ch["texto"]
        assert ch["url_oficial"].startswith("https://")
        assert ch["chunk_index"] >= 1
        assert ch["total_chunks"] >= ch["chunk_index"]
        tag = format_citation_tag(ch)
        assert tag.startswith("[Fonte: ") and f"Chunk {ch['chunk_index']}]" in tag

    with pytest.raises(ValueError):
        chunk_documents(docs, chunk_size=80, chunk_overlap=20)
    with pytest.raises(ValueError):
        chunk_documents(docs, chunk_size=300, chunk_overlap=300)


def test_hybrid_retriever_all_modes_and_metadata_filters() -> None:
    """Valida os 4 modos (bm25, vector, hybrid_rrf, hybrid_rerank) e filtros de metadados."""
    docs = _make_synthetic_docs()
    chunks = chunk_documents(docs, chunk_size=350, chunk_overlap=70)
    retriever = HybridRAGRetriever(
        chunks,
        embedder=TfidfDenseEmbedder(max_features=256),
        reranker=LexicalOverlapReranker(),
        index_dir=None,
    )

    query = "O que prevê o PLP 68/2024 sobre IBS, CBS e cashback na cesta básica?"
    for mode in ("bm25", "vector", "hybrid_rrf", "hybrid_rerank"):
        hits = retriever.search(query, top_k=3, mode=mode)
        assert len(hits) >= 1
        assert hits[0].chunk["codigo_proposicao"] == "PLP 68/2024"

    # Filtro por tipo legislativo PEC deve retornar apenas PEC
    pec_hits = retriever.search("saúde pública e SUS", top_k=3, mode="hybrid_rerank", filters={"sigla_tipo": ["PEC"]})
    assert len(pec_hits) >= 1
    assert all(h.chunk["sigla_tipo"] == "PEC" for h in pec_hits)


def test_grounded_citations_and_out_of_scope_guardrail() -> None:
    """Valida citações obrigatórias em pergunta válida e abstenção em pergunta fora do escopo."""
    docs = _make_synthetic_docs()
    chunks = chunk_documents(docs, chunk_size=350, chunk_overlap=70)
    retriever = HybridRAGRetriever(
        chunks,
        embedder=TfidfDenseEmbedder(max_features=256),
        reranker=LexicalOverlapReranker(),
        index_dir=None,
    )

    # 1. Pergunta in-scope deve responder com citações válidas e alto grounding
    q_in = "Quais regras de auditoria algorítmica estão no PL 2338/2023 sobre Inteligência Artificial?"
    hits_in = retriever.search(q_in, top_k=3, mode="hybrid_rerank")
    res_in = generate_grounded_answer(q_in, hits_in, min_rerank_score=0.35, min_vector_score=0.15, use_llm=False)

    assert res_in.abstained is False
    assert res_in.mode == "extractive_offline"
    assert "[Fonte: PL 2338/2023" in res_in.answer
    assert res_in.grounding["citation_precision"] == 1.0
    assert res_in.grounding["groundedness"] >= 0.70

    # 2. Pergunta fora do escopo deve acionar o guardrail de abstenção
    q_oos = "Qual é a receita tradicional de bolo de cenoura com cobertura de chocolate?"
    hits_oos = retriever.search(q_oos, top_k=3, mode="hybrid_rerank")
    res_oos = generate_grounded_answer(q_oos, hits_oos, min_rerank_score=0.35, min_vector_score=0.25, use_llm=False)

    assert res_oos.abstained is True
    assert res_oos.answer == ABSTENTION_MESSAGE


def test_ranking_metrics_and_streamlit_app_import() -> None:
    """Valida cálculo exato de Hit@K/MRR/NDCG e importação limpa do src/app.py."""
    m = compute_ranking_metrics(["999", "1001", "1002"], relevant_doc_ids={"1001"}, k=5)
    assert m["hit_at_1"] == 0.0
    assert m["hit_at_3"] == 1.0
    assert m["hit_at_5"] == 1.0
    assert m["mrr_at_5"] == pytest.approx(0.5)
    assert 0.60 < m["ndcg_at_5"] < 0.65

    app_mod = importlib.import_module("src.app")
    assert hasattr(app_mod, "render_app")
    assert hasattr(app_mod, "load_rag_engine")
