"""Aplicação interativa Streamlit (Deploy #1) — Assistente RAG Auditável.

Pronta para deploy gratuito no Streamlit Community Cloud ou Hugging Face Spaces:
- Reconstrói e cacheia automaticamente o índice híbrido (BM25 + FAISS + Reranker)
  via ``@st.cache_resource`` a partir do corpus leve versionado em ``data/processed/``;
- Exibe resposta com citações obrigatórias expansíveis, URL oficial da Câmara,
  scores de BM25 / Vetorial / RRF / Cross-Encoder e status do guardrail contra alucinação;
- Suporta modo extrativo auditável 100% offline (sem chave) e modo LLM em nuvem via ``.env``.

Uso local:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CORPUS_CHUNKS_JSONL,
    CORPUS_DOCS_JSONL,
    DEFAULT_MIN_RERANK_SCORE,
    DEFAULT_TOP_K,
    EVAL_RESULTS_JSON,
    FIGURES_DIR,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
)
from src.generator import generate_grounded_answer
from src.ingest_chunk import load_or_build_chunks
from src.retriever import (
    CrossEncoderReranker,
    HybridRAGRetriever,
    SentenceTransformerEmbedder,
)

SAMPLE_QUERIES: list[tuple[str, str]] = [
    ("Consulta Lexical (Código)", "Qual é o objeto principal e a situação atual da proposição PL 1051/2026?"),
    ("Consulta Semântica (Finanças)", "Quais propostas tratam de regras tributárias, orçamento público ou despesas fiscais?"),
    ("Consulta Semântica (Segurança)", "Existe alguma proposta legislativa relacionada à segurança pública ou policiamento?"),
    ("Teste de Guardrail (Fora do Escopo)", "Qual é a receita tradicional de bolo de cenoura com cobertura de chocolate?"),
]


@st.cache_resource(show_spinner="Carregando corpus oficial e construindo índice híbrido (BM25 + FAISS + Reranker)...")
def load_rag_engine() -> tuple[list[dict[str, Any]], list[dict[str, Any]], HybridRAGRetriever]:
    """Carrega o corpus leve e inicializa o retriever híbrido uma única vez em memória."""
    docs, chunks = load_or_build_chunks(CORPUS_DOCS_JSONL, CORPUS_CHUNKS_JSONL)
    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    retriever = HybridRAGRetriever(chunks, embedder=embedder, reranker=reranker)
    return docs, chunks, retriever


def load_eval_metrics() -> dict[str, Any] | None:
    """Lê o relatório consolidado de avaliação estilo RAGAS, se disponível."""
    if not EVAL_RESULTS_JSON.exists():
        return None
    try:
        return json.loads(EVAL_RESULTS_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None


def render_app() -> None:
    """Renderiza a interface principal do Assistente RAG Auditável."""
    st.set_page_config(
        page_title="Assistente RAG Auditável — Câmara dos Deputados",
        page_icon="⚖️",
        layout="wide",
    )

    st.title("⚖️ Assistente RAG Auditável — Inteligência Legislativa")
    st.caption(
        "Busca Híbrida (**BM25 + FAISS Vetorial + RRF**) + **Cross-Encoder Reranker** + "
        "**Citações Obrigatórias** + **Guardrail contra Alucinação** sobre dados oficiais da Câmara dos Deputados."
    )

    docs, chunks, retriever = load_rag_engine()

    # -----------------------------------------------------------------------
    # Barra lateral: filtros, parâmetros do RAG e configuração de modo LLM
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("Configurações do Pipeline RAG")

        all_tipos = sorted({d["sigla_tipo"] for d in docs})
        sel_tipos = st.multiselect(
            "Tipos Legislativos",
            options=all_tipos,
            default=all_tipos,
            help="Filtra a recuperação antes do ranqueamento.",
        )

        all_temas = sorted({t for d in docs for t in (d.get("temas") or [])})
        sel_tema = st.selectbox("Tema Oficial", options=["Todos"] + all_temas, index=0)

        all_anos = sorted({int(d["ano"]) for d in docs if int(d.get("ano", 0)) > 0})
        ano_min_def = min(all_anos) if all_anos else 2023
        ano_max_def = max(all_anos) if all_anos else 2026
        if ano_min_def < ano_max_def:
            ano_range = st.slider("Ano da Proposição", min_value=ano_min_def, max_value=ano_max_def, value=(ano_min_def, ano_max_def))
        else:
            ano_range = (ano_min_def, ano_max_def)

        st.divider()
        retrieval_mode = st.selectbox(
            "Modo de Retrieval",
            options=["hybrid_rerank", "hybrid_rrf", "vector", "bm25"],
            index=0,
            format_func=lambda m: {
                "hybrid_rerank": "Híbrido (RRF) + Cross-Encoder Reranker ★",
                "hybrid_rrf": "Híbrido (BM25 + Vetorial via RRF)",
                "vector": "Vetorial Isolado (FAISS)",
                "bm25": "Lexical Isolado (BM25)",
            }[m],
        )
        top_k = st.slider("Top-K Evidências", min_value=2, max_value=8, value=DEFAULT_TOP_K)
        min_rerank = st.slider(
            "Limiar do Guardrail (Reranker)",
            min_value=0.10,
            max_value=0.80,
            value=float(DEFAULT_MIN_RERANK_SCORE),
            step=0.05,
            help="Abaixo deste score, o assistente recusa responder para evitar alucinações.",
        )

        st.divider()
        st.subheader("Modo de Geração")
        env_has_key = bool(LLM_API_KEY or os.getenv("LLM_API_KEY", "").strip())
        user_api_key = st.text_input(
            f"API Key opcional ({LLM_PROVIDER.upper()})",
            value="",
            type="password",
            help="Deixe em branco para rodar 100% offline no modo extrativo auditável.",
        )
        use_llm = st.toggle(
            "Ativar síntese via LLM em nuvem",
            value=env_has_key,
            disabled=not (env_has_key or bool(user_api_key.strip())),
        )
        if env_has_key or user_api_key.strip():
            st.success(f"Modo Online disponível ({LLM_MODEL})")
        else:
            st.info("Modo Demo Offline ativo (Extrativo Auditável — zero custo de API).")

        st.divider()
        st.caption(f"Corpus indexado: **{len(docs)} proposições** | **{len(chunks)} chunks**")

    # -----------------------------------------------------------------------
    # Abas principais: Consulta Interativa + Painel de Avaliação RAGAS-style
    # -----------------------------------------------------------------------
    tab_chat, tab_eval = st.tabs(["🔎 Consulta Auditável", "📊 Avaliação Comparativa (RAGAS-style)"])

    with tab_chat:
        st.markdown("#### Exemplos rápidos (incluindo teste de proteção contra alucinação)")
        btn_cols = st.columns(len(SAMPLE_QUERIES))
        if "rag_query_input" not in st.session_state:
            st.session_state["rag_query_input"] = SAMPLE_QUERIES[0][1]

        for col, (lbl, sample_q) in zip(btn_cols, SAMPLE_QUERIES):
            if col.button(lbl, use_container_width=True):
                st.session_state["rag_query_input"] = sample_q

        query = st.text_input(
            "Faça sua pergunta sobre proposições legislativas da Câmara dos Deputados:",
            key="rag_query_input",
            placeholder="Ex.: O que propõe o PL 1051/2026 ou quais projetos tratam de segurança pública?",
        )

        if st.button("Consultar com Auditoria de Fontes", type="primary") or query:
            if not query.strip():
                st.warning("Digite uma pergunta para consultar o corpus.")
            else:
                filters = {
                    "sigla_tipo": sel_tipos,
                    "tema": sel_tema,
                    "ano_min": ano_range[0],
                    "ano_max": ano_range[1],
                }
                hits = retriever.search(query, top_k=top_k, mode=retrieval_mode, filters=filters)
                eff_key = user_api_key.strip() if user_api_key.strip() else LLM_API_KEY
                result = generate_grounded_answer(
                    query=query,
                    retrieved=hits,
                    min_rerank_score=min_rerank,
                    use_llm=use_llm,
                    api_key=eff_key,
                    base_url=LLM_BASE_URL,
                    model=LLM_MODEL,
                )

                # Cartões de auditoria da resposta
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Status Guardrail", "🛡️ Abstenção" if result.abstained else "✅ Respondido")
                m2.metric("Score Máximo", f"{result.top_score:.3f}")
                m3.metric("Precisão Citações", f"{result.grounding['citation_precision'] * 100:.0f}%")
                m4.metric("Fidelidade (Grounding)", f"{result.grounding['groundedness'] * 100:.0f}%")

                st.markdown("### Resposta Auditável")
                if result.abstained:
                    st.warning(result.answer)
                    st.caption(f"Motivo técnico do guardrail: {result.abstention_reason}")
                else:
                    st.markdown(result.answer)
                    st.caption(
                        f"Modo de geração: `{result.mode}` | "
                        f"Citações válidas: `{result.grounding['valid_citation_count']}/{result.grounding['citation_count']}`"
                    )

                st.markdown("### Evidências Recuperadas e Rastreabilidade por Trecho")
                if not result.citations:
                    st.info("Nenhum trecho encontrado com os filtros selecionados.")
                else:
                    for idx, cit in enumerate(result.citations, start=1):
                        header_lbl = (
                            f"#{idx} {cit['citation']} — {cit['secao']} | "
                            f"Rerank: {cit['rerank_score']:.3f} | Vec: {cit['vector_score']:.3f} | BM25: {cit['bm25_score']:.2f}"
                        )
                        with st.expander(header_lbl, expanded=(idx <= 2 and not result.abstained)):
                            st.write(cit["texto_puro"])
                            st.markdown(
                                f"**Temas:** {', '.join(cit['temas'])}  |  "
                                f"**Ficha Oficial:** [Abrir na Câmara dos Deputados]({cit['url_oficial']})"
                            )

    with tab_eval:
        st.markdown("### Resultados da Avaliação Quantitativa (45 perguntas curadas)")
        eval_data = load_eval_metrics()
        if not eval_data:
            st.info("Execute `python -m src.evaluate` para gerar `reports/rag_eval_metrics.json`.")
        else:
            overall_df = pd.DataFrame(eval_data["retrieval_benchmark"]["overall"])
            st.markdown("#### 1. Comparativo de Retrievers (BM25 vs Vetorial vs Híbrido RRF vs Híbrido + Reranker)")
            st.dataframe(overall_df, use_container_width=True, hide_index=True)

            guard = eval_data["guardrail_and_grounding"]["active_summary"]
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Recusa Correta (Fora Escopo)", f"{guard['oos_abstention_rate'] * 100:.1f}%")
            g2.metric("Falsa Recusa (In-Scope)", f"{guard['false_refusal_rate'] * 100:.1f}%")
            g3.metric("Citation Precision", f"{guard['citation_precision'] * 100:.1f}%")
            g4.metric("Groundedness Médio", f"{guard['groundedness'] * 100:.1f}%")

            fig_cols = st.columns(2)
            fig4 = FIGURES_DIR / "04_eval_comparativo_retrievers.png"
            fig6 = FIGURES_DIR / "06_eval_guardrail_calibracao.png"
            if fig4.exists():
                fig_cols[0].image(str(fig4), caption="Comparativo de Retrievers (Hit@K, MRR, NDCG)", use_container_width=True)
            if fig6.exists():
                fig_cols[1].image(str(fig6), caption="Calibração do Guardrail contra Alucinação", use_container_width=True)


if __name__ == "__main__":
    render_app()
