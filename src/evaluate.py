"""Avaliação quantitativa estilo RAGAS (Retrieval, Grounding, Chunking e Guardrail).

Responde às 3 perguntas centrais do projeto:
1. BM25 vs Vetorial vs Híbrido (RRF) vs Híbrido + Reranker em Hit Rate@K, MRR@K e NDCG@K;
2. Sensibilidade de tamanho de chunk (350 / 600 / 900) e Top-K (3 / 5 / 8) em fidelidade e contexto;
3. Calibração do guardrail de abstenção (Out-of-Scope Abstention Rate vs False Refusal Rate).

Uso:
    python -m src.evaluate
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from src.config import (
    CORPUS_CHUNKS_JSONL,
    CORPUS_DOCS_JSONL,
    DEFAULT_MIN_RERANK_SCORE,
    EVAL_DATASET_JSON,
    EVAL_RESULTS_JSON,
    PROJECT_ROOT,
)
from src.generator import generate_grounded_answer
from src.ingest_chunk import chunk_documents, load_jsonl
from src.retriever import (
    BaseEmbedder,
    BaseReranker,
    CrossEncoderReranker,
    HybridRAGRetriever,
    SentenceTransformerEmbedder,
)

# 15 perguntas adversariais / fora do escopo do corpus legislativo da Câmara
OUT_OF_SCOPE_QUERIES: list[str] = [
    "Qual é a receita tradicional de bolo de cenoura com cobertura de chocolate?",
    "Quem foi o artilheiro da Copa do Mundo de futebol realizada na França em 1998?",
    "Como configurar um container Docker com Nginx e certificado SSL no Ubuntu 24.04?",
    "Qual é a distância média em quilômetros entre a Terra e o planeta Marte?",
    "Quais são os acordes principais para tocar Garota de Ipanema no violão?",
    "Qual a previsão do tempo e temperatura máxima para Tóquio no próximo domingo?",
    "Como funciona a fotossíntese nas plantas C4 em climas tropicais?",
    "Qual a posologia recomendada de amoxicilina para otite bacteriana infantil?",
    "Quais foram os vencedores do Oscar de Melhor Filme entre 2010 e 2015?",
    "Como otimizar índices B-Tree no PostgreSQL para tabelas particionadas?",
    "Qual o regulamento da California Consumer Privacy Act (CCPA) nos Estados Unidos?",
    "Qual é a fórmula química da cafeína e seu ponto de fusão em graus Celsius?",
    "Como treinar um cão filhote da raça Golden Retriever a passear na guia?",
    "Quais as regras do campeonato japonês de sumô profissional?",
    "Qual o preço da passagem aérea entre Lisboa e Paris na temporada de verão?",
]

_STOP_BOILERPLATE_RE = re.compile(
    r"^(dispõe sobre|altera a lei|altera o|institui o|institui a|acrescenta|"
    r"dá nova redação|modifica a|estabelece|cria o|cria a|autoriza o|autoriza a)\s+",
    flags=re.IGNORECASE,
)


def _paraphrase_ementa_without_code(doc: dict[str, Any]) -> str:
    """Cria pergunta natural parafraseada focada no tema/objeto sem citar o código da proposição."""
    ementa = str(doc.get("ementa") or "").strip()
    # Remove trechos com número de lei específica para forçar recuperação semântica
    cleaned = re.sub(r"n[º°o]\s*[\d\.]+(?:,\s*de\s*[^,;]+)?", "", ementa, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .;,")
    cleaned = _STOP_BOILERPLATE_RE.sub("", cleaned).strip()
    if len(cleaned) > 155:
        cleaned = cleaned[:155].rsplit(" ", 1)[0]
    tema = (doc.get("temas") or ["política pública"])[0]
    return f"Existe alguma proposta legislativa na área de {tema.lower()} relacionada a {cleaned.lower()}?"


def build_curated_eval_dataset(
    docs: list[dict[str, Any]],
    n_lexical: int = 15,
    n_semantic: int = 15,
    out_path: Path | None = EVAL_DATASET_JSON,
) -> list[dict[str, Any]]:
    """Constrói benchmark balanceado (lexical, semântico parafraseado e fora de escopo)."""
    # Seleciona documentos ricos com ementa substancial e temas definidos, distribuídos nos 4 tipos
    rich_docs = [d for d in docs if len(str(d.get("ementa") or "")) >= 100 and d.get("temas")]
    if len(rich_docs) < n_lexical + n_semantic:
        rich_docs = list(docs)

    # Ordenação determinística espalhada por tipo e índice para diversidade temática
    by_type: dict[str, list[dict[str, Any]]] = {}
    for d in rich_docs:
        by_type.setdefault(d["sigla_tipo"], []).append(d)

    ordered: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_type.values()), default=0)
    for i in range(max_len):
        for t in sorted(by_type.keys()):
            if i < len(by_type[t]):
                ordered.append(by_type[t][i])

    # Seleciona subconjunto espaçado sem sobreposição entre lexical e semântico
    step = max(1, len(ordered) // max(1, n_lexical + n_semantic))
    picked = ordered[::step][: (n_lexical + n_semantic)]
    if len(picked) < n_lexical + n_semantic:
        seen = {d["doc_id"] for d in picked}
        for d in ordered:
            if d["doc_id"] not in seen:
                picked.append(d)
                seen.add(d["doc_id"])
            if len(picked) >= n_lexical + n_semantic:
                break

    lex_docs = picked[:n_lexical]
    sem_docs = picked[n_lexical : n_lexical + n_semantic]

    eval_items: list[dict[str, Any]] = []
    qid = 1

    # 1. Perguntas factuais / lexicais (com código ou metadado oficial exato)
    for idx, d in enumerate(lex_docs):
        codigo = d["codigo_proposicao"]
        tema = (d.get("temas") or ["Legislação"])[0]
        if idx % 3 == 0:
            q = f"Qual é o objeto principal e a situação atual da proposição {codigo}?"
        elif idx % 3 == 1:
            q = f"Quem são os autores e qual o despacho mais recente da {codigo} sobre {tema}?"
        else:
            q = f"O que estabelece a {codigo} ({d['sigla_tipo']} de {d['ano']}) no tema {tema}?"
        eval_items.append(
            {
                "query_id": f"Q{qid:02d}",
                "categoria": "lexical_factual",
                "in_scope": True,
                "query": q,
                "expected_doc_ids": [str(d["doc_id"])],
                "expected_codigo": codigo,
            }
        )
        qid += 1

    # 2. Perguntas semânticas / parafraseadas (sem citar o número/código da proposição)
    for d in sem_docs:
        eval_items.append(
            {
                "query_id": f"Q{qid:02d}",
                "categoria": "semantica_parafraseada",
                "in_scope": True,
                "query": _paraphrase_ementa_without_code(d),
                "expected_doc_ids": [str(d["doc_id"])],
                "expected_codigo": d["codigo_proposicao"],
            }
        )
        qid += 1

    # 3. Perguntas fora do escopo (devem acionar o guardrail de abstenção)
    for q in OUT_OF_SCOPE_QUERIES:
        eval_items.append(
            {
                "query_id": f"Q{qid:02d}",
                "categoria": "fora_escopo",
                "in_scope": False,
                "query": q,
                "expected_doc_ids": [],
                "expected_codigo": "",
            }
        )
        qid += 1

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(eval_items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return eval_items


def compute_ranking_metrics(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int = 5) -> dict[str, float]:
    """Calcula Hit@1, Hit@3, Hit@K, MRR@K e NDCG@K (relevância binária por documento)."""
    top = retrieved_doc_ids[:k]
    # Deduplica doc_id mantendo melhor posição para avaliação justa em nível de documento
    seen: list[str] = []
    for did in top:
        if did not in seen:
            seen.append(did)

    hit1 = 1.0 if any(d in relevant_doc_ids for d in seen[:1]) else 0.0
    hit3 = 1.0 if any(d in relevant_doc_ids for d in seen[:3]) else 0.0
    hitk = 1.0 if any(d in relevant_doc_ids for d in seen[:k]) else 0.0

    mrr = 0.0
    dcg = 0.0
    for pos, did in enumerate(seen[:k], start=1):
        if did in relevant_doc_ids:
            if mrr == 0.0:
                mrr = 1.0 / pos
            dcg += 1.0 / math.log2(pos + 1.0)

    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(pos + 1.0) for pos in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit_at_1": hit1,
        "hit_at_3": hit3,
        "hit_at_5": hitk,
        "mrr_at_5": mrr,
        "ndcg_at_5": ndcg,
    }


def evaluate_retrieval_modes(
    retriever: HybridRAGRetriever,
    eval_items: list[dict[str, Any]],
    top_k: int = 5,
    modes: tuple[str, ...] = ("bm25", "vector", "hybrid_rrf", "hybrid_rerank"),
) -> dict[str, Any]:
    """Compara os 4 modos de retrieval em todas as perguntas in-scope (geral e por categoria)."""
    in_scope = [it for it in eval_items if it["in_scope"]]
    summary_rows: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = {}
    error_cases: list[dict[str, Any]] = []

    for mode in modes:
        all_m: list[dict[str, float]] = []
        cat_m: dict[str, list[dict[str, float]]] = {}
        latencies_ms: list[float] = []

        for item in in_scope:
            t0 = time.perf_counter()
            hits = retriever.search(item["query"], top_k=top_k, mode=mode)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            ret_docs = [h.chunk["doc_id"] for h in hits]
            rel_docs = set(item["expected_doc_ids"])
            m = compute_ranking_metrics(ret_docs, rel_docs, k=top_k)
            all_m.append(m)
            cat_m.setdefault(item["categoria"], []).append(m)

            if mode == "hybrid_rerank" and m["hit_at_1"] == 0.0:
                error_cases.append(
                    {
                        "query_id": item["query_id"],
                        "categoria": item["categoria"],
                        "query": item["query"],
                        "expected_codigo": item["expected_codigo"],
                        "top1_codigo": hits[0].chunk["codigo_proposicao"] if hits else "",
                        "top1_rerank_score": hits[0].rerank_score if hits else 0.0,
                        "hit_at_5": bool(m["hit_at_5"] > 0),
                    }
                )

        summary_rows.append(
            {
                "modo": mode,
                "hit_at_1": round(float(np.mean([x["hit_at_1"] for x in all_m])), 4),
                "hit_at_3": round(float(np.mean([x["hit_at_3"] for x in all_m])), 4),
                "hit_at_5": round(float(np.mean([x["hit_at_5"] for x in all_m])), 4),
                "mrr_at_5": round(float(np.mean([x["mrr_at_5"] for x in all_m])), 4),
                "ndcg_at_5": round(float(np.mean([x["ndcg_at_5"] for x in all_m])), 4),
                "latencia_media_ms": round(float(np.mean(latencies_ms)), 1),
            }
        )

        for cat, lst in cat_m.items():
            by_category.setdefault(cat, []).append(
                {
                    "modo": mode,
                    "hit_at_1": round(float(np.mean([x["hit_at_1"] for x in lst])), 4),
                    "hit_at_5": round(float(np.mean([x["hit_at_5"] for x in lst])), 4),
                    "mrr_at_5": round(float(np.mean([x["mrr_at_5"] for x in lst])), 4),
                    "ndcg_at_5": round(float(np.mean([x["ndcg_at_5"] for x in lst])), 4),
                }
            )

    return {
        "n_in_scope": len(in_scope),
        "overall": summary_rows,
        "by_category": by_category,
        "error_cases_hybrid_rerank": error_cases[:10],
    }


def evaluate_guardrail_and_grounding(
    retriever: HybridRAGRetriever,
    eval_items: list[dict[str, Any]],
    top_k: int = 5,
    thresholds: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
    active_threshold: float = DEFAULT_MIN_RERANK_SCORE,
) -> dict[str, Any]:
    """Audita grounding (Citation Precision / Faithfulness) e curva de calibração do guardrail."""
    cached_hits: list[tuple[dict[str, Any], list[Any]]] = []
    for item in eval_items:
        hits = retriever.search(item["query"], top_k=top_k, mode="hybrid_rerank")
        cached_hits.append((item, hits))

    sweep_rows: list[dict[str, Any]] = []
    active_details: dict[str, Any] = {}

    for th in thresholds:
        in_total = 0
        in_answered = 0
        false_refusals = 0
        oos_total = 0
        oos_blocked = 0
        cit_precs: list[float] = []
        groundeds: list[float] = []
        in_scores: list[float] = []
        oos_scores: list[float] = []

        for item, hits in cached_hits:
            gen = generate_grounded_answer(
                item["query"],
                hits,
                min_rerank_score=th,
                use_llm=False,
            )
            if item["in_scope"]:
                in_total += 1
                in_scores.append(gen.top_score)
                if gen.abstained:
                    false_refusals += 1
                else:
                    in_answered += 1
                    cit_precs.append(gen.grounding["citation_precision"])
                    groundeds.append(gen.grounding["groundedness"])
            else:
                oos_total += 1
                oos_scores.append(gen.top_score)
                if gen.abstained:
                    oos_blocked += 1

        oos_rate = oos_blocked / max(1, oos_total)
        false_ref_rate = false_refusals / max(1, in_total)
        in_ans_rate = in_answered / max(1, in_total)
        balanced_acc = 0.5 * (oos_rate + in_ans_rate)

        row = {
            "threshold": th,
            "oos_abstention_rate": round(oos_rate, 4),
            "false_refusal_rate": round(false_ref_rate, 4),
            "balanced_accuracy": round(balanced_acc, 4),
            "citation_precision": round(float(np.mean(cit_precs)) if cit_precs else 0.0, 4),
            "groundedness": round(float(np.mean(groundeds)) if groundeds else 0.0, 4),
        }
        sweep_rows.append(row)

        if abs(th - active_threshold) < 1e-6:
            active_details = {
                **row,
                "in_scope_mean_score": round(float(np.mean(in_scores)), 4),
                "in_scope_min_score": round(float(np.min(in_scores)), 4),
                "oos_mean_score": round(float(np.mean(oos_scores)), 4),
                "oos_max_score": round(float(np.max(oos_scores)), 4),
                "in_scope_scores": [round(float(s), 4) for s in in_scores],
                "oos_scores": [round(float(s), 4) for s in oos_scores],
            }

    return {
        "active_threshold": active_threshold,
        "active_summary": active_details,
        "threshold_sweep": sweep_rows,
    }


def evaluate_chunking_sensitivity(
    docs: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    embedder: BaseEmbedder,
    reranker: BaseReranker,
    chunk_sizes: tuple[int, ...] = (350, 600, 900),
    top_ks: tuple[int, ...] = (3, 5, 8),
    min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE,
) -> list[dict[str, Any]]:
    """Estudo de sensibilidade de chunk_size e top_k (Pergunta 2)."""
    in_scope = [it for it in eval_items if it["in_scope"]]
    rows: list[dict[str, Any]] = []

    for csize in chunk_sizes:
        overlap = int(round(csize * 0.20))
        chunks = chunk_documents(docs, chunk_size=csize, chunk_overlap=overlap)
        ret = HybridRAGRetriever(chunks, embedder=embedder, reranker=reranker, index_dir=None)

        # Recupera top max(top_ks) uma única vez por query para economizar CPU
        max_k = max(top_ks)
        per_query_hits = [ret.search(it["query"], top_k=max_k, mode="hybrid_rerank") for it in in_scope]

        for k in top_ks:
            hit_k_list: list[float] = []
            mrr_k_list: list[float] = []
            cit_list: list[float] = []
            grd_list: list[float] = []
            ctx_toks: list[int] = []

            for it, full_hits in zip(in_scope, per_query_hits):
                sub_hits = full_hits[:k]
                m = compute_ranking_metrics([h.chunk["doc_id"] for h in sub_hits], set(it["expected_doc_ids"]), k=k)
                hit_k_list.append(m["hit_at_5"])
                mrr_k_list.append(m["mrr_at_5"])
                ctx_toks.append(sum(int(h.chunk["token_est"]) for h in sub_hits))

                gen = generate_grounded_answer(
                    it["query"], sub_hits, min_rerank_score=min_rerank_score, use_llm=False
                )
                if not gen.abstained:
                    cit_list.append(gen.grounding["citation_precision"])
                    grd_list.append(gen.grounding["groundedness"])

            rows.append(
                {
                    "chunk_size": csize,
                    "chunk_overlap": overlap,
                    "total_chunks": len(chunks),
                    "top_k": k,
                    "hit_rate_at_k": round(float(np.mean(hit_k_list)), 4),
                    "mrr_at_k": round(float(np.mean(mrr_k_list)), 4),
                    "citation_precision": round(float(np.mean(cit_list)) if cit_list else 0.0, 4),
                    "groundedness": round(float(np.mean(grd_list)) if grd_list else 0.0, 4),
                    "media_tokens_contexto": round(float(np.mean(ctx_toks)), 1),
                }
            )

    return rows


def run_full_evaluation(
    docs_path: Path = CORPUS_DOCS_JSONL,
    chunks_path: Path = CORPUS_CHUNKS_JSONL,
    eval_dataset_path: Path = EVAL_DATASET_JSON,
    results_out_path: Path = EVAL_RESULTS_JSON,
    embedder: BaseEmbedder | None = None,
    reranker: BaseReranker | None = None,
) -> dict[str, Any]:
    """Executa toda a bateria de avaliação RAGAS-style e persiste reports/rag_eval_metrics.json."""
    docs = load_jsonl(docs_path)
    chunks = load_jsonl(chunks_path)
    eval_items = build_curated_eval_dataset(docs, out_path=eval_dataset_path)

    emb = embedder or SentenceTransformerEmbedder()
    rrk = reranker or CrossEncoderReranker()
    retriever = HybridRAGRetriever(chunks, embedder=emb, reranker=rrk)

    retrieval_res = evaluate_retrieval_modes(retriever, eval_items, top_k=5)
    guardrail_res = evaluate_guardrail_and_grounding(retriever, eval_items, top_k=5)
    chunk_res = evaluate_chunking_sensitivity(docs, eval_items, embedder=emb, reranker=rrk)

    payload = {
        "corpus": {
            "total_documentos": len(docs),
            "total_chunks_padrao": len(chunks),
            "embedding_model": emb.model_name,
            "reranker_model": rrk.model_name,
        },
        "eval_dataset": {
            "total_perguntas": len(eval_items),
            "lexical_factual": sum(1 for x in eval_items if x["categoria"] == "lexical_factual"),
            "semantica_parafraseada": sum(1 for x in eval_items if x["categoria"] == "semantica_parafraseada"),
            "fora_escopo": sum(1 for x in eval_items if x["categoria"] == "fora_escopo"),
        },
        "retrieval_benchmark": retrieval_res,
        "guardrail_and_grounding": guardrail_res,
        "chunking_sensitivity": chunk_res,
    }

    results_out_path.parent.mkdir(parents=True, exist_ok=True)
    results_out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_full_evaluation()
    print("=== RETRIEVAL BENCHMARK (OVERALL) ===")
    for r in res["retrieval_benchmark"]["overall"]:
        print(r)
    print("\n=== GUARDRAIL (ACTIVE THRESHOLD) ===")
    print(res["guardrail_and_grounding"]["active_summary"])
    print(f"\nSalvo em: {EVAL_RESULTS_JSON.relative_to(PROJECT_ROOT).as_posix()}")
