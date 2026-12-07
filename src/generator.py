"""Geração auditável com citações obrigatórias, guardrail de abstenção e modo dual.

Opera em dois modos transparentes:
1. ``llm_cloud``: quando ``LLM_API_KEY`` está configurada no ``.env`` (Groq / OpenRouter / Gemini),
   usa prompt rígido exigindo citações no formato ``[Fonte: ID | Data | Chunk N]``;
2. ``extractive_offline`` (padrão sem chave): sintetiza determinística e auditavelmente
   as sentenças de maior evidência dos chunks recuperados, anexando a citação exata
   em cada afirmação — garantindo 100% de reprodutibilidade sem custo de API.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import requests
import truststore

from src.config import (
    DEFAULT_MIN_RERANK_SCORE,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)
from src.retriever import RetrievedChunk, tokenize_pt

truststore.inject_into_ssl()

ABSTENTION_MESSAGE = (
    "Não encontrei evidência suficiente nos documentos oficiais indexados para "
    "responder com segurança a esta pergunta. Tente reformular usando termos "
    "legislativos, temas ou códigos de proposição (ex.: PL, PLP, PEC, MPV) presentes na base."
)

_CITATION_RE = re.compile(r"\[Fonte:\s*[^|\]]+\|\s*[^|\]]+\|\s*Chunk\s*\d+\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")


@dataclass
class GenerationResult:
    query: str
    answer: str
    mode: str
    abstained: bool
    abstention_reason: str
    top_score: float
    citations: list[dict[str, Any]]
    grounding: dict[str, Any]


def check_evidence_guardrail(
    retrieved: list[RetrievedChunk],
    min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE,
    min_vector_score: float = 0.30,
) -> tuple[bool, str, float]:
    """Avalia se a evidência recuperada atinge o limiar mínimo de confiança.

    Retorna ``(deve_abster, motivo, top_score)``.
    """
    if not retrieved:
        return True, "Nenhum documento corresponde aos filtros aplicados.", 0.0

    top = retrieved[0]
    if top.rerank_score > 0:
        score = top.rerank_score
        # Proteção dupla: exige score do Cross-Encoder >= limiar E sinal mínimo vetorial ou léxico
        has_support = (top.vector_score >= min_vector_score) or (top.bm25_score >= 2.0)
        if score < min_rerank_score or not has_support:
            return (
                True,
                f"Evidência insuficiente (rerank={score:.3f} < {min_rerank_score:.2f} "
                f"ou suporte vetorial/léxico baixo: vec={top.vector_score:.3f}, bm25={top.bm25_score:.2f}).",
                score,
            )
        return False, "", score

    # Quando chamado sem reranker (ex.: modo bm25/vector/rrf)
    if top.vector_score < min_vector_score and top.bm25_score < 2.0:
        return (
            True,
            f"Baixa aderência semântica/léxica (vec={top.vector_score:.3f}, bm25={top.bm25_score:.2f}).",
            top.final_score,
        )
    return False, "", top.final_score


def compute_grounding_metrics(
    answer: str,
    retrieved: list[RetrievedChunk],
    abstained: bool,
) -> dict[str, Any]:
    """Calcula métricas estilo RAGAS de Grounding: Citation Precision e Faithfulness."""
    if abstained:
        return {
            "citation_count": 0,
            "valid_citation_count": 0,
            "citation_precision": 1.0,
            "groundedness": 1.0,
            "cited_tags": [],
        }

    valid_tags = {r.citation for r in retrieved}
    found_tags = _CITATION_RE.findall(answer)
    valid_found = [t for t in found_tags if t in valid_tags]
    cit_precision = (len(valid_found) / len(found_tags)) if found_tags else 0.0

    # Faithfulness / Groundedness por cobertura lexical de conteúdo nas evidências recuperadas
    clean_answer = _CITATION_RE.sub(" ", answer)
    ans_tokens = [t for t in tokenize_pt(clean_answer, remove_stopwords=True) if len(t) >= 3]
    ctx_tokens: set[str] = set()
    for r in retrieved:
        ctx_tokens.update(tokenize_pt(r.chunk["texto"], remove_stopwords=True))

    if not ans_tokens:
        groundedness = 0.0
    else:
        supported = sum(1 for t in ans_tokens if t in ctx_tokens)
        groundedness = supported / len(ans_tokens)

    return {
        "citation_count": len(found_tags),
        "valid_citation_count": len(valid_found),
        "citation_precision": round(float(cit_precision), 4),
        "groundedness": round(float(groundedness), 4),
        "cited_tags": sorted(set(found_tags)),
    }


def _synthesize_extractive(query: str, retrieved: list[RetrievedChunk], max_evidences: int = 3) -> str:
    """Gera resposta estruturada e auditável exclusivamente a partir das evidências recuperadas."""
    q_toks = set(tokenize_pt(query, remove_stopwords=True))
    selected_bullets: list[str] = []
    used_docs: set[str] = set()

    for r in retrieved:
        if len(selected_bullets) >= max_evidences:
            break
        # Prioriza evidências fortes (acima de 50% do score do líder ou até preencher 2 fontes)
        if selected_bullets and r.rerank_score > 0 and r.rerank_score < max(0.25, retrieved[0].rerank_score * 0.45):
            continue

        body = str(r.chunk.get("texto_puro") or r.chunk["texto"])
        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(body) if len(s.strip()) >= 25]
        if not sentences:
            sentences = [body[:320]]

        # Escolhe até 2 sentenças mais alinhadas à pergunta dentro do chunk
        scored_sents = []
        for idx_s, s in enumerate(sentences):
            s_toks = set(tokenize_pt(s, remove_stopwords=True))
            overlap = len(q_toks & s_toks) / max(1, len(q_toks))
            # Pequeno bônus para a sentença inicial (ementa/definição)
            scored_sents.append((overlap + (0.08 if idx_s == 0 else 0.0), idx_s, s))
        scored_sents.sort(key=lambda x: x[0], reverse=True)
        best_sents = sorted(scored_sents[:2], key=lambda x: x[1])
        excerpt = " ".join(s for _, _, s in best_sents).strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rstrip() + "..."

        codigo = r.chunk["codigo_proposicao"]
        situacao = r.chunk.get("situacao") or "Em tramitação"
        prefix = f"**{codigo}** ({situacao}): " if codigo not in used_docs else f"**{codigo} (evidência complementar):** "
        used_docs.add(codigo)
        selected_bullets.append(f"- {prefix}{excerpt} {r.citation}")

    header = "Com base nos documentos oficiais da Câmara dos Deputados recuperados, foram encontradas as seguintes evidências:"
    return header + "\n\n" + "\n".join(selected_bullets)


def _call_cloud_llm(
    query: str,
    retrieved: list[RetrievedChunk],
    api_key: str,
    base_url: str,
    model: str,
) -> str:
    """Chama provedor LLM compatível com OpenAI Chat Completions sob prompt estritamente auditável."""
    context_blocks = []
    for r in retrieved:
        context_blocks.append(f"{r.citation}\n{r.chunk['texto']}")
    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Você é um assistente jurídico-legislativo auditável. Responda em português de forma objetiva "
        "USANDO EXCLUSIVAMENTE as evidências fornecidas no contexto abaixo.\n"
        "REGRAS OBRIGATÓRIAS:\n"
        "1. Toda afirmação factual deve terminar com a citação exata fornecida no contexto, "
        "no formato [Fonte: CODIGO | DATA | Chunk N].\n"
        "2. Nunca invente artigos, datas, autores ou números fora do contexto.\n"
        "3. Se o contexto não responder à pergunta, responda exatamente: "
        f"'{ABSTENTION_MESSAGE}'"
    )
    user_prompt = f"Pergunta do usuário:\n{query}\n\nEvidências oficiais recuperadas:\n{context_str}"

    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 550,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = requests.post(
        base_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=35,
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data["choices"][0]["message"]["content"]).strip()


def generate_grounded_answer(
    query: str,
    retrieved: list[RetrievedChunk],
    min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE,
    min_vector_score: float = 0.30,
    use_llm: bool = True,
    api_key: str | None = None,
    base_url: str = LLM_BASE_URL,
    model: str = LLM_MODEL,
) -> GenerationResult:
    """Executa guardrail de abstenção + geração (LLM em nuvem ou fallback extrativo auditável)."""
    should_abstain, reason, top_score = check_evidence_guardrail(
        retrieved,
        min_rerank_score=min_rerank_score,
        min_vector_score=min_vector_score,
    )

    citations_meta = [
        {
            "citation": r.citation,
            "chunk_id": r.chunk["chunk_id"],
            "doc_id": r.chunk["doc_id"],
            "codigo_proposicao": r.chunk["codigo_proposicao"],
            "data_apresentacao": r.chunk["data_apresentacao"],
            "secao": r.chunk.get("secao", ""),
            "temas": r.chunk.get("temas", []),
            "url_oficial": r.chunk.get("url_oficial", ""),
            "bm25_score": r.bm25_score,
            "vector_score": r.vector_score,
            "rrf_score": r.rrf_score,
            "rerank_score": r.rerank_score,
            "texto_puro": r.chunk.get("texto_puro", r.chunk["texto"]),
        }
        for r in retrieved
    ]

    if should_abstain:
        grounding = compute_grounding_metrics(ABSTENTION_MESSAGE, retrieved, abstained=True)
        return GenerationResult(
            query=query,
            answer=ABSTENTION_MESSAGE,
            mode="guardrail_abstention",
            abstained=True,
            abstention_reason=reason,
            top_score=round(float(top_score), 4),
            citations=citations_meta,
            grounding=grounding,
        )

    effective_key = (api_key if api_key is not None else LLM_API_KEY).strip()
    mode = "extractive_offline"
    answer = ""

    if use_llm and effective_key:
        try:
            answer = _call_cloud_llm(query, retrieved, api_key=effective_key, base_url=base_url, model=model)
            mode = "llm_cloud"
            # Se o próprio LLM identificar falta de evidência
            if "não encontrei evidência suficiente" in answer.lower():
                grounding = compute_grounding_metrics(answer, retrieved, abstained=True)
                return GenerationResult(
                    query=query,
                    answer=answer,
                    mode="llm_cloud",
                    abstained=True,
                    abstention_reason="LLM absteve-se por falta de suporte documental suficiente.",
                    top_score=round(float(top_score), 4),
                    citations=citations_meta,
                    grounding=grounding,
                )
        except Exception:
            # Fallback resiliente para modo extrativo auditável
            answer = _synthesize_extractive(query, retrieved)
            mode = "extractive_offline"
    else:
        answer = _synthesize_extractive(query, retrieved)
        mode = "extractive_offline"

    grounding = compute_grounding_metrics(answer, retrieved, abstained=False)
    return GenerationResult(
        query=query,
        answer=answer,
        mode=mode,
        abstained=False,
        abstention_reason="",
        top_score=round(float(top_score), 4),
        citations=citations_meta,
        grounding=grounding,
    )
