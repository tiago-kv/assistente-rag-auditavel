"""Motor de Busca Híbrida (BM25 + FAISS Vetorial + RRF) e Cross-Encoder Reranker.

Suporta 4 modos comparáveis para avaliação científica (Pergunta 1):
- ``bm25``: busca lexical pura (siglas, códigos de proposição, números);
- ``vector``: busca densa semântica via embeddings multilíngues + FAISS IndexFlatIP;
- ``hybrid_rrf``: fusão Reciprocal Rank Fusion (BM25 + Vetorial);
- ``hybrid_rerank``: Busca Híbrida (Top-N candidatos) + Cross-Encoder Reranker.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Protocol
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
import truststore

truststore.inject_into_ssl()

from src.config import (
    DEFAULT_CANDIDATES_K,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    INDEX_DIR,
)

try:
    import faiss  # type: ignore

    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[/-][a-z0-9]+)?")

_PT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
        "em", "no", "na", "nos", "nas", "por", "pelo", "pela", "pelos", "pelas", "para",
        "com", "sem", "sob", "sobre", "entre", "ate", "apos", "ante", "contra", "desde",
        "e", "ou", "mas", "que", "se", "como", "qual", "quais", "quando", "onde", "quem",
        "ao", "aos", "a", "as", "seu", "sua", "seus", "suas", "este", "esta", "esse", "essa",
        "isso", "isto", "aquele", "aquela", "ser", "sao", "foi", "era", "tem", "ter", "ha",
        "mais", "menos", "muito", "muita", "tambem", "ja", "nao", "sim", "proposicao",
        "ementa", "dispoe", "altera", "institui", "estabelece", "outras", "providencias",
    }
)


def strip_accents(text: str) -> str:
    """Remove acentos mantendo letras ASCII e dígitos intactos."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def tokenize_pt(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenização normalizada para português preservando códigos como 'plp' e '68/2024'."""
    norm = strip_accents(text.lower())
    tokens = _TOKEN_RE.findall(norm)
    # Expande tokens com barra (ex.: 68/2024 -> 68/2024, 68, 2024) para matching exato + parcial
    expanded: list[str] = []
    for tok in tokens:
        if remove_stopwords and tok in _PT_STOPWORDS:
            continue
        expanded.append(tok)
        if "/" in tok:
            for sub in tok.split("/"):
                if sub and (not remove_stopwords or sub not in _PT_STOPWORDS):
                    expanded.append(sub)
    return expanded


def format_citation_tag(chunk: dict[str, Any]) -> str:
    """Retorna selo de citação auditável padronizado para um chunk."""
    return (
        f"[Fonte: {chunk['codigo_proposicao']} | "
        f"{chunk['data_apresentacao']} | Chunk {chunk['chunk_index']}]"
    )


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


# ---------------------------------------------------------------------------
# Protocolos e implementações de Embedder e Reranker (Produção + Fallback/CI)
# ---------------------------------------------------------------------------


class BaseEmbedder(Protocol):
    model_name: str

    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class BaseReranker(Protocol):
    model_name: str

    def score_pairs(self, query: str, passages: list[str]) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Embeddings densos locais em CPU via sentence-transformers (L2-normalizados)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def fit(self, texts: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self._ensure_loaded()
        vecs = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vecs, dtype=np.float32)


class TfidfDenseEmbedder:
    """Embedder leve 100% offline (sem download) para testes unitários rápidos no CI."""

    def __init__(self, max_features: int = 512) -> None:
        self.model_name = f"tfidf-dense-{max_features}"
        self._vec = TfidfVectorizer(
            tokenizer=lambda s: tokenize_pt(s, remove_stopwords=True),
            token_pattern=None,
            lowercase=False,
            max_features=max_features,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self._vec.fit(texts)
        self._fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        mat = self._vec.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return mat / norms


class CrossEncoderReranker:
    """Cross-Encoder multilíngue local em CPU com calibração sigmoide [0, 1]."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._ensure_loaded()
        pairs = [(query, p) for p in passages]
        raw_scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [round(_sigmoid(float(s)), 4) for s in raw_scores]


class LexicalOverlapReranker:
    """Reranker leve determinístico sem rede para testes unitários sintéticos no CI."""

    def __init__(self) -> None:
        self.model_name = "lexical-overlap-reranker"

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        q_toks = set(tokenize_pt(query, remove_stopwords=True))
        if not q_toks:
            return [0.0 for _ in passages]
        scores: list[float] = []
        for p in passages:
            p_toks = set(tokenize_pt(p, remove_stopwords=True))
            overlap = len(q_toks & p_toks) / len(q_toks)
            exact_phrase_bonus = 0.15 if strip_accents(query.lower()) in strip_accents(p.lower()) else 0.0
            scores.append(round(min(0.99, overlap * 0.85 + exact_phrase_bonus), 4))
        return scores


# ---------------------------------------------------------------------------
# Índice Híbrido (BM25 + FAISS/NumPy + RRF + Cross-Encoder)
# ---------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    chunk: dict[str, Any]
    citation: str
    rank: int
    bm25_score: float
    vector_score: float
    rrf_score: float
    rerank_score: float
    final_score: float


class HybridRAGRetriever:
    """Indexador e buscador híbrido com persistência local opcional do índice FAISS."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        index_dir: Path | None = INDEX_DIR,
    ) -> None:
        if not chunks:
            raise ValueError("A lista de chunks não pode estar vazia.")
        self.chunks = chunks
        self.texts = [str(c["texto"]) for c in chunks]
        self.embedder: BaseEmbedder = embedder or SentenceTransformerEmbedder()
        self.reranker: BaseReranker = reranker or CrossEncoderReranker()
        self.index_dir = index_dir

        # 1. Índice lexical BM25Okapi
        self._tokenized_corpus = [tokenize_pt(t, remove_stopwords=True) for t in self.texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

        # 2. Embeddings densos + índice FAISS (com cache local opcional)
        self._embeddings = self._load_or_build_embeddings()
        self._faiss_index = self._build_faiss_index(self._embeddings)

    def _corpus_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.embedder.model_name.encode("utf-8"))
        h.update(str(len(self.chunks)).encode("utf-8"))
        for c in self.chunks[:20]:
            h.update(str(c["chunk_id"]).encode("utf-8"))
        h.update(str(self.chunks[-1]["chunk_id"]).encode("utf-8"))
        return h.hexdigest()[:16]

    def _load_or_build_embeddings(self) -> np.ndarray:
        if self.index_dir is not None:
            fp = self._corpus_fingerprint()
            meta_file = self.index_dir / "index_meta.json"
            emb_file = self.index_dir / "embeddings.npy"
            if meta_file.exists() and emb_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if meta.get("fingerprint") == fp and meta.get("n_chunks") == len(self.chunks):
                        arr = np.load(emb_file)
                        if arr.shape[0] == len(self.chunks):
                            return arr.astype(np.float32)
                except Exception:
                    pass

        self.embedder.fit(self.texts)
        emb = self.embedder.encode(self.texts).astype(np.float32)

        if self.index_dir is not None:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.index_dir / "embeddings.npy", emb)
            (self.index_dir / "index_meta.json").write_text(
                json.dumps(
                    {
                        "fingerprint": self._corpus_fingerprint(),
                        "model_name": self.embedder.model_name,
                        "n_chunks": len(self.chunks),
                        "dim": int(emb.shape[1]),
                        "faiss_enabled": _FAISS_AVAILABLE,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return emb

    def _build_faiss_index(self, embeddings: np.ndarray) -> Any:
        if not _FAISS_AVAILABLE:
            return None
        dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
        if self.index_dir is not None:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(self.index_dir / "chunks.faiss"))
        return index

    def _allowed_mask(self, filters: dict[str, Any] | None) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if not filters:
            return mask

        tipos = filters.get("sigla_tipo")
        if tipos:
            allowed_t = set(tipos) if isinstance(tipos, (list, tuple, set)) else {tipos}
            mask &= np.array([c["sigla_tipo"] in allowed_t for c in self.chunks], dtype=bool)

        tema = filters.get("tema")
        if tema and tema != "Todos":
            mask &= np.array([tema in (c.get("temas") or []) for c in self.chunks], dtype=bool)

        ano_min = filters.get("ano_min")
        if ano_min is not None:
            mask &= np.array([int(c.get("ano", 0)) >= int(ano_min) for c in self.chunks], dtype=bool)

        ano_max = filters.get("ano_max")
        if ano_max is not None:
            mask &= np.array([int(c.get("ano", 9999)) <= int(ano_max) for c in self.chunks], dtype=bool)

        return mask

    def _score_bm25(self, query: str) -> np.ndarray:
        q_toks = tokenize_pt(query, remove_stopwords=True)
        if not q_toks:
            return np.zeros(len(self.chunks), dtype=np.float64)
        return np.asarray(self._bm25.get_scores(q_toks), dtype=np.float64)

    def _score_vector(self, query: str) -> np.ndarray:
        q_vec = self.embedder.encode([query]).astype(np.float32)
        if self._faiss_index is not None:
            # Pesquisa exata em todos os chunks via IndexFlatIP para permitir filtragem justa
            scores_all = (self._embeddings @ q_vec[0]).astype(np.float64)
            return scores_all
        return (self._embeddings @ q_vec[0]).astype(np.float64)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mode: str = "hybrid_rerank",
        candidates_k: int = DEFAULT_CANDIDATES_K,
        rrf_k: int = DEFAULT_RRF_K,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Executa recuperação em um dos 4 modos: bm25, vector, hybrid_rrf ou hybrid_rerank."""
        valid_modes = {"bm25", "vector", "hybrid_rrf", "hybrid_rerank"}
        if mode not in valid_modes:
            raise ValueError(f"Modo inválido '{mode}'. Use um de {sorted(valid_modes)}.")

        mask = self._allowed_mask(filters)
        valid_idx = np.flatnonzero(mask)
        if len(valid_idx) == 0:
            return []

        bm25_scores = self._score_bm25(query)
        vec_scores = self._score_vector(query)

        # Rankings restritos aos índices permitidos pelos filtros
        bm25_order = valid_idx[np.argsort(-bm25_scores[valid_idx])]
        vec_order = valid_idx[np.argsort(-vec_scores[valid_idx])]

        bm25_rank = {int(idx): r for r, idx in enumerate(bm25_order, start=1)}
        vec_rank = {int(idx): r for r, idx in enumerate(vec_order, start=1)}

        rrf_scores: dict[int, float] = {}
        for idx in valid_idx:
            i = int(idx)
            # Só contribui com BM25 se houver pelo menos 1 termo léxico encontrado (>0)
            bm_term = (1.0 / (rrf_k + bm25_rank[i])) if bm25_scores[i] > 0 else 0.0
            vec_term = 1.0 / (rrf_k + vec_rank[i])
            rrf_scores[i] = bm_term + vec_term

        if mode == "bm25":
            selected = [int(i) for i in bm25_order[:top_k]]
            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    citation=format_citation_tag(self.chunks[i]),
                    rank=rank,
                    bm25_score=round(float(bm25_scores[i]), 4),
                    vector_score=round(float(vec_scores[i]), 4),
                    rrf_score=round(float(rrf_scores[i]), 5),
                    rerank_score=0.0,
                    final_score=round(float(bm25_scores[i]), 4),
                )
                for rank, i in enumerate(selected, start=1)
            ]

        if mode == "vector":
            selected = [int(i) for i in vec_order[:top_k]]
            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    citation=format_citation_tag(self.chunks[i]),
                    rank=rank,
                    bm25_score=round(float(bm25_scores[i]), 4),
                    vector_score=round(float(vec_scores[i]), 4),
                    rrf_score=round(float(rrf_scores[i]), 5),
                    rerank_score=0.0,
                    final_score=round(float(vec_scores[i]), 4),
                )
                for rank, i in enumerate(selected, start=1)
            ]

        hybrid_order = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

        if mode == "hybrid_rrf":
            selected = hybrid_order[:top_k]
            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    citation=format_citation_tag(self.chunks[i]),
                    rank=rank,
                    bm25_score=round(float(bm25_scores[i]), 4),
                    vector_score=round(float(vec_scores[i]), 4),
                    rrf_score=round(float(rrf_scores[i]), 5),
                    rerank_score=0.0,
                    final_score=round(float(rrf_scores[i]), 5),
                )
                for rank, i in enumerate(selected, start=1)
            ]

        # Modo hybrid_rerank: reordena os top candidates_k via Cross-Encoder
        cand_ids = hybrid_order[: max(top_k, candidates_k)]
        cand_passages = [self.texts[i] for i in cand_ids]
        ce_scores = self.reranker.score_pairs(query, cand_passages)

        scored_cands = list(zip(cand_ids, ce_scores))
        scored_cands.sort(key=lambda pair: (pair[1], rrf_scores[pair[0]]), reverse=True)

        results: list[RetrievedChunk] = []
        for rank, (i, ce_s) in enumerate(scored_cands[:top_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[i],
                    citation=format_citation_tag(self.chunks[i]),
                    rank=rank,
                    bm25_score=round(float(bm25_scores[i]), 4),
                    vector_score=round(float(vec_scores[i]), 4),
                    rrf_score=round(float(rrf_scores[i]), 5),
                    rerank_score=round(float(ce_s), 4),
                    final_score=round(float(ce_s), 4),
                )
            )
        return results
