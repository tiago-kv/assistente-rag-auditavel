"""Configurações centrais e caminhos 100% portáteis via pathlib."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Raiz do repositório resolvida dinamicamente (zero caminhos absolutos locais)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Diretórios de dados e relatórios
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = PROCESSED_DATA_DIR / "index"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Artefatos principais
RAW_PROPOSICOES_JSONL = RAW_DATA_DIR / "camara_proposicoes_raw.jsonl"
DOWNLOAD_METADATA_JSON = RAW_DATA_DIR / "download_metadata.json"

CORPUS_DOCS_JSONL = PROCESSED_DATA_DIR / "corpus_documentos.jsonl"
CORPUS_CHUNKS_JSONL = PROCESSED_DATA_DIR / "corpus_chunks.jsonl"
CORPUS_METADATA_JSON = PROCESSED_DATA_DIR / "corpus_metadata.json"
EVAL_DATASET_JSON = PROCESSED_DATA_DIR / "eval_dataset.json"
EVAL_RESULTS_JSON = REPORTS_DIR / "rag_eval_metrics.json"

# API Oficial — Câmara dos Deputados (Dados Abertos v2)
CAMARA_API_BASE = "https://dadosabertos.camara.leg.br/api/v2"
CAMARA_FICHA_URL = "https://www.camara.leg.br/proposicoesWeb/fichadetramitacao?idProposicao={doc_id}"

# Parâmetros padrão de chunking e retrieval
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 5
DEFAULT_CANDIDATES_K = 20
DEFAULT_RRF_K = 60

# Modelos locais leves em CPU (podem ser sobrescritos via .env)
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
DEFAULT_RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)

# Limiar calibrado do guardrail de abstenção (curva ROC/calibração: τ=0.55 -> 100% OOS, 0% falsa recusa)
DEFAULT_MIN_RERANK_SCORE = float(os.getenv("RAG_MIN_RERANK_SCORE", "0.55"))

# Configuração opcional de LLM em nuvem (OpenAI-compatible: Groq / OpenRouter / Gemini)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "https://api.groq.com/openai/v1/chat/completions",
).strip()
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip()
