# Assistente RAG Auditável — Inteligência Legislativa (Câmara dos Deputados)

[![CI — Testes do Pipeline RAG Auditável](https://github.com/tiago-kv/assistente-rag-auditavel/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/assistente-rag-auditavel/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit Ready](https://img.shields.io/badge/Deploy-Streamlit%20Cloud%20%7C%20HF%20Spaces-FF4B4B.svg)
![Dados Oficiais](https://img.shields.io/badge/Dados-C%C3%A2mara%20dos%20Deputados%20API%20v2-059669.svg)

Assistente **RAG (Retrieval-Augmented Generation) Auditável** voltado para **LegalTech / GovTech** sobre proposições legislativas reais da **Câmara dos Deputados (API de Dados Abertos v2)**, projetado para eliminar alucinações com:
- **Busca Híbrida:** `BM25Okapi` (lexical) + `FAISS IndexFlatIP` com embeddings multilíngues (`paraphrase-multilingual-MiniLM-L12-v2`) combinados por **Reciprocal Rank Fusion (RRF)**;
- **Reranking Neural Local em CPU:** Cross-Encoder multilíngue (`mmarco-mMiniLMv2-L12-H384-v1`);
- **Citações Obrigatórias por Trecho:** `[Fonte: CODIGO | DATA | Chunk N]` + link direto para a ficha oficial na Câmara;
- **Guardrail de Abstenção Calibrado:** bloqueia perguntas fora da base (*"Não encontrei evidência suficiente nos documentos oficiais indexados..."*);
- **Modo Dual + Deploy #1:** funciona **100% offline sem chave paga** (modo extrativo auditável) ou integrado a LLMs gratuitos em nuvem (**Groq / OpenRouter / Gemini** via `.env`), pronto para **Streamlit Community Cloud** / **Hugging Face Spaces**.

---

## Arquitetura do Pipeline RAG Auditável

```mermaid
flowchart LR
    A["API Câmara v2<br/>220 Proposições"] --> B["Chunking Estruturado<br/>1.005 Chunks + Metadados"]
    B --> C1["Índice Lexical<br/>BM25Okapi"]
    B --> C2["Índice Vetorial<br/>MiniLM Multilíngue + FAISS"]
    Q["Pergunta do Usuário<br/>+ Filtros (Tipo/Tema/Ano)"] --> C1
    Q --> C2
    C1 --> D["Fusão Híbrida<br/>Reciprocal Rank Fusion (k=60)"]
    C2 --> D
    D --> E["Cross-Encoder Reranker<br/>mmarco-mMiniLMv2 (Top-K)"]
    E --> F{"Guardrail<br/>Score ≥ 0,55?"}
    F -- "Não (Fora do Escopo)" --> G["Abstenção Segura<br/>(Zero Alucinação)"]
    F -- "Sim (Evidência Forte)" --> H["Geração Auditável<br/>LLM (.env) ou Extrativo Offline"]
    H --> I["Resposta + Citações [Fonte]<br/>+ Métricas Grounding"]
```

---

## Principais Resultados da Avaliação Quantitativa (45 Perguntas Curadas)

| Pergunta de Engenharia / Negócio | Evidência Empírica (Corpus Real — 220 Proposições / 1.005 Chunks) |
| :--- | :--- |
| **Q1 — Busca Híbrida + Reranker vs Isolados** | A **Busca Vetorial isolada** cai para **`66,7%` Hit@5 (`33,3%` em códigos exatos)**; a **Busca Híbrida + Cross-Encoder Reranker** alcança **`100,0%` Hit@5**, **`100,0%` Hit@3**, **`MRR@5 = 0,9444`** e **`NDCG@5 = 0,9587`** (+33,3 p.p. em Hit@5 sobre Vetorial). |
| **Q2 — Chunk Size & Top-K (Fidelidade vs Contexto)** | `chunk_size=600` (`1.005 chunks`) e `chunk_size=900` (`761 chunks`) com **`Top-K=5`** dominam a fronteira de Pareto: **`Citation Precision = 100,0%`**, **`Groundedness = 85,5%–86,2%`** usando apenas **`336–368 tokens`** (contra `602 tokens` em `Top-K=8`). |
| **Q3 — Guardrail contra Alucinação** | Separação limpa entre perguntas válidas (`score mín = 0,998`) e fora do escopo (`média = 0,033`). No limiar calibrado **$\tau = 0{,}55$**, o guardrail atinge **`100,0%` de bloqueio fora do escopo (`15/15`, incluindo lei estrangeira CCPA)** com **`0,0%` de falsa recusa (`30/30`)**. |

---

## 1. Auditoria do Corpus Legislativo e Chunking (`01_eda.ipynb`)

![Distribuição do Corpus Legislativo](reports/figures/01_eda_distribuicao_corpus_legislativo.png)
![Qualidade do Chunking e Tokens](reports/figures/02_eda_qualidade_chunking_tokens.png)
![Cobertura Temporal e Governança](reports/figures/03_eda_cobertura_temporal_autoria.png)

---

## 2. Benchmark de Retrievers, Chunking e Guardrail (`02_model.ipynb`)

### Comparativo Global de Retrieval (30 perguntas in-scope: 15 lexicais + 15 semânticas)

| Modo de Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR@5 | NDCG@5 | Latência Média (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vetorial Isolado (`FAISS`)** | 60,0% | 66,7% | 66,7% | 0,6333 | 0,6421 | 42,9 ms |
| **Híbrido (`BM25 + FAISS RRF`)** | 73,3% | 90,0% | 93,3% | 0,8194 | 0,8485 | 46,7 ms |
| **Híbrido + Cross-Encoder Reranker** | **90,0%** | **100,0%** | **100,0%** | **0,9444** | **0,9587** | 3.901,9 ms |
| **BM25 Isolado (Lexical)** | 100,0% | 100,0% | 100,0% | 1,0000 | 1,0000 | 46,7 ms |

> **Análise de Erros Transparente:** O domínio legislativo possui alta densidade de termos normativos e códigos (`PL`, `PLP`, `PEC`, `MPV`), onde o `BM25` brilha. Nos únicos 2 casos lexicais em que o Cross-Encoder não ficou em Rank #1 (ambos presentes no Top-5), houve troca entre `PL 15/2026` vs `PLP 15/2026` e `PL 10/2026` vs `PLP 10/2026`. Já a busca vetorial pura sozinha falhou em `66,7%` das consultas de código exato — comprovando que **RAG jurídico sem busca lexical é frágil**.

![Comparativo de Retrievers](reports/figures/04_eval_comparativo_retrievers.png)
![Trade-off de Chunking e Top-K](reports/figures/05_eval_chunking_topk_tradeoff.png)
![Calibração do Guardrail](reports/figures/06_eval_guardrail_calibracao.png)
![Latência vs Qualidade e Scorecard](reports/figures/07_eval_latencia_vs_qualidade_erros.png)

---

## 3. Estrutura do Repositório

```text
assistente-rag-auditavel/
├── .github/workflows/ci.yml           # CI em Python 3.11 rodando pytest -v
├── .env.example                       # Template opcional de API LLM (zero segredos)
├── data/
│   ├── raw/                           # Ignorado no Git (coleta bruta da API Câmara)
│   └── processed/
│       ├── corpus_documentos.jsonl    # Corpus oficial leve (1,02 MB < 2 MB) p/ Deploy Cloud
│       ├── corpus_metadata.json       # Estatísticas de governança do corpus
│       └── eval_dataset.json          # 45 perguntas curadas (lexical, semântica, fora escopo)
├── notebooks/
│   ├── 01_eda.ipynb                   # Auditoria do corpus, temas e chunking
│   └── 02_model.ipynb                 # Benchmark RAGAS-style, análise de erros e demo
├── reports/
│   ├── figures/                       # 7 figuras executivas 300 DPI (01 a 07)
│   └── rag_eval_metrics.json          # Métricas completas de retrieval, chunking e guardrail
├── src/
│   ├── config.py                      # Caminhos portáteis pathlib + limiar calibrado τ=0,55
│   ├── download_data.py               # Coleta portátil API Câmara v2 (truststore + retry)
│   ├── ingest_chunk.py                # Limpeza + chunking estruturado com metadados
│   ├── retriever.py                   # BM25 + FAISS + RRF + Cross-Encoder Reranker
│   ├── generator.py                   # Citações obrigatórias + guardrail + LLM/offline dual
│   ├── evaluate.py                    # Suíte RAGAS-style (Hit@K, MRR, NDCG, Grounding, ROC)
│   └── app.py                         # Aplicação Streamlit pronta para Deploy #1
├── tests/
│   └── test_pipeline.py               # Testes sintéticos (portabilidade, RAG, guardrail, app)
├── DECISOES.md                        # Decisões arquiteturais e achados empíricos
├── PLANO_EXECUCAO.md                  # Escopo e critérios de aceite
├── RELATORIO_ENTREGA.md               # Balanço final e roteiro de publicação/deploy
└── requirements.txt                   # Dependências fixadas (Python 3.11)
```

---

## 4. Como Executar Localmente e Fazer o Deploy Gratuito (Deploy #1)

### Execução Local
```bash
git clone https://github.com/tiago-kv/assistente-rag-auditavel.git
cd assistente-rag-auditavel
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt

# (Opcional) Recoletar proposições recentes da API da Câmara
python -m src.download_data --force
python -m src.ingest_chunk

# Rodar testes automatizados (sem rede, < 10s)
pytest -v

# Iniciar o Assistente RAG no navegador (modo offline ou com LLM_API_KEY no .env)
streamlit run src/app.py
```

### Deploy Gratuito no Streamlit Community Cloud
1. Suba o repositório para o GitHub (`tiago-kv/assistente-rag-auditavel`).
2. Acesse **[share.streamlit.io](https://share.streamlit.io)** → **New app**:
   - **Repository:** `tiago-kv/assistente-rag-auditavel`
   - **Branch:** `main`
   - **Main file path:** `src/app.py`
3. *(Opcional)* Em **Advanced settings → Secrets**, adicione `LLM_API_KEY = "sua_chave_groq_ou_openrouter"` se quiser habilitar o modo LLM em nuvem (sem essa variável, o app já funciona integralmente no modo demo extrativo auditável).
4. Clique em **Deploy** — o app lê `data/processed/corpus_documentos.jsonl` (1,02 MB), reconstrói o índice híbrido em memória com `@st.cache_resource` e disponibiliza a interface completa com citações expansíveis e painel de avaliação!
