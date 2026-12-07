# Registro de Decisões Técnicas — Assistente RAG Auditável (LegalTech / Câmara dos Deputados)

Este documento registra as escolhas de arquitetura de IA, NLP/RAG, avaliação quantitativa e deploy gratuito para defesa técnica em entrevistas.

---

## 1. Escolha da Fonte Pública Oficial (API Câmara dos Deputados v2)
- **Decisão:** Utilizar a **API REST v2 de Dados Abertos da Câmara dos Deputados** (`dadosabertos.camara.leg.br/api/v2/proposicoes`) enriquecida com `/temas`, `/autores` e `/tramitacoes`, coletando **220 proposições reais recentes** estratificadas (`PL: 110`, `PLP: 40`, `PEC: 35`, `MPV: 35`).
- **Por quê:** Ingestão 100% estruturada, reproduzível, sem autenticação/CAPTCHA e com metadados oficiais (`codigo_proposicao`, `data_apresentacao`, `temas`, `autores`, `url_oficial`) que permitem citações rastreáveis `[Fonte: ID | Data | Chunk N]`. O domínio legislativo mistura códigos/siglas exatas com perguntas semânticas conceituais, criando um laboratório realista para Busca Híbrida.

## 2. Chunking Semântico-Estrutural com Prefixo Contextual (Sem Chunks Órfãos)
- **Decisão:** Organizar cada proposição em 3 seções (*Ementa e Objeto*, *Metadados e Situação*, *Tramitação Recente*) e injetar um cabeçalho contextual `[CODIGO | TEMA | DATA] (SEÇÃO)` em cada chunk (padrão `chunk_size=600`, `overlap=120` → **1.005 chunks**, mediana `70 tokens/chunk`).
- **Evidência empírica (Pergunta 2):** O sweep entre `chunk_size ∈ {350, 600, 900}` × `top_k ∈ {3, 5, 8}` mostrou que `350` infla o índice em +68% (`1.688` chunks) com menor fidelidade (`83,1%–84,7%`), enquanto `600` (`335,6 tokens` em `K=5`, `Groundedness 85,5%`) e `900` (`367,6 tokens` em `K=5`, `MRR 96,1%`, `Groundedness 86,2%`) dominam a fronteira de Pareto. Subir para `K=8` aumenta o custo de contexto em +64% (`601,6 tokens`) para um ganho marginal de apenas `+0,8 p.p.`.

## 3. Busca Híbrida (BM25 + FAISS RRF) + Cross-Encoder Reranker (Pergunta 1)
- **Decisão:** Combinar **BM25Okapi** (tokenização PT-BR sem acentos preservando códigos como `plp` e `68/2024`) + **Embeddings Multilíngues** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384-d em CPU com `FAISS IndexFlatIP` normalizado L2) via **Reciprocal Rank Fusion ($k=60$)** + **Cross-Encoder multilíngue** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).
- **Achados empíricos e análise de erros honesta:**
  - **Vetorial isolado falha em códigos jurídicos:** atingiu apenas **`33,3%` de Hit@5 (`MRR 0,300`)** nas consultas lexicais (e `66,7%` geral), pois embeddings densos confundem proposições de números distintos no mesmo tema.
  - **Híbrido (RRF) + Reranker corrige o problema:** elevou `Hit@5` de `66,7%` → **`100,0%`**, `MRR@5` de `0,633` → **`0,9444`** e `NDCG@5` de `0,642` → **`0,9587`**.
  - **Trade-off de latência e diagnóstico dos 3 erros de Rank #1:** em CPU, `BM25` e `Hybrid RRF` levam `~47 ms/query`, enquanto o Cross-Encoder eleva a latência para `~3,9 s/query` (20 pares). Nos 2 únicos casos lexicais em que o Cross-Encoder não ficou em Rank #1 (ambos presentes no Top-5), houve troca entre `PL 15/2026` vs `PLP 15/2026` e `PL 10/2026` vs `PLP 10/2026` — evidenciando o valor de manter BM25 na primeira etapa e, em evolução futura, rotear códigos detectados por regex diretamente para filtro exato de metadados.

## 4. Calibração Empírica do Guardrail contra Alucinação (Pergunta 3)
- **Decisão:** Calibrar o limiar sigmoide do Cross-Encoder de `0,35` (inicial) para **`0,55`** (`DEFAULT_MIN_RERANK_SCORE=0.55` em `src/config.py` e `.env.example`), combinado a suporte mínimo vetorial/léxico.
- **Por quê:** Nas 45 perguntas avaliadas, as 30 perguntas válidas (*in-scope*) obtiveram scores entre **`0,9980` e `1,0000`** (`média 0,9997`), enquanto 14 das 15 perguntas fora do escopo ficaram abaixo de **`0,008`**. O único caso adversarial limítrofe — legislação estrangeira (*California Consumer Privacy Act — CCPA*) — atingiu `0,464`. Subir o limiar calibrado para **`0,55`** bloqueou **100,0% (`15/15`) das perguntas fora do escopo** mantendo **0,0% (`0/30`) de falsa recusa** (`100,0%` de acurácia balanceada).

## 5. Arquitetura Dual de Geração e Governança para Deploy Gratuito (Deploy #1)
- **Decisão:** Suporte opcional a APIs gratuitas compatíveis com OpenAI Chat Completions (Groq / OpenRouter / Gemini via `.env`) + **fallback extrativo auditável determinístico offline** como padrão sem chave; `.gitignore` bloqueia `.venv/`, `.env`, `data/raw/*`, `data/processed/index/` (`*.faiss`) e `corpus_chunks.jsonl`, versionando apenas `data/processed/corpus_documentos.jsonl` (**1,02 MB < 2 MB**).
- **Por quê:** Permite que `src/app.py` (Streamlit) suba diretamente no **Streamlit Community Cloud** ou **Hugging Face Spaces** sem segredos obrigatórios e sem arquivos binários pesados no Git, reconstruindo e cacheando o índice híbrido em memória via `@st.cache_resource` no startup.
