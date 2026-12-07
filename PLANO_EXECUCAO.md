# Plano de Execução — Assistente RAG Auditável (Proposições Legislativas — Câmara dos Deputados)

## 1. Problema de Negócio e Escopo
- **Área:** LegalTech / GovTech — Inteligência Legislativa e Compliance Regulatório.
- **Problema:** Equipes jurídicas, de compliance, relações institucionais e jornalismo de dados precisam consultar rapidamente projetos de lei (PL, PLP, PEC, MPV), impactos temáticos e tramitações oficiais sem risco de **alucinação** de LLMs genéricos.
- **Solução:** Assistente **RAG Auditável** com:
  1. **Citações obrigatórias** por documento, data e trecho (`[Fonte: SIGLA NUM/ANO | YYYY-MM-DD | Chunk k]`);
  2. **Busca Híbrida** (**BM25 lexical** + **Embeddings Vetoriais densos em FAISS**) combinada por **Reciprocal Rank Fusion (RRF)**;
  3. **Cross-Encoder Reranker** local em CPU para reordenar os Top-K candidatos com atenção cruzada `(pergunta, trecho)`;
  4. **Guardrail de Abstenção** determinístico que recusa perguntas sem suporte documental suficiente (*"Não encontrei evidência suficiente nos documentos oficiais indexados..."*);
  5. **Arquitetura Dual de Geração:** API LLM gratuita em nuvem (Groq / OpenRouter / Gemini via `.env`) quando `LLM_API_KEY` estiver configurada + **modo extrativo auditável local (100% offline, sem chave)** para execução determinística de notebooks, testes CI e demo pública;
  6. **Deploy #1 pronto para produção gratuita:** app interativo em **Streamlit** (`src/app.py`) compatível com **Streamlit Community Cloud** e **Hugging Face Spaces**.

---

## 2. As 3 Perguntas de Negócio / Engenharia
1. **Pergunta 1 (Qualidade de Retrieval):** Quanto a **Busca Híbrida (BM25 + Vetorial via RRF) + Cross-Encoder Reranker** supera o **BM25 isolado** e a **Busca Vetorial isolada** em **Hit Rate@5**, **MRR@5** e **NDCG@5** em consultas jurídicas mistas (siglas/números exatos + perguntas semânticas parafraseadas)?
2. **Pergunta 2 (Trade-off de Chunking & Contexto):** Qual combinação de **tamanho de chunk (`chunk_size` / `overlap`)** e **Top-K** maximiza a fidelidade das evidências (*Grounding / Faithfulness*) e a precisão das citações (*Citation Precision*) sem diluir o contexto relevante?
3. **Pergunta 3 (Proteção contra Alucinação):** O **guardrail de abstenção** baseado no score calibrado do reranker + cobertura lexical/semântica consegue bloquear perguntas **fora do escopo da base** (ex.: receitas culinárias, esportes, legislação estrangeira ou fatos inexistentes no corpus) com alta taxa de recusa correta (**Out-of-Scope Abstention Rate**) sem sacrificar respostas válidas (**False Refusal Rate**)?

---

## 3. Fonte Pública Oficial Escolhida
- **API de Dados Abertos da Câmara dos Deputados (v2):** `https://dadosabertos.camara.leg.br/api/v2/` (JSON REST oficial, sem autenticação, estável e versionada).
- **Recorte do Corpus Real (`src/download_data.py`):**
  - Coleta de **~200 a 300 proposições reais recentes** (`PL`, `PLP`, `PEC`, `MPV` de 2023–2026) com ementa, ementa detalhada, temas oficiais (`/temas`), autores (`/autores`), órgão atual, situação, despacho e histórico recente de tramitações (`/tramitacoes`) consolidados em dossiês textuais estruturados.
  - Persistência bruta em `data/raw/` (ignorada no Git) e corpus tratado leve em `data/processed/corpus_documentos.jsonl` e `data/processed/corpus_chunks.jsonl` (< 2 MB, versionável para permitir o boot imediato do app no Streamlit Community Cloud sem dependência externa no startup).

---

## 4. Estratégia de Chunking, Indexação e Avaliação (Estilo RAGAS)
- **Chunking Semântico/Estruturado (`src/ingest_chunk.py`):**
  - Preserva cabeçalho contextual do documento em cada chunk (`[PLP 68/2024 | Tributação | 2024-04-25]`) evitando chunks órfãos sem referência da norma.
  - Quebra respeitando fronteiras de seção/parágrafo/sentença com `chunk_size` configurável (estudo comparativo entre `350`, `600` e `900` caracteres com `overlap` proporcional).
  - Metadados preservados por chunk: `chunk_id`, `doc_id`, `codigo_proposicao`, `sigla_tipo`, `ano`, `data_apresentacao`, `temas`, `autores`, `orgao_atual`, `situacao`, `url_oficial`, `chunk_index`, `total_chunks`.
- **Pipeline de Retrieval (`src/retriever.py`):**
  - Lexical: `BM25Okapi` (`rank-bm25`) com tokenização normalizada para português (preservando códigos como `PLP 68/2024`, `IBS`, `LGPD`, `SUS`).
  - Vetorial: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d em CPU) + `FAISS IndexFlatIP` sobre vetores L2-normalizados (= similaridade de cosseno), com fallback automático para produto escalar NumPy.
  - Fusão: **Reciprocal Rank Fusion (RRF, $k=60$)** combinando rankings de BM25 e FAISS.
  - Reranking: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilíngue com forte suporte ao português) com calibração sigmoide para `[0, 1]`.
- **Avaliação Quantitativa (`src/evaluate.py`):**
  - Dataset curado de avaliação (`data/processed/eval_dataset.json`) construído a partir do corpus real com 3 perfis de perguntas:
    1. **Factuais / Lexicais** (códigos exatos, siglas, números de proposição);
    2. **Semânticas / Multi-trecho** (linguagem natural parafraseada sem repetir o código da proposição);
    3. **Fora do Escopo (Out-of-Scope / Adversariais)** para auditar o guardrail de abstenção.
  - Métricas: `Hit Rate@1/3/5`, `MRR@5`, `NDCG@5`, `Citation Precision`, `Groundedness (Faithfulness)`, `Out-of-Scope Abstention Rate` e `False Refusal Rate`.

---

## 5. Etapas de Execução e Critérios de Aceite
- **Etapa 1 (Papel 1 — Arquitetura):** Estrutura de diretórios, `.gitignore`, `.env.example`, `PLANO_EXECUCAO.md`, `DECISOES.md`, `requirements.txt`, `README.md` e commit inicial limpo na `main`.
- **Etapa 2 (Papel 2a — Ambiente & Ingestão):** `.venv` Python 3.11 + kernel `rag-venv`, coleta real via API Câmara v2 em `data/raw/`, chunking auditável em `data/processed/` (< 2 MB) e execução completa de `notebooks/01_eda.ipynb` com 3 figuras em `reports/figures/`.
- **Etapa 3 (Papel 2b — Retrieval, Reranker, Geração & Avaliação):** `src/retriever.py`, `src/generator.py`, `src/evaluate.py`, execução completa de `notebooks/02_model.ipynb` comparando os 4 retrievers, estudo de sensibilidade de chunk/top-k, auditoria de guardrail e figuras `04`–`07` em `reports/figures/`.
- **Etapa 4 (Papel 3 — App Streamlit, QA & CI):** `src/app.py` (Streamlit pronto para Cloud), `tests/test_pipeline.py` (corpus sintético + anti-alucinação + portabilidade + import do app) passando 100% no `pytest -v`, `.github/workflows/ci.yml` em Python 3.11.
- **Etapa 5 (Papel 3 — Documentação & Auditoria Final):** `README.md` executivo de portfólio, `DECISOES.md` consolidado, `RELATORIO_ENTREGA.md` com roteiro do Deploy #1 e auditoria Git limpa (sem `.venv`, `.env`, `data/raw/*`, índices binários ou caminhos locais).
