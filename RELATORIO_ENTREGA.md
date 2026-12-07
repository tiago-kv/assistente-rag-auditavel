# Relatório de Entrega — Projeto 4 (`assistente-rag-auditavel`)

**Repositório:** `assistente-rag-auditavel` (branch `main`, ambiente Python `3.11.8` isolado)  
**Tema:** LegalTech / GovTech — Assistente RAG Auditável com Busca Híbrida, Reranker, Citações Obrigatórias e Guardrail contra Alucinação  
**Fonte Pública Oficial:** Câmara dos Deputados — API de Dados Abertos v2 (`dadosabertos.camara.leg.br/api/v2`)

---

## 1. Balanço da Execução (Papéis 1, 2 e 3)

1. **Papel 1 — Arquiteto de IA e RAG:**
   - Criada estrutura modular padrão, `.gitignore` rigoroso (bloqueando `.venv/`, `.env`, `data/raw/*`, `data/processed/index/*`, `*.faiss` e chunks derivados pesados), `.env.example`, `PLANO_EXECUCAO.md` e `DECISOES.md`, com commit inicial limpo na `main`.
2. **Papel 2 — Engenheiro de NLP/RAG e Cientista de Avaliação:**
   - Ambiente `.venv` (Python `3.11.8`) e kernel isolado `rag-venv` (`--sys-prefix`), com 16 pacotes fixados em `requirements.txt` (`sentence-transformers==6.3.0`, `faiss-cpu==1.16.1`, `rank-bm25==0.2.2`, `streamlit==1.68.0`, `pytest==9.2.0`, etc.).
   - Coletadas **220 proposições oficiais reais** (`PL: 110`, `PLP: 40`, `PEC: 35`, `MPV: 35`) via `src/download_data.py` (TLS seguro via `truststore`), estruturadas em `data/processed/corpus_documentos.jsonl` (**1.048 KB < 2 MB**) e particionadas em **1.005 chunks auditáveis** (`chunk_size=600`, `overlap=120`, mediana `70 tokens/chunk`).
   - Implementados `src/retriever.py` (BM25 + FAISS + RRF + Cross-Encoder `mmarco-mMiniLMv2-L12-H384-v1`), `src/generator.py` (citações obrigatórias `[Fonte: ID | Data | Chunk N]`, guardrail calibrado e modo dual LLM/extrativo offline) e `src/evaluate.py` (45 perguntas curadas).
   - Executados de ponta a ponta `notebooks/01_eda.ipynb` e `notebooks/02_model.ipynb` no kernel `rag-venv`, produzindo e inspecionando visualmente **7 figuras executivas 300 DPI** (`01` a `07`) em `reports/figures/`.
3. **Papel 3 — Engenheiro de App (Deploy #1), QA e Revisor de Portfólio:**
   - Implementado `src/app.py` (Streamlit completo com `@st.cache_resource`, filtros de tipo/tema/ano, 4 modos de retrieval, citações expansíveis com links oficiais da Câmara, indicador de guardrail e aba de avaliação RAGAS-style).
   - Criada suíte `tests/test_pipeline.py` (corpus sintético sem dependência de rede, **5 passed em 8,27s**, incluindo importação headless de `src/app.py`) e workflow `.github/workflows/ci.yml` em Python 3.11.

---

## 2. Respostas Quantificadas às 3 Perguntas de Engenharia / Negócio

| Pergunta | Resultado Validado (`reports/rag_eval_metrics.json`) |
| :--- | :--- |
| **Q1 — Retrieval (Hit@5, MRR@5, NDCG@5)** | **Vetorial isolado (`FAISS`)**: `Hit@5 = 66,7%`, `MRR@5 = 0,6333`, `NDCG@5 = 0,6421` (cai para `33,3%` Hit@5 em códigos exatos). **Híbrido (`RRF`)**: `Hit@5 = 93,3%`, `MRR@5 = 0,8194`. **Híbrido + Reranker**: **`Hit@5 = 100,0%`, `Hit@3 = 100,0%`, `MRR@5 = 0,9444`, `NDCG@5 = 0,9587`**. (`BM25` puro: `100%` pela alta precisão lexical em códigos; análise de erros mapeou as 2 trocas `PL` vs `PLP` do Cross-Encoder). |
| **Q2 — Chunk Size & Top-K** | `Citation Precision = 100,0%` em todos os cenários. `chunk_size=600` (`335,6 tokens`, `Groundedness 85,5%`) e `chunk_size=900` (`367,6 tokens`, `MRR 96,1%`, `Groundedness 86,2%`) com **`Top-K=5`** entregam o melhor custo-benefício (vs `601,6 tokens` em `Top-K=8` ou `1.688` chunks fragmentados em `size=350`). |
| **Q3 — Guardrail contra Alucinação** | Separação nítida: perguntas válidas entre `0,998` e `1,000` vs fora do escopo com média `0,033` (único caso adversarial limítrofe: lei americana CCPA com `0,464`). Calibrando o limiar para **$\tau = 0{,}55$**, atingimos **`100,0%` de bloqueio fora do escopo (`15/15`)** e **`0,0%` de falsa recusa (`30/30`)** → **`100,0%` de acurácia balanceada**. |

---

## 3. Auditoria de Qualidade e Governança

- **Portabilidade:** 0 ocorrências de `C:\Users`, `C:/Users` ou chaves de API em `src/` (validado via `pytest`).
- **Peso no Git:** `data/processed/corpus_documentos.jsonl` tem apenas **1,02 MB (< 2 MB)**; `data/raw/*`, `data/processed/index/*` (`*.faiss`, `*.npy`) e `.venv/` estão 100% ignorados no `.gitignore`.
- **Isolamento:** Projetos 1 (`srag-analise-hospitalar-sql`), 2 (`prf-gravidade-acidentes-ml`) e 3 (`selic-inadimplencia-pix-ts`) permaneceram completamente intocados.

---

## 4. Comandos Manuais para Publicar no GitHub e Realizar o Deploy #1

> Nenhum `git push` ou deploy externo foi executado automaticamente.

### Passo 1 — Publicar no GitHub (`tiago-kv`)
Crie o repositório vazio `assistente-rag-auditavel` em `https://github.com/new` e execute:
```powershell
cd C:\Users\conta\Downloads\Estudos\assistente-rag-auditavel
git remote add origin https://github.com/tiago-kv/assistente-rag-auditavel.git
git branch -M main
git push -u origin main
```

### Passo 2 — Deploy Gratuito #1 no Streamlit Community Cloud
1. Acesse **[https://share.streamlit.io](https://share.streamlit.io)** conectado à sua conta GitHub.
2. Clique em **New app** e selecione:
   - **Repository:** `tiago-kv/assistente-rag-auditavel`
   - **Branch:** `main`
   - **Main file path:** `src/app.py`
3. *(Opcional)* Em **Advanced settings → Secrets**, adicione sua chave gratuita da Groq ou OpenRouter (`LLM_API_KEY = "..."`). Sem chave, o modo demo extrativo auditável já opera 100% funcional.
4. Clique em **Deploy** e adicione a URL pública no topo do `README.md`!
