# Registro de Decisões Técnicas — Assistente RAG Auditável (LegalTech / Câmara dos Deputados)

Este documento registra as escolhas de arquitetura de IA, NLP/RAG, avaliação quantitativa e deploy gratuito para defesa técnica em entrevistas.

---

## 1. Escolha da Fonte Pública Oficial (API Câmara dos Deputados v2)
- **Decisão:** Utilizar a **API REST v2 de Dados Abertos da Câmara dos Deputados** (`dadosabertos.camara.leg.br/api/v2/proposicoes`) enriquecida com `/temas`, `/autores` e `/tramitacoes` em vez de raspagem de PDFs brutos.
- **Por quê:** Garante ingestão 100% estruturada, reproduzível, sem autenticação/CAPTCHA e com metadados jurídicos ricos (`codigo_proposicao`, `data_apresentacao`, `sigla_tipo`, `temas`, `autores`, `url_oficial`) indispensáveis para citações auditáveis `[Fonte: ID | Data | Chunk]`. Além disso, o domínio legislativo combina siglas/números exatos (onde BM25 brilha) com consultas conceituais em linguagem natural (onde busca vetorial brilha), tornando o benchmark de Busca Híbrida genuinamente informativo.

## 2. Arquitetura Dual de Geração (Cloud LLM via `.env` + Fallback Extrativo Local)
- **Decisão:** Implementar suporte opcional a APIs gratuitas compatíveis com OpenAI Chat Completions (Groq / OpenRouter / Gemini via `LLM_API_KEY` em `.env`) com **modo extrativo auditável determinístico local** como padrão quando não há chave configurada.
- **Por quê:** Elimina dependência de chave paga para reprodutibilidade científica, execução dos notebooks, CI (`pytest`) e demonstração pública no Streamlit Community Cloud, mantendo exatamente o mesmo contrato de citações obrigatórias e guardrail de abstenção nos dois modos.

## 3. Governança Git e Deploy Gratuito (Streamlit Cloud / HF Spaces)
- **Decisão:** Bloquear `.venv/`, `.env`, `data/raw/*` e índices vetoriais binários (`*.faiss`, `data/processed/index/`) no `.gitignore`, versionando apenas o corpus tratado leve em `data/processed/` (< 2 MB).
- **Por quê:** Mantém o repositório leve e seguro, enquanto o `src/app.py` reconstrói e cacheia automaticamente o índice híbrido (`@st.cache_resource`) no startup da nuvem a partir do corpus leve versionado.
