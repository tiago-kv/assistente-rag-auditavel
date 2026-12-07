"""Limpeza textual, construção de dossiês estruturados e chunking com metadados auditáveis.

Transforma os registros brutos de ``data/raw/camara_proposicoes_raw.jsonl`` em:
- ``data/processed/corpus_documentos.jsonl``: dossiê consolidado por proposição;
- ``data/processed/corpus_chunks.jsonl``: chunks com overlap e metadados completos;
- ``data/processed/corpus_metadata.json``: estatísticas de governança do corpus.

Uso:
    python -m src.ingest_chunk
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
from typing import Any

from src.config import (
    CORPUS_CHUNKS_JSONL,
    CORPUS_DOCS_JSONL,
    CORPUS_METADATA_JSON,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_PROPOSICOES_JSONL,
)

_WHITESPACE_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")


def clean_text(text: str | None) -> str:
    """Remove HTML residual e normaliza espaços mantendo pontuação e siglas intactas."""
    if not text:
        return ""
    s = html.unescape(str(text))
    s = _HTML_TAG_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def build_document_record(raw_rec: dict[str, Any]) -> dict[str, Any]:
    """Monta dossiê textual estruturado e auditável a partir do registro bruto da API."""
    codigo = clean_text(raw_rec.get("codigo_proposicao"))
    sigla = clean_text(raw_rec.get("sigla_tipo"))
    data_apres = clean_text(raw_rec.get("data_apresentacao")) or f"{raw_rec.get('ano', '')}-01-01"
    ementa = clean_text(raw_rec.get("ementa"))
    ementa_det = clean_text(raw_rec.get("ementa_detalhada"))
    keywords = clean_text(raw_rec.get("keywords"))
    temas = [clean_text(t) for t in (raw_rec.get("temas") or []) if clean_text(t)]
    autores = [clean_text(a) for a in (raw_rec.get("autores") or []) if clean_text(a)]
    orgao = clean_text(raw_rec.get("orgao_atual")) or "Câmara dos Deputados"
    situacao = clean_text(raw_rec.get("situacao")) or "Em tramitação"
    regime = clean_text(raw_rec.get("regime"))
    despacho = clean_text(raw_rec.get("despacho_atual"))
    tramitacoes = raw_rec.get("tramitacoes") or []

    sections: list[tuple[str, str]] = []

    sec1_parts = [f"Proposição {codigo} (apresentada em {data_apres}).", f"Ementa: {ementa}"]
    if ementa_det and ementa_det.lower() != ementa.lower():
        sec1_parts.append(f"Detalhamento: {ementa_det}")
    if keywords:
        sec1_parts.append(f"Palavras-chave oficiais: {keywords}.")
    sections.append(("Ementa e Objeto", " ".join(sec1_parts)))

    sec2_parts = []
    if temas:
        sec2_parts.append(f"Temas legislativos: {', '.join(temas)}.")
    if autores:
        sec2_parts.append(f"Autoria: {', '.join(autores)}.")
    sec2_parts.append(f"Órgão atual: {orgao}. Situação: {situacao}.")
    if regime:
        sec2_parts.append(f"Regime de tramitação: {regime}.")
    if despacho:
        sec2_parts.append(f"Despacho vigente: {despacho}")
    sections.append(("Metadados e Situação", " ".join(sec2_parts)))

    if tramitacoes:
        tr_lines = []
        for tr in tramitacoes:
            d = clean_text(tr.get("data"))
            org = clean_text(tr.get("orgao"))
            desc = clean_text(tr.get("descricao"))
            desp = clean_text(tr.get("despacho"))
            line = f"[{d} | {org}] {desc}: {desp}".strip(" :")
            if line:
                tr_lines.append(line)
        if tr_lines:
            sections.append(("Tramitação Recente", " ".join(tr_lines)))

    texto_completo = "\n\n".join(f"{titulo}: {corpo}" for titulo, corpo in sections)

    return {
        "doc_id": str(raw_rec.get("doc_id")),
        "codigo_proposicao": codigo,
        "sigla_tipo": sigla,
        "numero": int(raw_rec.get("numero") or 0),
        "ano": int(raw_rec.get("ano") or 0),
        "data_apresentacao": data_apres,
        "temas": temas if temas else ["Geral"],
        "autores": autores if autores else ["Não informado"],
        "orgao_atual": orgao,
        "situacao": situacao,
        "url_oficial": clean_text(raw_rec.get("url_oficial")),
        "ementa": ementa,
        "secoes": [{"titulo": t, "conteudo": c} for t, c in sections],
        "texto_completo": texto_completo,
        "char_len": len(texto_completo),
        "token_est": len(texto_completo.split()),
    }


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Divide texto respeitando fronteiras de sentença com overlap controlado em caracteres."""
    if chunk_size < 120:
        raise ValueError("chunk_size deve ser >= 120 caracteres.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap deve satisfazer 0 <= chunk_overlap < chunk_size.")

    clean = clean_text(text)
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    # Quebra sentenças gigantes que ultrapassem chunk_size por palavras
    units: list[str] = []
    for sent in sentences:
        if len(sent) <= chunk_size:
            units.append(sent)
        else:
            words = sent.split()
            buf: list[str] = []
            buf_len = 0
            for w in words:
                add_len = len(w) + (1 if buf else 0)
                if buf and buf_len + add_len > chunk_size:
                    units.append(" ".join(buf))
                    buf = [w]
                    buf_len = len(w)
                else:
                    buf.append(w)
                    buf_len += add_len
            if buf:
                units.append(" ".join(buf))

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for u in units:
        add_len = len(u) + (1 if cur else 0)
        if cur and cur_len + add_len > chunk_size:
            chunks.append(" ".join(cur))
            # Constrói overlap mantendo as últimas unidades até atingir chunk_overlap
            ov: list[str] = []
            ov_len = 0
            for prev_u in reversed(cur):
                if ov_len + len(prev_u) + (1 if ov else 0) <= chunk_overlap:
                    ov.insert(0, prev_u)
                    ov_len += len(prev_u) + (1 if len(ov) > 1 else 0)
                else:
                    break
            cur = ov + [u]
            cur_len = len(" ".join(cur))
        else:
            cur.append(u)
            cur_len += add_len

    if cur:
        last_chunk = " ".join(cur)
        if not chunks or last_chunk != chunks[-1]:
            chunks.append(last_chunk)

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Aplica chunking estruturado com prefixo contextual e metadados auditáveis em cada chunk."""
    all_chunks: list[dict[str, Any]] = []

    for doc in documents:
        tema_principal = (doc.get("temas") or ["Geral"])[0]
        header = f"[{doc['codigo_proposicao']} | {tema_principal} | {doc['data_apresentacao']}]"
        raw_pieces: list[tuple[str, str]] = []

        secoes = doc.get("secoes")
        if secoes:
            for sec in secoes:
                sec_title = str(sec.get("titulo") or "Conteúdo")
                sec_text = str(sec.get("conteudo") or "")
                for part in _split_text_with_overlap(sec_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                    raw_pieces.append((sec_title, part))
        else:
            for part in _split_text_with_overlap(
                str(doc.get("texto_completo") or ""), chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ):
                raw_pieces.append(("Documento", part))

        total_c = len(raw_pieces)
        for idx, (sec_title, body) in enumerate(raw_pieces, start=1):
            contextual_text = f"{header} ({sec_title}) {body}"
            all_chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}_c{idx:02d}",
                    "doc_id": str(doc["doc_id"]),
                    "codigo_proposicao": doc["codigo_proposicao"],
                    "sigla_tipo": doc["sigla_tipo"],
                    "ano": int(doc["ano"]),
                    "data_apresentacao": doc["data_apresentacao"],
                    "temas": doc.get("temas") or ["Geral"],
                    "tema_principal": tema_principal,
                    "autores": doc.get("autores") or ["Não informado"],
                    "orgao_atual": doc.get("orgao_atual") or "",
                    "situacao": doc.get("situacao") or "",
                    "url_oficial": doc.get("url_oficial") or "",
                    "secao": sec_title,
                    "chunk_index": idx,
                    "total_chunks": total_c,
                    "texto_puro": body,
                    "texto": contextual_text,
                    "char_len": len(contextual_text),
                    "token_est": len(contextual_text.split()),
                }
            )

    return all_chunks


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lê arquivo JSONL UTF-8 para lista de dicionários."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict[str, Any]], path: Path) -> Path:
    """Salva lista de dicionários em JSONL UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def load_or_build_chunks(
    docs_path: Path = CORPUS_DOCS_JSONL,
    chunks_path: Path = CORPUS_CHUNKS_JSONL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Carrega documentos e chunks (gerando chunks em memória a partir dos docs se não existir em disco)."""
    docs = load_jsonl(docs_path)
    if chunks_path.exists():
        chunks = load_jsonl(chunks_path)
        if chunks:
            return docs, chunks
    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return docs, chunks


def build_processed_corpus(
    raw_jsonl: Path = RAW_PROPOSICOES_JSONL,
    docs_out: Path = CORPUS_DOCS_JSONL,
    chunks_out: Path = CORPUS_CHUNKS_JSONL,
    meta_out: Path = CORPUS_METADATA_JSON,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pipeline completo: data/raw -> documentos estruturados -> chunks auditáveis em data/processed/."""
    if not raw_jsonl.exists():
        raise FileNotFoundError(
            f"Corpus bruto não encontrado: {raw_jsonl.name}. Execute 'python -m src.download_data' primeiro."
        )

    raw_records = load_jsonl(raw_jsonl)
    documents = [build_document_record(r) for r in raw_records]
    chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    save_jsonl(documents, docs_out)
    save_jsonl(chunks, chunks_out)

    meta = {
        "gerado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "total_documentos": len(documents),
        "total_chunks": len(chunks),
        "media_chunks_por_doc": round(len(chunks) / max(1, len(documents)), 2),
        "media_tokens_por_chunk": round(sum(c["token_est"] for c in chunks) / max(1, len(chunks)), 1),
        "tamanho_docs_kb": round(docs_out.stat().st_size / 1024.0, 2),
        "tamanho_chunks_kb": round(chunks_out.stat().st_size / 1024.0, 2),
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return documents, chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Processa corpus bruto em dossiês e chunks auditáveis.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    docs, chunks = build_processed_corpus(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    print(
        f"Ingestão concluída: {len(docs)} documentos -> {len(chunks)} chunks "
        f"(docs={CORPUS_DOCS_JSONL.stat().st_size/1024:.1f} KB, "
        f"chunks={CORPUS_CHUNKS_JSONL.stat().st_size/1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
