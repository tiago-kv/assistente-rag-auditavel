"""Coleta portátil de proposições legislativas oficiais via API da Câmara dos Deputados v2.

Coleta proposições reais recentes (PL, PLP, PEC, MPV) com ementa, detalhamento,
temas oficiais, autoria e histórico recente de tramitações para formar um corpus
jurídico-legislativo rico e 100% auditável.

Uso:
    python -m src.download_data
    python -m src.download_data --force --target-docs 220
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
import truststore
from urllib3.util.retry import Retry

from src.config import (
    CAMARA_API_BASE,
    CAMARA_FICHA_URL,
    DOWNLOAD_METADATA_JSON,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    RAW_PROPOSICOES_JSONL,
)

truststore.inject_into_ssl()

# Alvo estratificado por tipo de proposição para cobertura legislativa diversa
DEFAULT_QUOTAS: dict[str, int] = {
    "PL": 110,
    "PLP": 40,
    "PEC": 35,
    "MPV": 35,
}
DEFAULT_YEARS: tuple[int, ...] = (2023, 2024, 2025, 2026)


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "Accept": "application/json",
            "User-Agent": "assistente-rag-auditavel/1.0 (portfolio-open-data)",
        }
    )
    return session


def _get_json(session: requests.Session, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = session.get(url, params=params, timeout=25)
    resp.raise_for_status()
    return resp.json()


def _list_proposicoes_by_type(
    session: requests.Session,
    sigla_tipo: str,
    quota: int,
    years: tuple[int, ...] = DEFAULT_YEARS,
) -> list[dict[str, Any]]:
    """Lista proposições recentes de um tipo legislativo priorizando ementas substanciais."""
    collected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    page = 1
    max_pages = 5

    while len(collected) < quota and page <= max_pages:
        params: list[tuple[str, Any]] = [
            ("siglaTipo", sigla_tipo),
            ("itens", 100),
            ("pagina", page),
            ("ordem", "DESC"),
            ("ordenarPor", "ano"),
        ]
        for y in years:
            params.append(("ano", y))

        resp = session.get(f"{CAMARA_API_BASE}/proposicoes", params=params, timeout=25)
        resp.raise_for_status()
        dados = resp.json().get("dados", [])
        if not dados:
            break

        for item in dados:
            pid = int(item["id"])
            ementa = str(item.get("ementa") or "").strip()
            if pid in seen_ids or len(ementa) < 70:
                continue
            seen_ids.add(pid)
            collected.append(item)
            if len(collected) >= quota:
                break

        page += 1

    return collected


def _enrich_proposicao(session: requests.Session, base_item: dict[str, Any]) -> dict[str, Any] | None:
    """Busca detalhe, temas, autores e tramitações recentes de uma proposição."""
    pid = int(base_item["id"])
    try:
        detalhe = _get_json(session, f"{CAMARA_API_BASE}/proposicoes/{pid}").get("dados", {})
        temas_raw = _get_json(session, f"{CAMARA_API_BASE}/proposicoes/{pid}/temas").get("dados", [])
        autores_raw = _get_json(session, f"{CAMARA_API_BASE}/proposicoes/{pid}/autores").get("dados", [])
        tram_raw = _get_json(session, f"{CAMARA_API_BASE}/proposicoes/{pid}/tramitacoes").get("dados", [])
    except Exception:
        return None

    sigla = str(detalhe.get("siglaTipo") or base_item.get("siglaTipo") or "").strip()
    numero = detalhe.get("numero") or base_item.get("numero")
    ano = detalhe.get("ano") or base_item.get("ano")
    codigo = f"{sigla} {numero}/{ano}"

    status = detalhe.get("statusProposicao") or {}
    temas = sorted({str(t.get("tema", "")).strip() for t in temas_raw if t.get("tema")})
    autores = []
    for a in autores_raw:
        nome = str(a.get("nome") or "").strip()
        tipo_a = str(a.get("tipo") or "").strip()
        if nome and nome not in autores:
            autores.append(f"{nome} ({tipo_a})" if tipo_a else nome)
        if len(autores) >= 5:
            break

    # Mantém as 6 tramitações mais recentes com texto informativo
    tram_sorted = sorted(
        tram_raw,
        key=lambda x: str(x.get("dataHora") or ""),
        reverse=True,
    )
    tramitacoes: list[dict[str, str]] = []
    seen_desp: set[str] = set()
    for tr in tram_sorted:
        desp = str(tr.get("despacho") or "").strip()
        desc = str(tr.get("descricaoTramitacao") or "").strip()
        data_h = str(tr.get("dataHora") or "")[:10]
        orgao = str(tr.get("siglaOrgao") or "").strip()
        key = f"{data_h}|{desc}|{desp[:60]}"
        if key in seen_desp or (not desp and not desc):
            continue
        seen_desp.add(key)
        tramitacoes.append(
            {
                "data": data_h,
                "orgao": orgao,
                "descricao": desc,
                "despacho": desp,
            }
        )
        if len(tramitacoes) >= 6:
            break

    data_apres = str(detalhe.get("dataApresentacao") or "")[:10]
    if not data_apres and tramitacoes:
        data_apres = tramitacoes[-1]["data"]

    return {
        "doc_id": str(pid),
        "codigo_proposicao": codigo,
        "sigla_tipo": sigla,
        "numero": int(numero) if numero is not None else 0,
        "ano": int(ano) if ano is not None else 0,
        "data_apresentacao": data_apres,
        "ementa": str(detalhe.get("ementa") or base_item.get("ementa") or "").strip(),
        "ementa_detalhada": str(detalhe.get("ementaDetalhada") or "").strip(),
        "keywords": str(detalhe.get("keywords") or "").strip(),
        "temas": temas,
        "autores": autores,
        "orgao_atual": str(status.get("siglaOrgao") or "").strip(),
        "situacao": str(status.get("descricaoSituacao") or "").strip(),
        "regime": str(status.get("regime") or "").strip(),
        "despacho_atual": str(status.get("despacho") or "").strip(),
        "data_ultima_tramitacao": str(status.get("dataHora") or "")[:10],
        "url_inteiro_teor": str(detalhe.get("urlInteiroTeor") or "").strip(),
        "url_oficial": CAMARA_FICHA_URL.format(doc_id=pid),
        "tramitacoes": tramitacoes,
    }


def download_camara_corpus(
    out_jsonl: Path = RAW_PROPOSICOES_JSONL,
    metadata_path: Path = DOWNLOAD_METADATA_JSON,
    quotas: dict[str, int] | None = None,
    force: bool = False,
    max_workers: int = 8,
) -> Path:
    """Baixa e persiste o corpus legislativo bruto em data/raw/ com metadados da coleta."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists() and not force:
        return out_jsonl

    t0 = time.perf_counter()
    active_quotas = quotas or DEFAULT_QUOTAS
    session = _build_session()

    candidates: list[dict[str, Any]] = []
    for sigla, q in active_quotas.items():
        listed = _list_proposicoes_by_type(session, sigla_tipo=sigla, quota=q)
        candidates.extend(listed)

    enriched: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_enrich_proposicao, session, item) for item in candidates]
        for fut in as_completed(futures):
            rec = fut.result()
            if rec is not None and len(rec["ementa"]) >= 60:
                enriched.append(rec)

    # Ordenação determinística por data e ID para reprodutibilidade
    enriched.sort(key=lambda r: (r["data_apresentacao"], r["sigla_tipo"], int(r["doc_id"])))

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in enriched:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_type: dict[str, int] = {}
    for rec in enriched:
        by_type[rec["sigla_tipo"]] = by_type.get(rec["sigla_tipo"], 0) + 1

    meta = {
        "fonte": "Câmara dos Deputados — API de Dados Abertos v2",
        "endpoint_base": CAMARA_API_BASE,
        "coletado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duracao_segundos": round(time.perf_counter() - t0, 2),
        "total_documentos": len(enriched),
        "distribuicao_tipo": by_type,
        "periodo_apresentacao": {
            "inicio": min((r["data_apresentacao"] for r in enriched if r["data_apresentacao"]), default=""),
            "fim": max((r["data_apresentacao"] for r in enriched if r["data_apresentacao"]), default=""),
        },
        "tamanho_kb": round(out_jsonl.stat().st_size / 1024.0, 2),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Coleta corpus legislativo oficial da Câmara dos Deputados.")
    parser.add_argument("--force", action="store_true", help="Força nova coleta sobrescrevendo data/raw/.")
    parser.add_argument("--max-workers", type=int, default=8, help="Número de threads para enriquecimento.")
    args = parser.parse_args()

    out = download_camara_corpus(force=args.force, max_workers=args.max_workers)
    meta = json.loads(DOWNLOAD_METADATA_JSON.read_text(encoding="utf-8"))
    print(
        f"Coleta concluída: {meta['total_documentos']} proposições "
        f"({meta['distribuicao_tipo']}) em {meta['duracao_segundos']}s -> "
        f"{out.relative_to(PROJECT_ROOT).as_posix()} ({meta['tamanho_kb']} KB)"
    )


if __name__ == "__main__":
    main()
