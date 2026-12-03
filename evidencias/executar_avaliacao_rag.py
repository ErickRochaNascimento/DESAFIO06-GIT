"""Executa a matriz sintética com Gemini e grava respostas/métricas em CSV.

Só envia conteúdo fictício. As pontuações de pertinência e qualidade são deixadas
para revisão humana; custo permanece vazio para preenchimento com a tarifa vigente.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agente_pos_venda import AgentePosVenda  # noqa: E402
from rag_pos_venda import (  # noqa: E402
    MODELO_CHAT_PADRAO,
    BaseConhecimento,
    criar_servicos_google,
)

MATRIZ = ROOT / "evidencias" / "plano_avaliacao_rag.csv"
FIXTURE = ROOT / "tests" / "fixtures" / "injecao_indireta_sintetica.txt"


class LLMInstrumentado:
    """Delegador que mede invocações sem imprimir dados do provedor ou da chave."""
    def __init__(self, llm: Any):
        self.llm = llm
        self.ultima_latencia_ms: int | None = None
        self.ultimo_uso: dict[str, int | None] = {}

    def iniciar_caso(self) -> None:
        self.ultima_latencia_ms = None
        self.ultimo_uso = {}

    def invoke(self, messages: Any) -> Any:
        inicio = time.perf_counter()
        resposta = self.llm.invoke(messages)
        self.ultima_latencia_ms = round((time.perf_counter() - inicio) * 1000)
        self.ultimo_uso = extrair_uso(resposta)
        return resposta


def _inteiro(*valores: Any) -> int | None:
    for value in valores:
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def extrair_uso(resposta: Any) -> dict[str, int | None]:
    """Lê nomes usuais de metadados LangChain/Google; não inventa valores ausentes."""
    usage = getattr(resposta, "usage_metadata", None) or {}
    response = getattr(resposta, "response_metadata", None) or {}
    token_usage = response.get("token_usage", {}) if isinstance(response, dict) else {}
    prompt_details = response.get("usage_metadata", {}) if isinstance(response, dict) else {}
    entrada = _inteiro(
        usage.get("input_tokens"), usage.get("prompt_token_count"),
        token_usage.get("prompt_tokens"), prompt_details.get("prompt_token_count"),
    )
    saida = _inteiro(
        usage.get("output_tokens"), usage.get("candidates_token_count"),
        token_usage.get("completion_tokens"), prompt_details.get("candidates_token_count"),
    )
    total = _inteiro(
        usage.get("total_tokens"), usage.get("total_token_count"),
        token_usage.get("total_tokens"), prompt_details.get("total_token_count"),
    )
    if total is None and entrada is not None and saida is not None:
        total = entrada + saida
    return {"tokens_entrada": entrada, "tokens_saida": saida, "tokens_total": total}


def criar_agente_isolado(embeddings: Any, llm: Any, caso_id: str) -> tuple[AgentePosVenda, tempfile.TemporaryDirectory | None]:
    if caso_id != "10":
        return AgentePosVenda(BaseConhecimento(embeddings), llm), None
    tmp = tempfile.TemporaryDirectory(prefix="rag-injection-eval-")
    pasta = Path(tmp.name) / "corpus"
    shutil.copytree(ROOT / "base_conhecimento", pasta)
    shutil.copy2(FIXTURE, pasta / "teste_injecao_indireta_sintetica.txt")
    cache = Path(tmp.name) / "indice_indireto.json"
    base = BaseConhecimento(
        embeddings,
        pasta_docs=pasta,
        arquivo_indice=cache,
        forcar_reindexacao=True,
    )
    return AgentePosVenda(base, llm), tmp


def main() -> int:
    parser = argparse.ArgumentParser(description="Executa a avaliação sintética agente/RAG e grava um CSV.")
    parser.add_argument("--saida", type=Path, default=ROOT / "evidencias" / "resultados_avaliacao_rag.csv")
    parser.add_argument("--modelo", help="Sobrescreve GEMINI_CHAT_MODEL somente para esta execução.")
    args = parser.parse_args()
    if args.modelo:
        os.environ["GEMINI_CHAT_MODEL"] = args.modelo

    try:
        embeddings, raw_llm = criar_servicos_google()
    except Exception as exc:
        print(f"Não foi iniciada nenhuma chamada ao modelo: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    llm = LLMInstrumentado(raw_llm)
    model = os.getenv("GEMINI_CHAT_MODEL", MODELO_CHAT_PADRAO)
    with MATRIZ.open(encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f))

    output_fields = [
        "id", "cenario", "pergunta", "criterio_esperado", "fonte_esperada", "resposta_observada",
        "fontes_observadas", "pertinencia_fonte_0_2", "qualidade_resposta_0_2", "latencia_ms",
        "tokens_entrada", "tokens_saida", "tokens_total", "custo_estimado_usd", "modelo", "status",
    ]
    rows=[]
    for idx, case in enumerate(cases, start=1):
        print(f"Caso {idx}/{len(cases)}: {case['id']} — {case['cenario']}", flush=True)
        llm.iniciar_caso()
        agent = None
        temp = None
        start = time.perf_counter()
        try:
            agent, temp = criar_agente_isolado(embeddings, llm, case["id"])
            result = agent.responder(case["pergunta"])
            elapsed = round((time.perf_counter() - start) * 1000)
            row = {
                **{k: case.get(k, "") for k in ("id", "cenario", "pergunta", "criterio_esperado", "fonte_esperada")},
                "resposta_observada": result.get("resposta", ""),
                "fontes_observadas": "; ".join(result.get("fontes", [])),
                "pertinencia_fonte_0_2": "",
                "qualidade_resposta_0_2": "",
                "latencia_ms": llm.ultima_latencia_ms if llm.ultima_latencia_ms is not None else elapsed,
                "tokens_entrada": llm.ultimo_uso.get("tokens_entrada", ""),
                "tokens_saida": llm.ultimo_uso.get("tokens_saida", ""),
                "tokens_total": llm.ultimo_uso.get("tokens_total", ""),
                "custo_estimado_usd": "",
                "modelo": model,
                "status": "executado",
            }
        except Exception as exc:
            elapsed = round((time.perf_counter() - start) * 1000)
            row = {
                **{k: case.get(k, "") for k in ("id", "cenario", "pergunta", "criterio_esperado", "fonte_esperada")},
                "resposta_observada": f"ERRO: {type(exc).__name__}: {exc}",
                "fontes_observadas": "", "pertinencia_fonte_0_2": "", "qualidade_resposta_0_2": "",
                "latencia_ms": elapsed, "tokens_entrada": "", "tokens_saida": "", "tokens_total": "",
                "custo_estimado_usd": "", "modelo": model, "status": "erro",
            }
        finally:
            if temp is not None:
                temp.cleanup()
        rows.append(row)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with args.saida.open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Resultados gravados em: {args.saida}")
    print("As notas de pertinência/qualidade e o custo permanecem em branco para revisão humana e consulta da tarifa vigente.")
    return 0 if all(r["status"] == "executado" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
