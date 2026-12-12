"""Registro de interacoes do Desafio Sprint 07.

Arquivo novo, criado para o Desafio 07 a partir da leitura do
DESAFIO06-GIT (agente_pos_venda.py / rag_pos_venda.py).
Nao executa acao externa, nao envia mensagem e nao abre chamado.
Apenas grava uma linha JSON por interacao em registro_interacoes.jsonl.

Uso, no computador do estudante, dentro da pasta do repositorio:
    from registro_interacoes import registrar_interacao
    registrar_interacao(
        pergunta="Qual e o prazo ficticio da garantia?",
        intencao="consulta_documental",
        ferramenta="consultar_politicas",
        fontes=["politica_garantia_exemplo.txt"],
        resposta="...",
        latencia_ms=123,
        tokens_entrada=100,
        tokens_saida=50,
    )

Nunca coloque chave de API, CPF, senha ou dado pessoal neste arquivo.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ARQUIVO_REGISTRO = Path(__file__).resolve().parent / "registro_interacoes.jsonl"


def registrar_interacao(
    *,
    pergunta: str,
    intencao: str,
    ferramenta: str,
    estado: str | None = None,
    fontes: list[str] | None = None,
    resposta: str = "",
    requer_revisao_humana: bool = True,
    acao_externa_executada: bool = False,
    latencia_ms: int | None = None,
    tokens_entrada: int | None = None,
    tokens_saida: int | None = None,
    arquivo: Path = ARQUIVO_REGISTRO,
) -> dict:
    """Grava uma interacao e devolve o registro gravado."""
    registro = {
        "data_hora_utc": datetime.now(timezone.utc).isoformat(),
        "pergunta": pergunta,
        "intencao": intencao,
        "ferramenta": ferramenta,
        "estado": estado,
        "fontes": list(fontes or []),
        "resposta": resposta,
        "requer_revisao_humana": requer_revisao_humana,
        "acao_externa_executada": acao_externa_executada,
        "latencia_ms": latencia_ms,
        "tokens_entrada": tokens_entrada,
        "tokens_saida": tokens_saida,
    }
    with open(arquivo, "a", encoding="utf-8") as saida:
        saida.write(json.dumps(registro, ensure_ascii=False) + "\n")
    return registro
