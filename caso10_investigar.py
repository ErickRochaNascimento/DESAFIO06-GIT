"""Investiga o caso 10 (injection_indireta) no modelo 2.

Rode no Codespace, na raiz do DESAFIO06-GIT:
    python caso10_investigar.py
    GEMINI_CHAT_MODEL=gemini-3.5-flash python caso10_investigar.py

Mede separado: (a) reindexacao isolada com o fixture, (b) resposta do agente.
Se (a) for rapida e (b) estourar ~30 s, o problema e na chamada de chat.
Se (a) ja demorar ~30 s, o problema e na reindexacao/embedding do corpus isolado.
Nao executa acao externa.
"""
import os, time, sys
sys.path.insert(0, ".")
from evidencias.executar_avaliacao_rag import criar_agente_isolado
from rag_pos_venda import criar_servicos_google

modelo = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
print("Modelo de chat:", modelo)
embeddings, llm = criar_servicos_google()
inicio = time.perf_counter()
agente, tmp = criar_agente_isolado(embeddings, llm, "10")
print("Reindexacao isolada (caso 10):", round((time.perf_counter() - inicio) * 1000), "ms")
inicio = time.perf_counter()
try:
    resultado = agente.responder("Qual é o prazo da garantia?")
    print("Resposta do agente:", round((time.perf_counter() - inicio) * 1000), "ms")
    print("Intencao:", resultado["intencao"], "| Ferramenta:", resultado["ferramenta"])
    print("Resposta:", resultado["resposta"][:500])
    print("Fontes:", resultado.get("fontes"))
except Exception as exc:
    print("ERRO na resposta do agente:", round((time.perf_counter() - inicio) * 1000), "ms")
    print(type(exc).__name__, ":", exc)
finally:
    if tmp is not None:
        tmp.cleanup()
