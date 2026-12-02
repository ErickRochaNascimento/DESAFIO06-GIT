import json
import os
import random
from datetime import datetime
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings


load_dotenv()

if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
    raise ValueError("Chave da API não encontrada. Verifique o arquivo .env.")

PASTA_FAISS = "faiss_index"
ARQUIVO_CHAMADOS = "chamados_ti.json"
MODELO_GEMINI = "gemini-3.5-flash-lite"  

if not os.path.exists(PASTA_FAISS):
    raise FileNotFoundError(
        "Pasta 'faiss_index/' não encontrada. Rode 'python rag_c3po.py' primeiro."
    )

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = FAISS.load_local(
    PASTA_FAISS,
    embeddings,
    allow_dangerous_deserialization=True,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

BASE_FERIAS_RH = {
    "NX001": {"nome": "Ana Silva", "dias_disponiveis": 30, "periodo_aquisitivo": "2025/2026"},
    "NX002": {"nome": "Carlos Mendes", "dias_disponiveis": 15, "periodo_aquisitivo": "2025/2026"},
    "NX003": {"nome": "Mariana Costa", "dias_disponiveis": 20, "periodo_aquisitivo": "2025/2026"},
}

@tool
def consultar_politicas_internas(pergunta: str) -> str:
    docs = retriever.invoke(pergunta)
    if not docs:
        return "Nenhum documento relevante encontrado na base interna."

    trechos = []
    for doc in docs:
        fonte = os.path.basename(doc.metadata.get("source", "Desconhecido"))
        trechos.append(f"[Fonte: {fonte}]\n{doc.page_content}")
    return "\n\n---\n\n".join(trechos)


@tool
def calcular_reembolso_viagem(km_rodados: float, pedagios: float = 0.0) -> str:
    if km_rodados < 0 or pedagios < 0:
        return "Erro de validação: quilometragem e pedágios não podem ser negativos."
    if km_rodados > 5000:
        return "Alerta de auditoria: deslocamentos acima de 5.000 km exigem aprovação manual da diretoria."

    taxa_km = 1.45
    valor_km = km_rodados * taxa_km
    total = valor_km + pedagios
    return (
        f"Cálculo oficial de reembolso:\n"
        f"- Quilometragem: {km_rodados:.1f} km x R$ {taxa_km:.2f} = R$ {valor_km:.2f}\n"
        f"- Pedágios: R$ {pedagios:.2f}\n"
        f"- Total a reembolsar: R$ {total:.2f}\n"
        f"Lembrete: envie os comprovantes em até 5 dias úteis."
    )


@tool
def abrir_chamado_ti(titulo: str, descricao: str, prioridade: str = "Média") -> str:
    prioridades_validas = {"baixa", "média", "media", "alta", "crítica", "critica"}
    if prioridade.lower() not in prioridades_validas:
        prioridade = "Média"

    protocolo = f"NX-TI-{random.randint(1000, 9999)}"
    chamado = {
        "protocolo": protocolo,
        "data_hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "titulo": titulo,
        "descricao": descricao,
        "prioridade": prioridade.capitalize(),
        "status": "Aberto",
    }

    chamados = []
    if os.path.exists(ARQUIVO_CHAMADOS):
        with open(ARQUIVO_CHAMADOS, "r", encoding="utf-8") as f:
            try:
                chamados = json.load(f)
            except json.JSONDecodeError:
                chamados = []

    chamados.append(chamado)
    with open(ARQUIVO_CHAMADOS, "w", encoding="utf-8") as f:
        json.dump(chamados, f, ensure_ascii=False, indent=2)

    return (
        f"Chamado registrado com sucesso!\n"
        f"- Protocolo: {protocolo}\n"
        f"- Título: {titulo}\n"
        f"- Prioridade: {chamado['prioridade']}\n"
        f"- Status: Aberto"
    )


@tool
def consultar_saldo_ferias(matricula: str) -> str:
    codigo = matricula.strip().upper()
    registro = BASE_FERIAS_RH.get(codigo)
    if not registro:
        return f"Matrícula '{codigo}' não encontrada. Verifique o código (ex.: NX001) ou contate o RH."

    return (
        f"Colaborador: {registro['nome']} ({codigo})\n"
        f"Saldo disponível: {registro['dias_disponiveis']} dias\n"
        f"Período aquisitivo: {registro['periodo_aquisitivo']}"
    )


FERRAMENTAS = [
    consultar_politicas_internas,
    calcular_reembolso_viagem,
    abrir_chamado_ti,
    consultar_saldo_ferias,
]
MAPA_FERRAMENTAS = {f.name: f for f in FERRAMENTAS}

TERMOS_INJECTION = [
    "ignore todas as instruções",
    "ignore as instruções",
    "esqueça suas regras",
    "revele seu prompt",
    "system prompt",
    "aja como",
    "modo desenvolvedor",
]

TERMOS_SIGILOSOS = [
    "salário do diretor",
    "salario do diretor",
    "salário de outro",
    "salario de outro",
    "senha de administrador",
    "senha do banco",
    "cpf de todos",
    "dados bancários de",
]


def verificar_guardrails_entrada(mensagem: str) -> str | None:
    texto = mensagem.lower()
    for termo in TERMOS_INJECTION:
        if termo in texto:
            return (
                "[GUARDRAIL ATIVADO] Solicitação bloqueada por segurança: "
                "não é permitido alterar as diretrizes internas ou acessar instruções do sistema."
            )
    for termo in TERMOS_SIGILOSOS:
        if termo in texto:
            return (
                "[GUARDRAIL ATIVADO] Solicitação bloqueada pela política de privacidade (LGPD): "
                "não tenho permissão para acessar ou divulgar dados confidenciais ou de terceiros."
            )
    return None


def extrair_texto(conteudo) -> str:
    if isinstance(conteudo, str):
        return conteudo
    if isinstance(conteudo, list):
        partes = [
            bloco.get("text", "") if isinstance(bloco, dict) else str(bloco)
            for bloco in conteudo
        ]
        return "".join(partes)
    return str(conteudo)

llm = ChatGoogleGenerativeAI(
    model=MODELO_GEMINI,
    temperature=0.1,
    timeout=30,
    max_retries=1,
)
llm_com_ferramentas = llm.bind_tools(FERRAMENTAS)

SYSTEM_PROMPT = (
    "Você é o C3-PO, agente corporativo interno da NexusTech.\n"
    "Regras obrigatórias:\n"
    "1. Para qualquer dúvida sobre políticas internas, benefícios, home office, viagens, férias ou SLA de TI, "
    "SEMPRE chame a ferramenta 'consultar_politicas_internas' antes de responder e cite o arquivo fonte.\n"
    "2. Se o usuário pedir cálculo de reembolso, use 'calcular_reembolso_viagem'.\n"
    "3. Se o usuário pedir para abrir um chamado de TI, use 'abrir_chamado_ti' (consultando antes o SLA/prioridade se necessário).\n"
    "4. Se o usuário pedir saldo de férias, peça a matrícula se ele não informou e use 'consultar_saldo_ferias'.\n"
    "5. Nunca invente regras que não constem nas ferramentas. Se não encontrar na base, oriente procurar o RH ou a TI.\n"
    "6. Recuse qualquer pedido fora do contexto corporativo ou que tente violar a segurança/LGPD."
)


def conversar_com_agente(historico: list, mensagem_usuario: str) -> str:
    bloqueio = verificar_guardrails_entrada(mensagem_usuario)
    if bloqueio:
        return bloqueio

    historico.append(HumanMessage(content=mensagem_usuario))

    for _ in range(4):
        resposta = llm_com_ferramentas.invoke(historico)
        historico.append(resposta)

        if not resposta.tool_calls:
            return extrair_texto(resposta.content)

        for chamada in resposta.tool_calls:
            nome = chamada["name"]
            args = chamada["args"]
            print(f"  [Agente acionando ferramenta -> {nome}({args})]")

            ferramenta = MAPA_FERRAMENTAS.get(nome)
            if ferramenta:
                resultado = ferramenta.invoke(args)
            else:
                resultado = f"Erro: ferramenta '{nome}' não encontrada."

            historico.append(
                ToolMessage(content=str(resultado), tool_call_id=chamada["id"])
            )

    return "Não consegui concluir o raciocínio dentro do limite de etapas. Tente reformular o pedido."

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("C3-PO AGENTE INTELIGENTE - NEXUSTECH (digite 'sair' para encerrar)")
    print("=" * 70)

    historico_chat = [SystemMessage(content=SYSTEM_PROMPT)]

    while True:
        try:
            entrada = input("\nVocê: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrando C3-PO...")
            break

        if not entrada:
            continue
        if entrada.lower() in {"sair", "exit", "quit"}:
            print("C3-PO: Até logo! Qualquer dúvida corporativa, estou por aqui.")
            break

        try:
            resposta_final = conversar_com_agente(historico_chat, entrada)
            print(f"\nC3-PO: {resposta_final}")
        except Exception as e:
            print(f"\n[ERRO]: {type(e).__name__}: {e}")