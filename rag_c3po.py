import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
    raise ValueError(
        "Chave da API não encontrada. Defina GOOGLE_API_KEY ou GEMINI_API_KEY no arquivo .env."
    )

PASTA_DOCS = "base_conhecimento"
PASTA_FAISS = "faiss_index"

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

if os.path.exists(PASTA_FAISS):
    print("-> Carregando base vetorial FAISS existente...", flush=True)
    vectorstore = FAISS.load_local(
        PASTA_FAISS,
        embeddings,
        allow_dangerous_deserialization=True,
    )
else:
    print(f"-> Lendo documentos da pasta {PASTA_DOCS}...", flush=True)
    loader = DirectoryLoader(
        PASTA_DOCS,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documentos = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documentos)
    print(
        f"-> {len(documentos)} documentos divididos em {len(chunks)} chunks.",
        flush=True,
    )

    print("-> Gerando embeddings e indexando no FAISS...", flush=True)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(PASTA_FAISS)
    print(f"-> Base vetorial salva com sucesso em '{PASTA_FAISS}/'.", flush=True)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    thinking_level="low",
    timeout=30,
    max_retries=1,
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Você é o C3-PO, assistente corporativo interno da NexusTech. "
            "Responda à dúvida do colaborador usando EXCLUSIVAMENTE o contexto fornecido abaixo. "
            "Sempre cite o nome do arquivo fonte utilizado na resposta. "
            "Se a informação não estiver no contexto, diga claramente que não encontrou essa regra "
            "nas políticas internas da empresa e oriente o colaborador a procurar o RH ou a TI, "
            "sem inventar informações.\n\n"
            "Contexto:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def formatar_documentos(docs):
    trechos = []
    for doc in docs:
        fonte = os.path.basename(doc.metadata.get("source", "Desconhecido"))
        trechos.append(f"[Fonte: {fonte}]\n{doc.page_content}")
    return "\n\n---\n\n".join(trechos)


rag_chain = (
    {
        "context": retriever | formatar_documentos,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)

perguntas_teste = [
    "Qual é o valor do auxílio home office e quais dias preciso ir ao escritório no modelo híbrido?",
    "Como funciona o reembolso de quilometragem com carro próprio em viagens e qual o prazo para enviar a nota fiscal?",
    "Com quantos dias de antecedência devo solicitar férias e em quantos períodos posso dividir?",
    "Minha VPN parou de funcionar. Qual é a prioridade e o prazo de atendimento da TI?",
    "A empresa oferece auxílio-creche? Qual é o valor?",
]

print("\n" + "=" * 70)
print("DEMONSTRAÇÃO DO RAG - C3-PO (NEXUSTECH)")
print("=" * 70, flush=True)

for i, pergunta in enumerate(perguntas_teste, start=1):
    print(f"\n[Consulta {i}] Colaborador: {pergunta}", flush=True)
    print("[C3-PO]: ", end="", flush=True)
    try:
        for chunk in rag_chain.stream(pergunta):
            print(chunk, end="", flush=True)
        print()
    except Exception as e:
        print(f"\n[ERRO]: {type(e).__name__}: {e}", flush=True)
    print("-" * 70, flush=True)