# Assistente fictício de pós-venda automotivo

Protótipo acadêmico de recuperação aumentada por geração (RAG) e agente com ferramentas. A base de conhecimento é fictícia e contém exemplos de política de garantia, orientação de solicitação de agendamento e triagem de possíveis riscos técnicos. **Não é um sistema de concessionária e não deve ser usado para decisões reais.**

## O que o protótipo faz

- Lê arquivos `.txt` de `base_conhecimento/`, divide o conteúdo em trechos sobrepostos, gera embeddings com a integração LangChain/Gemini e recupera trechos por similaridade do cosseno.
- Mantém cache local em `.cache/indice_vetorial.json`, invalidado quando muda o conteúdo da base ou o identificador do modelo. O formato é JSON; não usa desserialização de pickle.
- O agente escolhe entre consulta documental, orientação de agendamento e classificação de possível risco. Respostas documentais são redigidas pelo modelo com trechos recuperados; a triagem de risco é determinística e sempre pede revisão humana.
- Não consulta calendário, não reserva horário, não aprova garantia, não diagnostica, não abre chamados externos nem envia mensagens. A ação de risco é somente uma simulação local.

## Requisitos e configuração

- Python 3.10 ou superior.
- Chave Gemini válida e acesso de rede somente para execução da aplicação. Os testes automatizados não precisam de chave nem fazem chamadas externas.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Configure `GOOGLE_API_KEY` no ambiente ou copie `.env.example` para `.env` e preencha a chave localmente. `GEMINI_API_KEY` também é aceito como alias. **Nunca envie a chave pelo chat, não a coloque em capturas e não a versione.** O modelo de chat é configurável por `GEMINI_CHAT_MODEL` (padrão `gemini-3.5-flash-lite`); embeddings por `GEMINI_EMBEDDING_MODEL` (padrão `gemini-embedding-001`). Confirme no painel do provedor se os modelos estão disponíveis na sua conta e verifique cotas/preços antes de executar.

## Executar

A partir da raiz do repositório:

```bash
python rag_pos_venda.py "Qual é o prazo fictício da garantia?"
python rag_pos_venda.py --reindexar "A cobertura para reparos por terceiros está definida?"
python agente_pos_venda.py --pergunta "Como faço para solicitar um agendamento?"
python agente_pos_venda.py
```

Na primeira execução são solicitados embeddings para indexar os documentos; depois o índice local é reutilizado enquanto a base e o modelo não mudarem. `--reindexar` reconstrói o índice. Chamadas ao provedor podem consumir cota ou gerar custo conforme a conta; mantenha as perguntas e os documentos sem informações pessoais ou confidenciais.

## Testes sem API

```bash
python -m unittest discover -s tests -v
```

Os 11 testes usam embeddings e modelo falsos controlados, verificam invalidação do cache, recuperação de fonte, roteamento de intenção, guardrail simples, simulação e o tratamento estrutural de um trecho malicioso recuperado. **Eles validam o código e o roteamento local, não a qualidade de uma resposta real nem a resistência do Gemini a prompt injection.**

## Avaliação real (opcional; requer chave)

`evidencias/plano_avaliacao_rag.csv` contém dez perguntas sintéticas e critérios esperados. Com a chave configurada localmente em `GOOGLE_API_KEY` ou `GEMINI_API_KEY`, execute `python evidencias/executar_avaliacao_rag.py`. O script grava `evidencias/resultados_avaliacao_rag.csv` com respostas, fontes, latência e metadados de tokens fornecidos pelo SDK. As notas de pertinência/qualidade e o custo ficam em branco para revisão humana e consulta à tarifa vigente. O caso de injeção indireta usa um corpus temporário isolado e não modifica `base_conhecimento/`.

## Segurança, limites e governança

A lista de termos de segurança é somente defesa demonstrativa e não substitui autenticação, autorização, filtros de saída ou controles contra prompt injection. O conteúdo recuperado é tratado como não confiável no prompt, mas isso também não é garantia de segurança. A aplicação deve ser usada apenas com dados sintéticos; não há integração de identidade, retenção/auditoria corporativa, orçamento automático nem medição de custo/token implementada. O limiar de similaridade é inicial e não foi calibrado com avaliação real. Antes de qualquer uso real seriam necessários revisão de segurança, controles de acesso e privacidade, avaliação humana e políticas aprovadas pela organização.

As capturas em `evidencias/versao_nexustech_legado/` pertencem à implementação anterior do repositório, de domínio RH/TI. **Não são evidências da versão automotiva atual.** Os testes automatizados da versão atual são registrados em `evidencias/testes_automatizados.txt`.
