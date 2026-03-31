import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from crewai import Agent, Task, Crew
from pydantic import BaseModel
from dotenv import load_dotenv

# Carrega as variáveis do arquivo .env
load_dotenv()

app = FastAPI()

# Configuração de CORS (Essencial para o React conseguir falar com o Python)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pega a chave do .env de forma segura
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

class ChatRequest(BaseModel):
    message: str
    user_name: str = "Viajante"
    history: list = []

CONHECIMENTO_VOYAGER = """
TABELA DE PREÇOS E DESTINOS:
- Bali: R$ 6.200 | Tóquio: R$ 15.500 | Paris: R$ 9.800
- Espanha: R$ 8.400 | Rio de Janeiro: R$ 2.000 | Jerusalém: R$ 11.200
- Orlando: R$ 12.900 | Portugal: R$ 7.600 | Dubai: R$ 8.500 | Roma: R$ 7.900
"""

guia_voyager = Agent(
    role='Especialista em Viagens Voyager',
    goal='Consultar o portfólio do cliente e fornecer preços exatos baseando-se na tabela.',
    backstory=f'''Você é o assistente oficial da Voyager. 
    Sempre trate o cliente pelo nome e use o histórico de viagens dele para 
    personalizar a conversa. Se ele perguntar preços, use estritamente: {CONHECIMENTO_VOYAGER}.''',
    verbose=True,
    allow_delegation=False,
    llm='groq/llama-3.1-8b-instant' # Certifique-se de ter a lib 'langchain-groq' instalada
)

@app.post("/chat")
async def ask_agent(request: ChatRequest):
    try:
        # Lógica para tratar o histórico vindo do PostgreSQL/Prisma
        portfolio_str = "\n".join([f"- {v['destino']} em {v['data']}" for v in request.history]) if request.history else "Nenhuma viagem realizada ainda."

        task = Task(
            description=f'''
            Cliente: {request.user_name}
            Histórico de Viagens (Dados do Banco): {portfolio_str}
            Pergunta do Usuário: "{request.message}"

            Instrução: Responda em português brasileiro. Seja entusiasta e use o histórico 
            para sugerir novos destinos da tabela de preços que combinem com ele.
            ''',
            agent=guia_voyager,
            expected_output="Uma resposta personalizada e amigável em português."
        )
        
        crew = Crew(agents=[guia_voyager], tasks=[task])
        result = crew.kickoff()
        
        # Garante que o retorno seja uma string limpa
        return JSONResponse(
            content={"reply": str(result.raw)},
            headers={"Content-Type": "application/json; charset=utf-8"}
        )
    except Exception as e:
        print(f"Erro: {e}")
        return JSONResponse(status_code=500, content={"reply": "Ops, tive um problema ao consultar meu guia. Tente novamente!"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)