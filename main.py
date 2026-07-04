
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

# ---------------------------------------------------------
# Configuracao
# ---------------------------------------------------------

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELO_PADRAO = "llama-3.3-70b-versatile"

app = FastAPI(title="NeyAI API", version="0.1.0")

# CORS liberado para que o app React / Expo consiga chamar a API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# Modelos de dados (Pydantic)
# ---------------------------------------------------------

class MensagemChat(BaseModel):
    role: str  # "user" ou "assistant"
    content: str

class PedidoChat(BaseModel):
    mensagens: list[MensagemChat]
    modelo: str | None = None
    temperatura: float | None = 0.7
    max_tokens: int | None = 1024

class RespostaChat(BaseModel):
    resposta: str
    modelo_usado: str

# ---------------------------------------------------------
# Funcao que fala com o motor de IA (Groq neste caso)
# ---------------------------------------------------------

async def chamar_modelo_ia(mensagens: list[dict], modelo: str, temperatura: float, max_tokens: int) -> str:
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY nao configurada no servidor.")

    payload = {
        "model": modelo,
        "messages": mensagens,
        "temperature": temperatura,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(GROQ_URL, json=payload, headers=headers)

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    dados = resp.json()
    return dados["choices"][0]["message"]["content"]

# ---------------------------------------------------------
# Rotas
# ---------------------------------------------------------

@app.get("/")
def raiz():
    return {"status": "ok", "mensagem": "NeyAI API esta no ar "}

@app.post("/chat", response_model=RespostaChat)
async def chat(pedido: PedidoChat):
    modelo = pedido.modelo or MODELO_PADRAO
    mensagens = [m.model_dump() for m in pedido.mensagens]

    # Injeta um "system prompt" fixo de identidade do NeyAI, se quiseres
    system_prompt = {
        "role": "system",
        "content": (
            "Tu es o NeyAI, um assistente de IA criado pela IRI, focado em "
            "ajudar estudantes, programadores e inovadores. Responde de forma "
            "clara, pratica e direta."
        ),
    }
    mensagens_completas = [system_prompt] + mensagens

    resposta = await chamar_modelo_ia(
        mensagens_completas,
        modelo,
        pedido.temperatura,
        pedido.max_tokens,
    )

    return RespostaChat(resposta=resposta, modelo_usado=modelo)

# ---------------------------------------------------------
# Para correr localmente:
#   uvicorn main:app --reload --host 0.0.0.0 --port 8000
# ---------------------------------------------------------
