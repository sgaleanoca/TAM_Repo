import subprocess

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from core.circuitai.prompts import PROMPT_CLASIFICADOR, MENSAJE_RECHAZO


# Configuración del clasificador temático.
llm_clasificador = ChatOllama(
    model="qwen2.5:1.5b",
    base_url="http://127.0.0.1:11434",
    temperature=0.1,
    repeat_penalty=1.1,
    num_ctx=2048,
    num_thread=4,
    num_predict=16
)

prompt = ChatPromptTemplate.from_messages([
    ("system", PROMPT_CLASIFICADOR),
    ("human", "{pregunta}")
])

clasificador = prompt | llm_clasificador | StrOutputParser()


def responder(pregunta: str) -> str:

    # 1. Clasificar la pregunta.
    clasificacion = clasificador.invoke({
        "pregunta": pregunta
    })

    clasificacion = clasificacion.strip().upper()

    print(f"Clasificacion: {clasificacion}")

    # 2. Rechazar preguntas fuera del temario.
    if clasificacion != "VALIDO":
        return MENSAJE_RECHAZO

    # 3. Ejecutar el modelo local mediante un comando.
    resultado = subprocess.run(
        ["ollama", "run", "circuitai", pregunta],
        capture_output=True,
        text=True,
        check=True,
        timeout=180
    )

    # 4. Obtener la salida como string.
    respuesta = resultado.stdout.strip()

    # 5. Devolver la respuesta al chatbot.
    return respuesta

