from langchain_ollama import ChatOllama
from prompts import (PROMPT_CLASIFICADOR, PROMPT_VALIDAR_CIRCUITOS,
                     MENSAJE_RECHAZO, MENSAJE_SALIDA)
from harness.controlador import decision, datos, ejecutar, skill

llm_clasificador = ChatOllama(
    model='qwen2.5:1.5b', base_url='http://127.0.0.1:11434',
    temperature=0, num_ctx=4096, num_thread=4, num_predict=16
)


def clasificar(instrucciones, contenido):
    return llm_clasificador.invoke([
        ('system', instrucciones), ('human', contenido)
    ]).content


def responder(pregunta: str) -> str:
    if not pregunta.strip() or len(pregunta) > 1500:
        return MENSAJE_RECHAZO
    if not decision(clasificar, PROMPT_CLASIFICADOR, pregunta=pregunta):
        return MENSAJE_RECHAZO
    respuesta = ejecutar('circuitai', skill('circuitos') + '\nDatos:\n' + datos(pregunta=pregunta))
    if not respuesta or not decision(clasificar, PROMPT_VALIDAR_CIRCUITOS,
                                     pregunta=pregunta, respuesta=respuesta):
        return MENSAJE_SALIDA
    return respuesta
