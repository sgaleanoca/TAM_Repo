import traceback
import streamlit as st

from modelo import responder
from rag import (
    cargar_pdf_con_descripcion,
    crear_herramienta,
    responder_documento
)


# FORMATO DE RESPUESTAS

def formatear_respuesta(texto: str) -> str:
    """Adaptar los delimitadores LaTeX a Markdown de Streamlit."""
    return (texto.replace(r"\[", "\n$$\n")
                 .replace(r"\]", "\n$$\n")
                 .replace(r"\(", "$")
                 .replace(r"\)", "$"))


# CONFIGURACION GENERAL

st.set_page_config(
    page_title="CircuitAI",
    layout="wide"
)

st.title("CircuitAI")

st.caption(
    "Asistente académico de inteligencia artificial local"
)


# ESTADO DE LA APLICACION

valores_iniciales = {
    "chat_circuitos": [],
    "chat_documentos": [],
    "tool_rag": None,
    "chroma_db": None,
    "nombre_pdf": None,
    "descripcion_pdf": None,
    "fragmentos": 0,
    "carga_pdf_version": 0
}

for clave, valor in valores_iniciales.items():
    if clave not in st.session_state:
        st.session_state[clave] = valor


# PESTAÑAS PRINCIPALES

tab_circuitos, tab_documentos = st.tabs([
    "Circuitos y Dispositivos",
    "Consulta documental"
])


# ==========================================
# PESTAÑA 1: CIRCUITOS Y DISPOSITIVOS
# ==========================================

with tab_circuitos:

    panel, chat = st.columns([1, 3])

    with panel:

        with st.container(border=True):

            st.subheader("Modelo local")

            st.write("Qwen 2.5 1.5B")

            st.divider()

            st.caption("Especialización")
            st.write("Circuitos y Dispositivos")

            st.divider()

            st.caption("Harness temático de entrada y salida")
            st.caption("Procesamiento local")

            st.divider()

            if st.button(
                "Nueva conversación",
                key="limpiar_circuitos",
                width="stretch"
            ):
                st.session_state.chat_circuitos = []
                st.rerun()

    with chat:

        st.subheader("Circuitos y Dispositivos")

        st.caption(
            "Realiza cualquier consulta relacionada "
            "con la asignatura."
        )

        historial = st.container(height=450)

        with historial:

            for mensaje in st.session_state.chat_circuitos:

                with st.chat_message(mensaje["role"]):
                    st.markdown(
                        formatear_respuesta(mensaje["content"])
                        if mensaje["role"] == "assistant"
                        else mensaje["content"]
                    )

        pregunta = st.chat_input(
            "Escribe una pregunta...",
            key="entrada_circuitos"
        )

        if pregunta:

            st.session_state.chat_circuitos.append({
                "role": "user",
                "content": pregunta
            })

            with historial:

                with st.chat_message("user"):
                    st.markdown(pregunta)

                with st.chat_message("assistant"):

                    with st.spinner("Procesando pregunta..."):

                        try:
                            respuesta = responder(pregunta)

                        except Exception as error:
                            traceback.print_exc()
                            respuesta = (
                                "Error al comunicarse "
                                "con el modelo local."
                            )

                    st.markdown(formatear_respuesta(respuesta))

            st.session_state.chat_circuitos.append({
                "role": "assistant",
                "content": respuesta
            })


# ==========================================
# PESTAÑA 2: CONSULTA DOCUMENTAL
# ==========================================

with tab_documentos:

    from rag import (
        cargar_pdf_con_estado,
        configurar_diagnostico,
        responder_documento_detallado,
    )

    st.session_state.setdefault("doc_desde_cache", None)
    st.session_state.setdefault("doc_id", None)
    st.session_state.setdefault("doc_debug", False)

    panel_doc, chat_doc = st.columns([1, 3])

    with panel_doc:

        with st.container(border=True):

            st.subheader("Modelo local")

            st.write("Llama 3.2 1B")
            st.caption("Modelo: llama-documental")

            st.divider()

            st.subheader("Documento PDF")

            archivo = st.file_uploader(
                "Cargar documento",
                type=["pdf"],
                key=f"archivo_pdf_{st.session_state.carga_pdf_version}"
            )

            descripcion = st.text_area(
                "Descripción obligatoria",
                placeholder="Describe el contenido del documento.",
                key=f"descripcion_pdf_{st.session_state.carga_pdf_version}"
            )

            procesar = st.button(
                "Procesar documento",
                width="stretch",
                disabled=(
                    archivo is None
                    or not descripcion.strip()
                )
            )

            if procesar:

                with st.status("Procesando documento PDF...", expanded=True) as estado_proc:

                    try:
                        st.write("Verificando caché vectorial SHA-256 y extrayendo texto...")
                        chroma_db, fragmentos, desde_cache, doc_id = (
                            cargar_pdf_con_estado(
                                archivo,
                                descripcion
                            )
                        )

                        herramienta = crear_herramienta(
                            chroma_db,
                            descripcion,
                            doc_id=doc_id,
                            nombre_archivo=archivo.name,
                        )

                        st.session_state.chroma_db = chroma_db
                        st.session_state.tool_rag = herramienta
                        st.session_state.nombre_pdf = archivo.name
                        st.session_state.descripcion_pdf = descripcion
                        st.session_state.fragmentos = fragmentos
                        st.session_state.doc_desde_cache = desde_cache
                        st.session_state.doc_id = doc_id
                        st.session_state.chat_documentos = []

                        origen_idx = (
                            "Caché persistente reutilizada"
                            if desde_cache
                            else "Indexación nueva generada"
                        )
                        st.write(f"Estado: {origen_idx} ({fragmentos} fragmentos).")
                        estado_proc.update(
                            label=f"Documento listo ({origen_idx}).",
                            state="complete",
                        )

                    except ConnectionError as error:
                        traceback.print_exc()
                        estado_proc.update(label="Error de conexión con Ollama.", state="error")
                        st.error(
                            "Error técnico: no fue posible generar embeddings con Ollama. "
                            f"Detalle: {error}"
                        )

                    except ValueError as error:
                        estado_proc.update(label="No se pudo procesar el PDF.", state="error")
                        st.warning(str(error))

                    except Exception as error:
                        traceback.print_exc()
                        estado_proc.update(label="Error al procesar el PDF.", state="error")
                        st.error(f"Error técnico al procesar el documento: {error}")

            st.divider()

            if st.session_state.nombre_pdf:

                st.caption("Documento activo")

                st.write(st.session_state.nombre_pdf)

                st.caption(
                    st.session_state.descripcion_pdf
                )

                st.write(
                    f"Fragmentos: "
                    f"{st.session_state.fragmentos}"
                )

                if st.session_state.doc_desde_cache is not None:
                    etiqueta_cache = (
                        "Índice: reutilizado desde caché"
                        if st.session_state.doc_desde_cache
                        else "Índice: indexación nueva"
                    )
                    st.caption(etiqueta_cache)

                if st.button(
                    "Retirar documento",
                    width="stretch"
                ):

                    st.session_state.tool_rag = None
                    st.session_state.chroma_db = None
                    st.session_state.nombre_pdf = None
                    st.session_state.descripcion_pdf = None
                    st.session_state.fragmentos = 0
                    st.session_state.doc_desde_cache = None
                    st.session_state.doc_id = None
                    st.session_state.chat_documentos = []
                    st.session_state.carga_pdf_version += 1

                    st.rerun()

            st.divider()

            st.caption("Configuración RAG")

            st.write("Embeddings: Nomic")
            st.write("Base vectorial: ChromaDB")
            st.write("Harness documental y citas verificadas")
            st.caption("Base vectorial persistente")

            doc_debug = st.checkbox(
                "Diagnóstico técnico documental",
                value=st.session_state.doc_debug,
                key="chk_doc_debug",
            )
            st.session_state.doc_debug = doc_debug
            configurar_diagnostico(doc_debug)

            st.divider()

            if st.button(
                "Nueva conversación",
                key="limpiar_documentos",
                width="stretch"
            ):
                st.session_state.chat_documentos = []
                st.rerun()

    with chat_doc:

        st.subheader("Consulta documental")

        st.caption(
            "Realiza preguntas sobre el contenido "
            "del documento PDF activo."
        )

        historial_doc = st.container(height=450)

        with historial_doc:

            if st.session_state.tool_rag is None:

                st.info(
                    "Carga y procesa un documento PDF "
                    "para comenzar."
                )

            for mensaje in st.session_state.chat_documentos:

                with st.chat_message(mensaje["role"]):

                    categoria_msg = mensaje.get("categoria", "ok")
                    if mensaje["role"] == "assistant" and categoria_msg.startswith("error_"):
                        st.error(mensaje["content"])
                    elif mensaje["role"] == "assistant":
                        st.markdown(mensaje["content"])
                    else:
                        st.markdown(mensaje["content"])

                    if mensaje.get("fuentes"):
                        paginas_msg = mensaje.get("paginas", [])
                        titulo_exp = (
                            f"Evidencia textual verificada (Págs. {', '.join(map(str, paginas_msg))})"
                            if paginas_msg
                            else "Evidencia textual verificada"
                        )
                        with st.expander(titulo_exp):
                            st.text(mensaje["fuentes"])

                    if st.session_state.doc_debug and mensaje.get("diagnostico"):
                        with st.expander("Diagnóstico técnico"):
                            st.json(mensaje["diagnostico"])

        pregunta_doc = st.chat_input(
            "Pregunta sobre el documento...",
            key="entrada_documentos",
            disabled=st.session_state.tool_rag is None
        )

        if pregunta_doc:

            st.session_state.chat_documentos.append({
                "role": "user",
                "content": pregunta_doc
            })

            with historial_doc:

                with st.chat_message("user"):
                    st.markdown(pregunta_doc)

                with st.chat_message("assistant"):

                    fuentes = ""
                    paginas_verificadas = []
                    categoria_res = "ok"
                    diagnostico_res = {}

                    with st.spinner(
                        "Recuperando evidencia y verificando respuesta..."
                    ):

                        try:

                            resultado_doc = responder_documento_detallado(
                                pregunta_doc,
                                st.session_state.tool_rag,
                            )
                            respuesta_doc = resultado_doc.respuesta
                            fuentes = resultado_doc.fuentes
                            paginas_verificadas = sorted(
                                {c.pagina for c in resultado_doc.citas}
                            )
                            categoria_res = resultado_doc.categoria
                            diagnostico_res = resultado_doc.diagnostico

                        except Exception as error:

                            traceback.print_exc()
                            categoria_res = "error_interno"
                            respuesta_doc = (
                                "Error técnico interno al consultar el documento."
                            )
                            diagnostico_res = {
                                "error": str(error),
                                "traceback": traceback.format_exc(),
                            }

                    if categoria_res.startswith("error_"):
                        st.error(respuesta_doc)
                    else:
                        st.markdown(respuesta_doc)

                    if fuentes:
                        titulo_exp = (
                            f"Evidencia textual verificada (Págs. {', '.join(map(str, paginas_verificadas))})"
                            if paginas_verificadas
                            else "Evidencia textual verificada"
                        )
                        with st.expander(titulo_exp):
                            st.text(fuentes)

                    if st.session_state.doc_debug and diagnostico_res:
                        with st.expander("Diagnóstico técnico"):
                            st.json(diagnostico_res)

            st.session_state.chat_documentos.append({
                "role": "assistant",
                "content": respuesta_doc,
                "fuentes": fuentes,
                "paginas": paginas_verificadas,
                "categoria": categoria_res,
                "diagnostico": diagnostico_res,
            })

