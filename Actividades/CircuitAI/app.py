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

            st.caption("Filtro temático activo")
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
                            print(error)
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

                with st.spinner("Procesando documento..."):

                    try:

                        chroma_db, fragmentos = (
                            cargar_pdf_con_descripcion(
                                archivo,
                                descripcion
                            )
                        )

                        herramienta = crear_herramienta(
                            chroma_db,
                            descripcion
                        )

                        st.session_state.chroma_db = chroma_db
                        st.session_state.tool_rag = herramienta

                        st.session_state.nombre_pdf = archivo.name

                        st.session_state.descripcion_pdf = descripcion

                        st.session_state.fragmentos = fragmentos

                        st.session_state.chat_documentos = []

                        st.success("Documento procesado.")

                    except Exception as error:

                        st.error(f"Error: {error}")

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

                if st.button(
                    "Retirar documento",
                    width="stretch"
                ):

                    st.session_state.tool_rag = None
                    st.session_state.chroma_db = None
                    st.session_state.nombre_pdf = None
                    st.session_state.descripcion_pdf = None
                    st.session_state.fragmentos = 0
                    st.session_state.chat_documentos = []
                    st.session_state.carga_pdf_version += 1

                    st.rerun()

            st.divider()

            st.caption("Configuración RAG")

            st.write("Embeddings: Nomic")
            st.write("Base vectorial: ChromaDB")
            st.write("Recuperación semántica y contextual")
            st.caption("Base vectorial persistente")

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
            "de un documento PDF."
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

                    st.markdown(
                        formatear_respuesta(mensaje["content"])
                        if mensaje["role"] == "assistant"
                        else mensaje["content"]
                    )

                    if mensaje.get("fuentes"):

                        with st.expander(
                            "Información recuperada"
                        ):
                            st.write(mensaje["fuentes"])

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

                    with st.spinner(
                        "Recuperando información y "
                        "generando respuesta..."
                    ):

                        try:

                            respuesta_doc, fuentes = (
                                responder_documento(
                                    pregunta_doc,
                                    st.session_state.tool_rag
                                )
                            )

                        except Exception as error:

                            print(error)

                            respuesta_doc = (
                                "Error al consultar el documento."
                            )

                    st.markdown(formatear_respuesta(respuesta_doc))

                    if fuentes:

                        with st.expander(
                            "Información recuperada"
                        ):
                            st.write(fuentes)

            st.session_state.chat_documentos.append({
                "role": "assistant",
                "content": respuesta_doc,
                "fuentes": fuentes
            })

