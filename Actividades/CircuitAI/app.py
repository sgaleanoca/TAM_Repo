import streamlit as st
from modelo import responder

st.set_page_config(
    page_title="CircuitAI",
    layout="centered"
)

st.title("CircuitAI")

st.subheader("Circuitos y Dispositivos")

st.caption(
    "Asistente academico basado en inteligencia artificial local."
)

# Barra lateral.
with st.sidebar:

    st.header("Informacion")

    st.write("Modelo: Qwen 2.5 1.5B")
    st.write("Motor: Ollama")
    st.write("Framework: LangChain")
    st.write("Ejecucion: Local")

    st.divider()

    st.header("Temario")

    st.markdown("""
    - Leyes de Ohm y Kirchhoff.
    - Circuitos DC y AC.
    - Dispositivos semiconductores.
    - Diodos y transistores.
    - Analisis de circuitos.
    """)

    st.divider()

    if st.button(
        "Nueva conversacion",
        use_container_width=True
    ):
        st.session_state.mensajes = []
        st.rerun()

# Inicializar historial.
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

# Mostrar historial.
for mensaje in st.session_state.mensajes:

    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])

# Entrada del usuario.
pregunta = st.chat_input(
    "Escribe una pregunta sobre circuitos..."
)

if pregunta:

    st.session_state.mensajes.append({
        "role": "user",
        "content": pregunta
    })

    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):

        with st.spinner("Procesando pregunta..."):

            try:
                respuesta = responder(pregunta)

            except Exception as error:
                print(error)

                respuesta = (
                    "Error al comunicarse con el modelo local. "
                    "Verifica que Ollama este funcionando."
                )

        st.markdown(respuesta)

    st.session_state.mensajes.append({
        "role": "assistant",
        "content": respuesta
    })
