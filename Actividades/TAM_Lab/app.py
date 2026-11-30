"""
TAM Lab — Aplicación General Unificada de Streamlit.
Teoría del Aprendizaje de Máquina (TAM) — Universidad Nacional de Colombia.

Punto de entrada principal (`app.py`):
- Configura la página y la identidad visual académica.
- Implementa un selector segmentado horizontal con apariencia de pestañas para las
  cuatro secciones principales: Inicio, Scratchpad, MNIST y CircuitAI.
- Ejecuta únicamente el módulo seleccionado mediante importación diferida (lazy loading),
  garantizando que ni TensorFlow ni los modelos de Keras/Ollama se carguen al iniciar.
"""

from __future__ import annotations

import streamlit as st

from config.settings import (
    ACADEMIC_CSS,
    APP_SUBTITLE,
    APP_TITLE,
    NAVIGATION_SECTIONS,
)


st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _init_navigation_state() -> None:
    """Inicializa el estado de navegación principal de forma segura."""
    if "active_section" not in st.session_state:
        st.session_state["active_section"] = NAVIGATION_SECTIONS[0]


def _on_nav_widget_change() -> None:
    """
    Sincroniza el selector segmentado horizontal con `active_section`.
    Si el usuario vuelve a hacer clic sobre la pestaña activa y el widget devuelve
    `None`, conserva la sección actual para evitar estados vacíos.
    """
    selected = st.session_state.get("nav_selector_widget")
    if selected in NAVIGATION_SECTIONS:
        st.session_state["active_section"] = selected
    else:
        st.session_state["nav_selector_widget"] = st.session_state.get(
            "active_section", NAVIGATION_SECTIONS[0]
        )


def _render_header_and_navigation() -> str:
    """Renderiza el encabezado institucional y el selector segmentado horizontal."""
    st.markdown(ACADEMIC_CSS, unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="tam-header-card">
            <div class="tam-header-title">{APP_TITLE}</div>
            <div class="tam-header-subtitle">{APP_SUBTITLE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_section = st.session_state["active_section"]
    if current_section not in NAVIGATION_SECTIONS:
        current_section = NAVIGATION_SECTIONS[0]
        st.session_state["active_section"] = current_section

    # Mantener sincronizado el widget con cambios programáticos (p. ej. botones de Inicio)
    st.session_state["nav_selector_widget"] = current_section

    selected = st.segmented_control(
        label="Sección principal",
        options=NAVIGATION_SECTIONS,
        selection_mode="single",
        key="nav_selector_widget",
        on_change=_on_nav_widget_change,
        label_visibility="collapsed",
        width="stretch",
    )

    if selected in NAVIGATION_SECTIONS and selected != st.session_state["active_section"]:
        st.session_state["active_section"] = selected

    st.divider()

    return st.session_state["active_section"]


def _dispatch_selected_module(section: str) -> None:
    """
    Importa y ejecuta exclusivamente la vista seleccionada para garantizar
    la carga diferida (lazy loading) de recursos pesados.
    """
    if section == "Inicio":
        from modules import home_view

        home_view.render()
    elif section == "Scratchpad":
        from modules import scratchpad_view

        scratchpad_view.render()
    elif section == "MNIST":
        from modules import mnist_view

        mnist_view.render()
    elif section == "CircuitAI":
        from modules import circuitai_view

        circuitai_view.render()
    else:
        st.error(f"Sección desconocida: {section}")


def main() -> None:
    _init_navigation_state()
    active_section = _render_header_and_navigation()
    _dispatch_selected_module(active_section)


if __name__ == "__main__":
    main()
