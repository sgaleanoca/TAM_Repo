"""
Vista de la sección Inicio (Home) de TAM Lab.

Presenta una portada académica sobria y concisa con:
1. Ficha institucional del proyecto (TAM Lab, Universidad Nacional de Colombia,
   Sede Manizales, Ingeniería Electrónica, Teoría del Aprendizaje de Máquina, 2026-II).
2. Tres tarjetas alineadas de acceso directo a Scratchpad, MNIST y CircuitAI.
3. Convención estricta de trazabilidad científica de los resultados.
4. Diagnóstico técnico ligero en una sección expandible que diferencia explícitamente
   entre existencia de archivos locales, disponibilidad de recursos de hardware/servicios
   y verificación criptográfica SHA-256 realmente ejecutada sobre los activos internos.
"""

from __future__ import annotations

import sys

import pandas as pd
import streamlit as st

from config.settings import (
    REQUIRED_OLLAMA_MODELS,
    get_lightweight_diagnostic,
    verify_internal_assets_sha256,
)


def render() -> None:
    """Renderiza la portada académica de Inicio de TAM Lab."""
    with st.container(border=True):
        inst_c1, inst_c2, inst_c3, inst_c4 = st.columns([1.3, 1.2, 1.3, 0.9])
        with inst_c1:
            st.caption("Institución")
            st.markdown("**Universidad Nacional de Colombia**  \nSede Manizales")
        with inst_c2:
            st.caption("Programa Académico")
            st.markdown("**Ingeniería Electrónica**  \nFacultad de Ingeniería y Arquitectura")
        with inst_c3:
            st.caption("Asignatura")
            st.markdown("**Teoría del Aprendizaje de Máquina**  \nLaboratorio Integrado (`TAM Lab`)")
        with inst_c4:
            st.caption("Periodo Académico")
            st.markdown("**2026-II**  \nEjecución 100 % Local")

    st.markdown("#### Módulos Integrados")

    # =========================================================================
    # 1. TARJETAS ALINEADAS DE LOS MÓDULOS INTEGRADOS
    # =========================================================================
    col_s, col_m, col_c = st.columns(3)

    with col_s:
        with st.container(border=True):
            st.markdown("##### 1. Scratchpad")
            st.caption("Cuaderno Experimental de Redes Neuronales y Series de Tiempo")
            st.markdown(
                """
                - **Red Densa y CNN**: Arquitecturas sobre MNIST (`784 → 64 → 64 → 10` y `Conv2D` con mapas de activación).
                - **Regresión Lineal y Coseno**: Aproximación de $y = mx + b$ y señal periódica $y = \\cos(2\\pi f x)$.
                - **Series Temporales**: Comparación de `DNN`, `SimpleRNN`, `LSTM` y `GRU` en predicción directa y autorregresiva.
                """
            )
            if st.button("Abrir módulo Scratchpad", key="home_btn_scratchpad", type="primary", width="stretch"):
                st.session_state["active_section"] = "Scratchpad"
                st.rerun()

    with col_m:
        with st.container(border=True):
            st.markdown("##### 2. MNIST (0 al 99)")
            st.caption("Visión por Computador e Inferencia con MLP y CNN")
            st.markdown(
                """
                - **Preprocesamiento Morfológico**: Detección de polaridad, filtro *Top-Hat*, umbral de Otsu y centro de masa ($28\\times 28$).
                - **Segmentación Espacial**: Aislamiento de 1 o 2 dígitos manuscritos y corte por proyección vertical.
                - **Doble Motor e Interpretabilidad**: Inferencia con `mnist_mlp.keras` y `mnist_cnn.keras`, *Feature Maps* y filtros $3\\times 3$.
                """
            )
            if st.button("Abrir módulo MNIST", key="home_btn_mnist", type="primary", width="stretch"):
                st.session_state["active_section"] = "MNIST"
                st.rerun()

    with col_c:
        with st.container(border=True):
            st.markdown("##### 3. CircuitAI")
            st.caption("Agente Conversacional Especializado y RAG Documental")
            st.markdown(
                """
                - **Circuitos y Dispositivos**: Clasificación temática con `qwen2.5:1.5b` y generación mediante el modelo local `circuitai`.
                - **Consulta Documental RAG**: Extracción PDF con `PyPDFLoader` e indexación persistente en `ChromaDB` (`nomic-embed-text`).
                - **Recuperación Híbrida**: Similitud semántica, coincidencia léxica y expansión de fragmentos vecinos con `llama-documental`.
                """
            )
            if st.button("Abrir módulo CircuitAI", key="home_btn_circuitai", type="primary", width="stretch"):
                st.session_state["active_section"] = "CircuitAI"
                st.rerun()

    # =========================================================================
    # 2. CONVENCIÓN DE TRAZABILIDAD Y RIGOR ACADÉMICO
    # =========================================================================
    st.markdown("#### Convención de Trazabilidad Científica de Resultados")
    t_col1, t_col2, t_col3 = st.columns(3)
    with t_col1:
        with st.container(border=True):
            st.markdown(
                '<span class="tam-badge tam-badge-orig">Resultado Original Scratchpad</span>',
                unsafe_allow_html=True,
            )
            st.write(
                "Código fuente, salidas de consola y gráficas PNG almacenadas directamente en las celdas "
                "del cuaderno `scratchpad_General.ipynb`."
            )
    with t_col2:
        with st.container(border=True):
            st.markdown(
                '<span class="tam-badge tam-badge-comp">Resultado Complementario task_MNIST</span>',
                unsafe_allow_html=True,
            )
            st.write(
                "Pesos preentrenados (`.keras`), métricas registradas en JSON y reportes de evaluación "
                "provenientes del proyecto `task_MNIST`."
            )
    with t_col3:
        with st.container(border=True):
            st.markdown(
                '<span class="tam-badge tam-badge-exp">Nuevo Experimento Interactivo</span>',
                unsafe_allow_html=True,
            )
            st.write(
                "Resultados calculados bajo demanda por el usuario dentro de **TAM Lab** al ajustar "
                "parámetros y ejecutar simulaciones en vivo."
            )

    # =========================================================================
    # 3. DIAGNÓSTICO TÉCNICO LIGERO EN SECCIÓN EXPANDIBLE (SIN TRUNCAMIENTO)
    # =========================================================================
    with st.expander("Diagnóstico Técnico del Entorno, Existencia de Activos y Verificación Criptográfica SHA-256", expanded=False):
        st.caption(
            "Inspección ligera no bloqueante. Diferencia entre: (1) disponibilidad de recursos del sistema, "
            "(2) existencia de archivos locales en `TAM_Lab` y (3) verificación criptográfica SHA-256 calculada sobre los activos."
        )

        diag = get_lightweight_diagnostic()
        tf_loaded = "tensorflow" in sys.modules
        lc_loaded = "langchain" in sys.modules or "langchain_ollama" in sys.modules
        chroma_loaded = "chromadb" in sys.modules or "langchain_chroma" in sys.modules

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Python (.venv)", f"{diag.python_version}")
            st.caption(f"Plataforma: {diag.platform_info}")
        with m2:
            st.metric("CPU Disponible", f"{diag.cpu_cores} núcleos")
            st.caption("Modo: CPU local (sin GPU)")
        with m3:
            st.metric("RAM Disponible", f"{diag.ram_available_gb:.2f} GB")
            st.caption(f"RAM Total: {diag.ram_total_gb:.2f} GB")
        with m4:
            st.metric("TensorFlow", "Cargado" if tf_loaded else "Diferido")
            st.caption(
                f"LangChain: {'Cargado' if lc_loaded else 'Diferido'} · "
                f"ChromaDB: {'Cargado' if chroma_loaded else 'Diferido'}"
            )

        d_col1, d_col2 = st.columns(2)

        with d_col1:
            st.markdown("**1. Disponibilidad del Servicio Local Ollama y Modelos**")
            if diag.ollama_service_active:
                st.success("Servicio Ollama activo en `127.0.0.1:11434`.")
            elif diag.ollama_binary_found:
                st.warning(
                    "Binario `ollama` detectado, pero el servicio no responde. "
                    "Inícielo con `sudo systemctl start ollama` o `ollama serve`."
                )
            else:
                st.info(
                    "Servicio Ollama no disponible. Los módulos Inicio, Scratchpad y MNIST "
                    "operan con total normalidad sin requerir Ollama."
                )

            present_set = {m.split(":")[0] for m in diag.ollama_models_available} | set(
                diag.ollama_models_available
            )
            ollama_rows = []
            for req_model in REQUIRED_OLLAMA_MODELS:
                base_req = req_model.split(":")[0]
                is_ready = diag.ollama_service_active and (
                    (req_model in present_set) or (base_req in present_set)
                )
                ollama_rows.append(
                    {
                        "Modelo de Ollama": req_model,
                        "Disponibilidad en servicio": (
                            "Disponible"
                            if is_ready
                            else ("Servicio inactivo" if not diag.ollama_service_active else "No detectado")
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(ollama_rows), width="stretch", hide_index=True)

        with d_col2:
            st.markdown("**2. Comprobación de Existencia de Archivos Internos (`TAM_Lab`)**")
            asset_rows = [
                {
                    "Activo local en TAM_Lab": name,
                    "Comprobación de existencia": "Archivo presente" if exists else "Archivo ausente",
                }
                for name, exists in diag.assets_status.items()
            ]
            st.dataframe(pd.DataFrame(asset_rows), width="stretch", hide_index=True)

        st.markdown("**3. Verificación Criptográfica SHA-256 Realmente Ejecutada sobre Activos Internos**")
        st.caption(
            "Calcula en tiempo real el resumen SHA-256 de los 10 archivos críticos internos de `TAM_Lab` "
            "(notebooks, pesos `.keras`, métricas JSON, prompts y código base de CircuitAI) sin acceder a los directorios originales."
        )
        sha_rows = verify_internal_assets_sha256()
        st.dataframe(pd.DataFrame(sha_rows), width="stretch", hide_index=True)
