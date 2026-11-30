"""
Vista completa del módulo CircuitAI (Etapa 7).

Integra el agente conversacional especializado en Circuitos y Dispositivos
y el sistema de Consulta Documental RAG de `CircuitAI` dentro de `TAM_Lab`:
- Cero importación de `LangChain` o `ChromaDB` en el nivel superior del módulo (`top-level`).
  Se importan de manera diferida únicamente cuando el usuario envía una consulta o procesa un PDF.
- Verificación ligera de disponibilidad del servicio local de Ollama (`http://127.0.0.1:11434`)
  y diagnóstico detallado de los 5 modelos diferenciando entre:
  a) Modelos requeridos directamente en tiempo de ejecución (`qwen2.5:1.5b`, `circuitai`,
     `nomic-embed-text`, `llama-documental`).
  b) Modelos base empleados en la construcción de los Modelfiles (`qwen2.5:1.5b`, `llama3.2:1b`).
- Si el servicio Ollama o algún modelo requerido para una pestaña no está disponible,
  deshabilita de forma segura la acción correspondiente y presenta los comandos exactos
  para solucionarlo sin lanzar excepciones no controladas ni bloquear `Inicio`, `Scratchpad` o `MNIST`.
- Gestión independiente de historiales conversacionales en `st.session_state` y caché
  vectorial aislada en `TAM_Lab/.rag_cache/`.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
import streamlit as st

from config.settings import OLLAMA_BASE_URL, REQUIRED_OLLAMA_MODELS, get_lightweight_diagnostic


# =============================================================================
# 1. FORMATO LATEX Y DIAGNÓSTICO DE MODELOS DE OLLAMA
# =============================================================================

def formatear_respuesta(texto: str) -> str:
    """Adapta los delimitadores LaTeX a Markdown de Streamlit (idéntico a CircuitAI/app.py)."""
    return (
        texto.replace(r"\[", "\n$$\n")
        .replace(r"\]", "\n$$\n")
        .replace(r"\(", "$")
        .replace(r"\)", "$")
    )


@dataclass
class CircuitAIOllamaStatus:
    """Diagnóstico estructurado del servicio Ollama y de los modelos requeridos."""

    service_active: bool
    binary_found: bool
    installed_models: List[str]
    model_presence: Dict[str, bool]

    @property
    def circuits_ready(self) -> bool:
        return (
            self.service_active
            and self.model_presence.get("qwen2.5:1.5b", False)
            and self.model_presence.get("circuitai", False)
        )

    @property
    def rag_ready(self) -> bool:
        return (
            self.service_active
            and self.model_presence.get("nomic-embed-text", False)
            and self.model_presence.get("llama-documental", False)
        )


MODEL_SPECS: List[Dict[str, str]] = [
    {
        "name": "qwen2.5:1.5b",
        "category": "Requerido directo + Modelo base",
        "role": "Clasificador temático en LangChain (ChatOllama) y modelo base de Modelfile",
        "remediation": "ollama pull qwen2.5:1.5b",
    },
    {
        "name": "circuitai",
        "category": "Requerido directo (Personalizado)",
        "role": "Generación especializada en Circuitos y Dispositivos (subprocess ollama run)",
        "remediation": "ollama create circuitai -f core/circuitai/Modelfile",
    },
    {
        "name": "nomic-embed-text",
        "category": "Requerido directo (Embeddings)",
        "role": "Vectorización semántica de fragmentos PDF para ChromaDB (OllamaEmbeddings)",
        "remediation": "ollama pull nomic-embed-text",
    },
    {
        "name": "llama-documental",
        "category": "Requerido directo (Personalizado)",
        "role": "Generación de respuestas documentales RAG (subprocess ollama run)",
        "remediation": "ollama create llama-documental -f core/circuitai/Modelfile.documental",
    },
    {
        "name": "llama3.2:1b",
        "category": "Modelo base (Modelfile.documental)",
        "role": "Modelo base utilizado por Ollama para construir llama-documental",
        "remediation": "ollama pull llama3.2:1b",
    },
]


def check_circuitai_ollama_status(override_diag=None) -> CircuitAIOllamaStatus:
    """
    Evalúa la disponibilidad de `http://127.0.0.1:11434` y de cada uno de los 5 modelos
    sin cargar ningún modelo en memoria ni importar LangChain.
    """
    diag = override_diag if override_diag is not None else get_lightweight_diagnostic()
    installed = list(diag.ollama_models_available)
    normalized_set = set(installed) | {m.split(":")[0] for m in installed}

    presence: Dict[str, bool] = {}
    for spec in MODEL_SPECS:
        m_name = spec["name"]
        base_name = m_name.split(":")[0]
        if ":" in m_name:
            presence[m_name] = m_name in installed
        else:
            presence[m_name] = (m_name in normalized_set) or (f"{base_name}:latest" in installed)

    return CircuitAIOllamaStatus(
        service_active=diag.ollama_service_active,
        binary_found=diag.ollama_binary_found,
        installed_models=installed,
        model_presence=presence,
    )


def get_loaded_ollama_models(timeout_sec: float = 1.0) -> List[Dict[str, str]]:
    """
    Consulta `GET /api/ps` en el servicio local de Ollama para listar los modelos
    que se encuentran actualmente residentes en memoria RAM (`llama-server`).
    """
    loaded: List[Dict[str, str]] = []
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL.rstrip('/')}/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                for item in payload.get("models", []):
                    name = item.get("name", "")
                    size_bytes = int(item.get("size", 0) or 0)
                    size_mb = f"{size_bytes / (1024 * 1024):.1f} MB" if size_bytes > 0 else "N/D"
                    expires_at = item.get("expires_at", "N/D")
                    base_name = name.split(":")[0]
                    is_tam_model = (name in REQUIRED_OLLAMA_MODELS) or (base_name in REQUIRED_OLLAMA_MODELS)
                    loaded.append(
                        {
                            "Modelo en RAM": name,
                            "Tamaño en Memoria": size_mb,
                            "Uso en TAM Lab": "Sí (CircuitAI)" if is_tam_model else "Externo / Otro",
                            "Expiración (keep_alive)": str(expires_at),
                        }
                    )
    except Exception:
        pass
    return loaded


def unload_ollama_model_from_ram(model_name: str, is_embedding: bool = False, timeout_sec: float = 5.0) -> tuple[bool, str]:
    """
    Solicita a Ollama liberar de la memoria RAM un modelo cargado enviando `keep_alive: 0`
    sin eliminar sus archivos en disco ni detener el servicio `ollama serve`.
    """
    endpoint = "/api/embed" if is_embedding else "/api/generate"
    payload_dict: Dict[str, object] = {"model": model_name, "keep_alive": 0}
    if is_embedding:
        payload_dict["input"] = ""
    data = json.dumps(payload_dict).encode("utf-8")
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL.rstrip('/')}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                return True, f"Modelo `{model_name}` descargado de la memoria RAM."
            return False, f"Respuesta HTTP inesperada ({resp.status}) al descargar `{model_name}`."
    except Exception as exc:
        if not is_embedding:
            return unload_ollama_model_from_ram(model_name, is_embedding=True, timeout_sec=timeout_sec)
        return False, f"No se pudo descargar `{model_name}` de RAM: {exc}"


def _init_circuitai_session_state() -> None:
    """
    Inicializa en `st.session_state` las mismas claves independientes del proyecto
    original `CircuitAI/app.py`.
    """
    valores_iniciales = {
        "chat_circuitos": [],
        "chat_documentos": [],
        "tool_rag": None,
        "chroma_db": None,
        "nombre_pdf": None,
        "descripcion_pdf": None,
        "fragmentos": 0,
        "carga_pdf_version": 0,
    }
    for clave, valor in valores_iniciales.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


# =============================================================================
# 2. SECCIÓN DE FUNDAMENTACIÓN ACADÉMICA Y DIAGNÓSTICO DE OLLAMA
# =============================================================================

def _render_academic_foundation_expander() -> None:
    """
    Presenta la fundamentación teórica y arquitectónica de CircuitAI con ecuaciones
    en `st.latex`, diferenciando explícitamente los conceptos teóricos generales de
    los mecanismos implementados en `core/circuitai/modelo.py` y `core/circuitai/rag.py`.
    """
    with st.expander(
        "Fundamentación Académica: Arquitectura del Agente, Clasificación, Embeddings y RAG Híbrido",
        expanded=False,
    ):
        st.markdown("#### 1. Arquitectura General del Agente y Modelos Locales")
        st.markdown(
            """
            **CircuitAI** opera íntegramente en ejecución local sobre CPU mediante **Ollama**, **LangChain** y **ChromaDB**, dividido en dos subsistemas independientes:
            - **Subsistema 1 — Circuitos y Dispositivos (`core/circuitai/modelo.py`)**:
              1. **Clasificación temática (*Guardrail*)**: Una cadena LCEL (`prompt | llm_clasificador | StrOutputParser()`) invoca `ChatOllama(model="qwen2.5:1.5b", temperature=0.1, repeat_penalty=1.1, num_ctx=2048, num_thread=4, num_predict=16)` con `PROMPT_CLASIFICADOR` (*few-shot prompting* con 5 ejemplos `VALIDO` y 3 ejemplos `INVALIDO`, incluyendo inyección de prompt).
              2. **Decisión determinista**: Si la respuesta normalizada (`strip().upper()`) es distinta de `"VALIDO"`, retorna inmediatamente `MENSAJE_RECHAZO` sin invocar al modelo generador.
              3. **Generación especializada**: Si es `"VALIDO"`, ejecuta `subprocess.run(["ollama", "run", "circuitai", pregunta], capture_output=True, text=True, check=True, timeout=180)`, donde `circuitai` está construido a partir de `Modelfile` (`FROM qwen2.5:1.5b`, `temperature 0.3`, `top_p 0.8`, `top_k 20`, `repeat_penalty 1.1`, `num_ctx 2048`, `num_predict 256`).
              4. **Independencia por turno**: Tal como se diseñó en el código original, cada pregunta se envía de manera autónoma al modelo sin concatenar turnos previos en el prompt.
            """
        )

        st.markdown("#### 2. Fragmentación Documental, Embeddings y Similitud Semántica")
        st.markdown(
            "En el **Subsistema 2 — Consulta Documental RAG (`core/circuitai/rag.py`)**, el PDF cargado junto con su "
            "**descripción obligatoria** se extrae con `PyPDFLoader` y se divide mediante `RecursiveCharacterTextSplitter` "
            "con tamaño de fragmento $L = 1500$ caracteres y solapamiento $O = 300$ caracteres. Cada fragmento $d_i$ "
            "se proyecta a un espacio vectorial denso $\\mathbf{e}(d_i) \\in \\mathbb{R}^D$ mediante el modelo de embeddings "
            "`nomic-embed-text` y se almacena en **ChromaDB** bajo una carpeta identificada por el hash criptográfico:"
        )
        st.latex(
            r"""
            \text{ID}_{\text{documento}} = \text{SHA-256}\!\left(\text{bytes}_{\text{PDF}} \;\|\; \texttt{"nomic-embed-text-1500-300-v2"}\right)
            """
        )
        st.markdown(
            "*Fundamento teórico de recuperación vectorial*: En un espacio de embeddings normalizados, la cercanía "
            "semántica entre una consulta $q$ y un fragmento $d_i$ se cuantifica mediante la **similitud coseno** "
            "(o equivalentemente la distancia L2/coseno en el índice HNSW de ChromaDB):"
        )
        st.latex(
            r"""
            \text{sim}_{\cos}(q, d_i) = \frac{\langle \mathbf{e}(q), \, \mathbf{e}(d_i) \rangle}{\|\mathbf{e}(q)\|_2 \, \|\mathbf{e}(d_i)\|_2}
            """
        )

        st.markdown("#### 3. Formulación Exacta de la Recuperación Híbrida Implementada en `rag.py`")
        st.markdown(
            "*(Diferenciación entre teoría general y procedimiento real del código)*: En lugar de emplear un "
            "ponderador teórico estándar como BM25 o *Reciprocal Rank Fusion* (RRF), la herramienta `BUSCAR_EN_DOCUMENTO` "
            "de `rag.py` implementa un **esquema híbrido propio en 5 etapas** sobre los fragmentos indexados:"
        )
        st.markdown(
            "1. **Puntuación por rango semántico ($S_{\\text{sem}}$)**: El `retriever` de ChromaDB recupera los "
            "$K = 4$ fragmentos más cercanos. Al fragmento ubicado en la posición $r \\in \\{0, 1, 2, 3\\}$ (con índice "
            "`chunk_index` $= i$) se le asigna un peso decreciente lineal:"
        )
        st.latex(
            r"""
            S_{\text{sem}}(i) = \frac{K - r}{K}, \quad r \in \{0, 1, \dots, K-1\}, \quad K = 4
            """
        )
        st.markdown(
            "2. **Puntuación léxica complementaria ($S_{\\text{lex}}$)**: El texto se normaliza en NFD eliminando tildes "
            "(`unicodedata`), se extraen palabras alfanuméricas de longitud $> 2$ y se filtran `20` palabras vacías "
            "(`exclusiones`). Sea $T(q)$ el conjunto de términos de la consulta y $T(d_i)$ el del fragmento $i$; "
            "se suma a cada fragmento del documento la proporción de términos coincidentes:"
        )
        st.latex(
            r"""
            S_{\text{lex}}(i) = \frac{|T(q) \cap T(d_i)|}{|T(q)|} \quad (\text{si } |T(q)| > 0)
            """
        )
        st.markdown(
            "3. **Penalización de índices y tablas de contenido**: Si el texto del fragmento $i$ contiene $8$ o más "
            "puntos consecutivos (`re.search(r\"\\.{8,}\", texto)`), la puntuación acumulada se multiplica por un factor "
            "de amortiguamiento $\\alpha = 0.2$:"
        )
        st.latex(
            r"""
            S_{\text{final}}(i) = \begin{cases}
            0.2 \, \left(S_{\text{sem}}(i) + S_{\text{lex}}(i)\right), & \text{si } d_i \text{ contiene } \texttt{........} \\
            S_{\text{sem}}(i) + S_{\text{lex}}(i), & \text{en otro caso}
            \end{cases}
            """
        )
        st.markdown(
            "4. **Selección Top-2, expansión de fragmentos vecinos y presupuesto de contexto**: Se eligen los `2` "
            "fragmentos con mayor $S_{\\text{final}}(i)$ (`most_common(2)`) y para cada uno se añaden sus fragmentos "
            "vecinos con desplazamientos $\\Delta \\in (0, +1, +2, -1)$ que existan en el documento. Recorriendo en ese "
            "orden de prioridad, se acumulan fragmentos sin superar el límite de **`7500` caracteres** (sumando `30` caracteres "
            "de margen por fragmento) y finalmente se reordenan por `sorted(elegidos)` para restaurar el orden "
            "cronológico de lectura con prefijo `[Pág. X]`."
        )
        st.markdown(
            "5. **Generación condicionada (`responder_documento`)**: El contexto recuperado se inyecta en el prompt "
            "instructivo en español y se ejecuta `subprocess.run([\"ollama\", \"run\", \"llama-documental\", prompt], timeout=300)` "
            "(`FROM llama3.2:1b`, `temperature 0.3`, `top_p 0.9`, `repeat_penalty 1.15`, `num_ctx 4096`, `num_thread 6`, `num_predict 512`)."
        )

        st.markdown("#### 4. Limitaciones Técnicas Documentadas")
        st.markdown(
            """
            - **Capacidad de razonamiento de modelos ligeros (1B–1.5B)**: `llama3.2:1b` y `qwen2.5:1.5b` están optimizados para ejecutarse en CPU con bajo consumo de RAM, pero pueden mezclar apartados normativos complejos o cometer imprecisiones aritméticas.
            - **Clasificación temática y seguridad frente a Prompt Injection**: `PROMPT_CLASIFICADOR` reduce significativamente las consultas fuera de dominio mediante ejemplos *few-shot*, pero las pruebas superadas constituyen una validación funcional y **no representan una garantía absoluta de seguridad, exactitud o resistencia frente a ataques adversariales de *prompt injection***.
            - **Consultas sin memoria multiturno en el prompt**: Aunque la interfaz conserva el historial completo en `st.session_state`, cada consulta se procesa de forma independiente frente al modelo local.
            - **PDFs escaneados sin capa de texto**: `PyPDFLoader` extrae texto embebido; documentos digitalizados como imagen sin OCR producen un error controlado (`"No se encontró texto en el PDF."`).
            """
        )


def _render_ollama_diagnostic_banner(status: CircuitAIOllamaStatus) -> None:
    """Muestra el panel diagnóstico de Ollama y sus modelos sin bloquear la aplicación."""
    with st.expander(
        "Diagnóstico del Servicio Local Ollama y Modelos Requeridos "
        f"({'Servicio Activo' if status.service_active else 'Servicio Inactivo'})",
        expanded=not (status.circuits_ready and status.rag_ready),
    ):
        if status.service_active:
            st.success(
                f"Servicio local de Ollama activo en `{OLLAMA_BASE_URL}`. "
                f"Circuitos y Dispositivos: **{'Listo' if status.circuits_ready else 'Faltan modelos'}** | "
                f"Consulta Documental RAG: **{'Listo' if status.rag_ready else 'Faltan modelos'}**."
            )
        else:
            st.warning(
                f"⚠️ **El servicio local de Ollama (`{OLLAMA_BASE_URL}`) no está disponible en este momento.**\n\n"
                "Los módulos **Inicio**, **Scratchpad** y **MNIST** continúan funcionando con total normalidad. "
                "Para activar las funciones conversacionales de **CircuitAI**, inicie el servicio en una terminal:\n\n"
                "```bash\n"
                "systemctl is-active ollama\n"
                "sudo systemctl start ollama\n"
                "# O en modo usuario:\n"
                "ollama serve\n"
                "```"
            )

        rows = []
        for spec in MODEL_SPECS:
            m_name = spec["name"]
            is_ok = status.model_presence.get(m_name, False)
            rows.append(
                {
                    "Modelo": m_name,
                    "Tipo / Nivel": spec["category"],
                    "Función en CircuitAI": spec["role"],
                    "Estado": "Disponible" if is_ok else "No detectado",
                    "Comando de instalación / creación": "—" if is_ok else spec["remediation"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if status.service_active:
            st.divider()
            st.markdown("**Gestión Manual de Memoria RAM de Modelos Cargados en Ollama (`ollama ps`)**")
            st.caption(
                "Advertencia: Ollama opera como un servicio local compartido (`127.0.0.1:11434`). "
                "Liberar un modelo de la memoria RAM descarga su subproceso `llama-server` sin eliminar "
                "sus archivos en disco, pero puede afectar a otras aplicaciones locales que lo estén utilizando en ese instante."
            )
            loaded_models = get_loaded_ollama_models()
            if not loaded_models:
                st.info("Actualmente no hay ningún modelo de Ollama cargado en memoria RAM (`0 MB` en runners).")
            else:
                st.dataframe(pd.DataFrame(loaded_models), width="stretch", hide_index=True)
                tam_loaded_names = [
                    m["Modelo en RAM"]
                    for m in loaded_models
                    if m["Uso en TAM Lab"] == "Sí (CircuitAI)"
                ]
                col_u1, col_u2 = st.columns([2, 1])
                with col_u1:
                    target_unload = st.selectbox(
                        "Seleccione los modelos de TAM Lab a liberar de la memoria RAM:",
                        options=["Todos los modelos de TAM Lab cargados"] + tam_loaded_names,
                        key="ollama_unload_selector",
                    )
                with col_u2:
                    st.write("")
                    if st.button(
                        "Liberar de memoria RAM",
                        key="btn_unload_ollama_ram",
                        width="stretch",
                        disabled=len(tam_loaded_names) == 0,
                    ):
                        to_unload = (
                            tam_loaded_names
                            if target_unload == "Todos los modelos de TAM Lab cargados"
                            else [target_unload]
                        )
                        messages = []
                        for m_unload in to_unload:
                            is_emb = "nomic-embed-text" in m_unload
                            ok, msg = unload_ollama_model_from_ram(m_unload, is_embedding=is_emb)
                            messages.append(msg)
                        st.session_state["ollama_unload_feedback"] = " | ".join(messages)
                        st.rerun()

            feedback = st.session_state.pop("ollama_unload_feedback", None)
            if feedback:
                st.success(feedback)


# =============================================================================
# 3. RENDERIZADO PRINCIPAL DEL MÓDULO CIRCUITAI
# =============================================================================

def render(override_ollama_status: CircuitAIOllamaStatus | None = None) -> None:
    """Renderiza el módulo CircuitAI conservando su interfaz y comportamiento original."""
    _init_circuitai_session_state()

    st.subheader("CircuitAI — Asistente Académico de Inteligencia Artificial Local")
    st.caption(
        "Integración de los dos módulos de `CircuitAI`: Chatbot especializado en Circuitos y Dispositivos "
        "(`qwen2.5:1.5b` + `circuitai`) y Consulta Documental mediante RAG (`nomic-embed-text` + `ChromaDB` + `llama-documental`)."
    )

    ollama_status = (
        override_ollama_status
        if override_ollama_status is not None
        else check_circuitai_ollama_status()
    )

    _render_ollama_diagnostic_banner(ollama_status)
    _render_academic_foundation_expander()

    tab_circuitos, tab_documentos = st.tabs([
        "Circuitos y Dispositivos",
        "Consulta documental",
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
                st.caption("Clasificador: qwen2.5:1.5b | Generador: circuitai")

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
                    width="stretch",
                ):
                    st.session_state.chat_circuitos = []
                    st.rerun()

        with chat:
            st.subheader("Circuitos y Dispositivos")
            st.caption(
                "Realiza cualquier consulta relacionada "
                "con la asignatura."
            )

            if not ollama_status.circuits_ready:
                missing_c = [
                    m for m in ("qwen2.5:1.5b", "circuitai")
                    if not ollama_status.model_presence.get(m, False)
                ]
                if not ollama_status.service_active:
                    st.info(
                        "ℹ️ El servicio local de Ollama no está activo. Inicie Ollama para habilitar el envío de preguntas."
                    )
                else:
                    st.warning(
                        f"⚠️ Faltan modelos requeridos para este módulo: `{', '.join(missing_c)}`. "
                        "Consulte los comandos en el panel de diagnóstico superior."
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
                key="entrada_circuitos",
                disabled=not ollama_status.circuits_ready,
            )

            if pregunta:
                st.session_state.chat_circuitos.append({
                    "role": "user",
                    "content": pregunta,
                })

                with historial:
                    with st.chat_message("user"):
                        st.markdown(pregunta)

                    with st.chat_message("assistant"):
                        with st.spinner("Clasificando consulta y generando respuesta con el modelo local..."):
                            try:
                                # Importación diferida para no cargar LangChain en el arranque de TAM_Lab
                                from core.circuitai.modelo import responder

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
                    "content": respuesta,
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
                    key=f"archivo_pdf_{st.session_state.carga_pdf_version}",
                )

                descripcion = st.text_area(
                    "Descripción obligatoria",
                    placeholder="Describe el contenido del documento.",
                    key=f"descripcion_pdf_{st.session_state.carga_pdf_version}",
                )

                procesar = st.button(
                    "Procesar documento",
                    key="btn_procesar_documento",
                    width="stretch",
                    disabled=(
                        not ollama_status.rag_ready
                        or archivo is None
                        or not descripcion.strip()
                    ),
                )

                if procesar:
                    with st.spinner("Procesando documento e indexando embeddings en TAM_Lab/.rag_cache/..."):
                        try:
                            # Importación diferida para no cargar ChromaDB ni PyPDFLoader al iniciar TAM_Lab
                            from core.circuitai.rag import (
                                cargar_pdf_con_descripcion,
                                crear_herramienta,
                            )

                            chroma_db, fragmentos = cargar_pdf_con_descripcion(
                                archivo,
                                descripcion,
                            )

                            herramienta = crear_herramienta(
                                chroma_db,
                                descripcion,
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
                    st.caption(st.session_state.descripcion_pdf)
                    st.write(f"Fragmentos: {st.session_state.fragmentos}")

                    if st.button(
                        "Retirar documento",
                        key="btn_retirar_documento",
                        width="stretch",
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
                st.caption("Base vectorial persistente (TAM_Lab/.rag_cache)")

                st.divider()

                if st.button(
                    "Nueva conversación",
                    key="limpiar_documentos",
                    width="stretch",
                ):
                    st.session_state.chat_documentos = []
                    st.rerun()

        with chat_doc:
            st.subheader("Consulta documental")
            st.caption(
                "Realiza preguntas sobre el contenido "
                "de un documento PDF."
            )

            if not ollama_status.rag_ready:
                missing_r = [
                    m for m in ("nomic-embed-text", "llama-documental")
                    if not ollama_status.model_presence.get(m, False)
                ]
                if not ollama_status.service_active:
                    st.info(
                        "ℹ️ El servicio local de Ollama no está activo. Inicie Ollama para procesar y consultar documentos PDF."
                    )
                else:
                    st.warning(
                        f"⚠️ Faltan modelos requeridos para consulta documental: `{', '.join(missing_r)}`. "
                        "Consulte los comandos en el panel de diagnóstico superior."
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
                            with st.expander("Información recuperada"):
                                st.write(mensaje["fuentes"])

            pregunta_doc = st.chat_input(
                "Pregunta sobre el documento...",
                key="entrada_documentos",
                disabled=(
                    not ollama_status.rag_ready
                    or st.session_state.tool_rag is None
                ),
            )

            if pregunta_doc:
                st.session_state.chat_documentos.append({
                    "role": "user",
                    "content": pregunta_doc,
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
                                from core.circuitai.rag import responder_documento

                                respuesta_doc, fuentes = responder_documento(
                                    pregunta_doc,
                                    st.session_state.tool_rag,
                                )
                            except Exception as error:
                                print(error)
                                respuesta_doc = "Error al consultar el documento."

                        st.markdown(formatear_respuesta(respuesta_doc))

                        if fuentes:
                            with st.expander("Información recuperada"):
                                st.write(fuentes)

                st.session_state.chat_documentos.append({
                    "role": "assistant",
                    "content": respuesta_doc,
                    "fuentes": fuentes,
                })
