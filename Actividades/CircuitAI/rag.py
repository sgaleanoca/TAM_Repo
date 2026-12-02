import hashlib
import json
import os
import re
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import Tool
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from harness.documental import (
    MODELO_DOCUMENTAL,
    MODELO_VERIFICADOR,
    OLLAMA_HOST,
    PALABRAS_MARCO_RESPUESTA,
    ResultadoDocumental,
    clasificar_tipo_consulta,
    configurar_diagnostico,
    consultar_documento,
    diagnostico_activo,
    expandir_raices_sinonimos,
    extraer_palabras_contenido,
    extraer_raices_contenido,
    raiz_simple,
)


# =============================================================================
# CONFIGURACION GENERAL
# =============================================================================

OLLAMA_MODEL = MODELO_DOCUMENTAL
EMBEDDING_MODEL = "nomic-embed-text"

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
K = 6
K_AMPLIADO = 10

LIMITE_CONTEXTO = 6000
LIMITE_CONTEXTO_AMPLIADO = 7200

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".rag_cache"
CACHE_DIR.mkdir(exist_ok=True)


def get_embeddings():
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_HOST,
    )


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return texto


def palabras(texto: str) -> list[str]:
    return extraer_palabras_contenido(texto)


def _es_tabla_contenido(texto: str) -> bool:
    return bool(re.search(r"\.{8,}", texto))


def _extraer_codigos_y_articulos(texto: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)+\b", texto))


# =============================================================================
# CARGA Y PROCESAMIENTO DEL PDF (CON CACHE SHA-256 E IDENTIFICADOR DE ESTADO)
# =============================================================================

def cargar_pdf_con_estado(archivo, descripcion: str) -> tuple[Chroma, int, bool, str]:
    """Carga o recupera del caché persistente un documento PDF.

    Retorna (chroma_db, cantidad_fragmentos, desde_cache, doc_id).
    """
    inicio = time.perf_counter()

    if not descripcion or not descripcion.strip():
        raise ValueError("La descripción es obligatoria.")

    if not archivo.name.lower().endswith(".pdf"):
        raise ValueError("El archivo debe ser un PDF.")

    contenido = archivo.getvalue()
    if not contenido:
        raise ValueError("El archivo PDF está vacío.")

    # Identificador basado en el contenido y la configuración (compatible con .rag_cache)
    identificador = hashlib.sha256(
        contenido
        + f"{EMBEDDING_MODEL}-{CHUNK_SIZE}-{CHUNK_OVERLAP}-v2".encode()
    ).hexdigest()

    ruta_db = CACHE_DIR / identificador
    marcador = ruta_db / "indexado.ok"

    # Recuperar una base de datos existente desde caché
    if marcador.exists():
        chroma_db = Chroma(
            collection_name="documento",
            embedding_function=get_embeddings(),
            persist_directory=str(ruta_db),
        )
        cantidad = len(chroma_db.get(include=[])["ids"])
        if cantidad > 0:
            if diagnostico_activo():
                print(
                    f"[RAG] Índice recuperado desde caché ({identificador[:12]}) "
                    f"en {time.perf_counter() - inicio:.2f} s ({cantidad} fragmentos)."
                )
            return chroma_db, cantidad, True, identificador

    # Guardar temporalmente el PDF para extracción con PyPDFLoader
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporal:
        temporal.write(contenido)
        ruta = temporal.name

    try:
        try:
            docs = PyPDFLoader(ruta).load()
        except Exception as exc:
            raise ValueError(
                f"No fue posible leer el archivo PDF (archivo dañado o protegido): {exc}"
            ) from exc
    finally:
        if os.path.exists(ruta):
            os.remove(ruta)

    # Fragmentación
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    split_docs = text_splitter.split_documents(docs)
    split_docs = [doc for doc in split_docs if doc.page_content.strip()]

    if not split_docs:
        raise ValueError(
            "No se encontró texto procesable en el PDF. "
            "Es posible que el documento esté compuesto únicamente por imágenes escaneadas."
        )

    # Identificar posición, origen y metadatos reales de página
    for indice, doc in enumerate(split_docs):
        doc.metadata["source"] = archivo.name
        doc.metadata["descripcion"] = descripcion
        doc.metadata["chunk_index"] = indice
        doc.metadata["doc_id"] = identificador

    # Limpiar una indexación incompleta anterior en el mismo hash
    chroma_db = Chroma(
        collection_name="documento",
        embedding_function=get_embeddings(),
        persist_directory=str(ruta_db),
    )

    existentes = chroma_db.get(include=[])["ids"]
    if existentes:
        chroma_db.delete(ids=existentes)

    # Generar y almacenar embeddings con Ollama (Nomic Embed Text)
    inicio_embeddings = time.perf_counter()
    try:
        chroma_db.add_documents(
            documents=split_docs,
            ids=[f"chunk_{i}" for i in range(len(split_docs))],
        )
    except Exception as exc:
        raise ConnectionError(
            f"Error al generar embeddings con Ollama ({EMBEDDING_MODEL}): {exc}"
        ) from exc

    marcador.write_text("OK", encoding="utf-8")

    if diagnostico_activo():
        print(
            f"[RAG] Indexación nueva ({identificador[:12]}): {len(split_docs)} fragmentos, "
            f"embeddings={time.perf_counter() - inicio_embeddings:.2f} s, "
            f"total={time.perf_counter() - inicio:.2f} s."
        )

    return chroma_db, len(split_docs), False, identificador


def cargar_pdf_con_descripcion(archivo, descripcion: str) -> tuple[Chroma, int]:
    """Interfaz compatible que retorna (chroma_db, cantidad_fragmentos)."""
    chroma_db, cantidad, _, _ = cargar_pdf_con_estado(archivo, descripcion)
    return chroma_db, cantidad


# =============================================================================
# RECUPERACION DOCUMENTAL HIBRIDA (ESPECIFICA, GENERAL Y RESUMEN)
# =============================================================================

def crear_herramienta(
    chroma_db: Chroma,
    descripcion: str,
    doc_id: Optional[str] = None,
    nombre_archivo: Optional[str] = None,
) -> Tool:
    """Crea la herramienta de búsqueda estrictamente aislada al documento activo."""
    datos_indice = chroma_db.get(include=["documents", "metadatas"])

    fragmentos: dict[int, dict[str, Any]] = {}
    raices_por_fragmento: dict[int, set[str]] = {}
    paginas_totales: set[int] = set()

    for texto, metadata in zip(
        datos_indice["documents"],
        datos_indice["metadatas"],
    ):
        indice = int(metadata["chunk_index"])
        pagina = int(metadata.get("page", 0)) + 1
        paginas_totales.add(pagina)
        fragmentos[indice] = {
            "texto": texto,
            "metadata": metadata,
            "pagina": pagina,
            "es_toc": _es_tabla_contenido(texto),
        }
        raices_por_fragmento[indice] = extraer_raices_contenido(texto)

    indices_ordenados = sorted(fragmentos.keys())
    total_fragmentos = len(indices_ordenados)
    total_paginas = len(paginas_totales)

    # Detectar encabezados/pies repetidos en >=40% de las páginas (agnóstico al dominio)
    encabezados_doc: set[str] = set()
    if total_paginas >= 4:
        conteo_enc: Counter[str] = Counter()
        por_pagina: dict[int, set[str]] = {}
        for idx in indices_ordenados:
            pag = fragmentos[idx]["pagina"]
            lineas = [l.strip() for l in fragmentos[idx]["texto"].splitlines() if l.strip()]
            for linea in lineas[:3]:
                canon = re.sub(r"\b\d+\b", "#", re.sub(r"\s+", " ", linea)).strip()
                if 15 <= len(canon) <= 150:
                    por_pagina.setdefault(pag, set()).add(canon)
        for canons in por_pagina.values():
            for c in canons:
                conteo_enc[c] += 1
        umbral_enc = max(3, int(total_paginas * 0.4))
        encabezados_doc = {c for c, n in conteo_enc.items() if n >= umbral_enc}

    def _limpiar_encabezado_repetido(idx: int, texto: str) -> str:
        if idx == 0 or not encabezados_doc:
            return texto
        lineas = texto.splitlines()
        salida_lineas = []
        for i_l, linea in enumerate(lineas):
            canon = re.sub(r"\b\d+\b", "#", re.sub(r"\s+", " ", linea)).strip()
            if i_l < 5 and canon in encabezados_doc:
                continue
            salida_lineas.append(linea)
        limpio = "\n".join(salida_lineas).strip()
        return limpio if limpio else texto

    def _seleccionar_con_limite(
        orden_candidatos: list[int],
        limite_chars: int,
        preservar_orden: bool = False,
    ) -> list[int]:
        elegidos: list[int] = []
        longitud = 0
        for idx in orden_candidatos:
            if idx not in fragmentos or idx in elegidos:
                continue
            texto = _limpiar_encabezado_repetido(idx, fragmentos[idx]["texto"])
            if elegidos and longitud + len(texto) > limite_chars:
                continue
            elegidos.append(idx)
            longitud += len(texto) + 30
        return elegidos if preservar_orden else sorted(elegidos)

    def _recuperar_especifica(query: str, ampliado: bool) -> tuple[list[int], int]:
        k_actual = K_AMPLIADO if ampliado else K
        limite_chars = LIMITE_CONTEXTO_AMPLIADO if ampliado else LIMITE_CONTEXTO
        n_principales = 4 if ampliado else 3

        # 1. Búsqueda semántica
        docs = chroma_db.similarity_search(query, k=min(k_actual, max(1, total_fragmentos)))
        puntuaciones: Counter[int] = Counter()

        for posicion, doc in enumerate(docs):
            indice = int(doc.metadata["chunk_index"])
            if indice in fragmentos:
                puntuaciones[indice] += (k_actual - posicion) / k_actual

        # 2. Búsqueda léxica normalizada + raíces + sinónimos + códigos/artículos
        terminos_q = [t for t in palabras(query) if t not in PALABRAS_MARCO_RESPUESTA] or palabras(query)
        raices_q = {raiz_simple(t) for t in terminos_q}
        raices_exp = expandir_raices_sinonimos(raices_q)
        codigos_q = _extraer_codigos_y_articulos(query)
        coincidencias_globales = 0

        if raices_q or codigos_q:
            for indice in indices_ordenados:
                texto = fragmentos[indice]["texto"]
                raices_doc = raices_por_fragmento[indice]
                coinc_r = len(raices_q & raices_doc) if raices_q else 0
                coinc_s = sum(
                    1 for rs in (raices_exp - raices_q)
                    if any(rd.startswith(rs) or rs.startswith(rd) for rd in raices_doc if len(rd) >= 4)
                )
                if coinc_r > 0 or coinc_s > 0:
                    coincidencias_globales += 1
                    puntuaciones[indice] += (
                        1.2 * (coinc_r / max(1, len(raices_q)))
                        + 0.6 * (coinc_s / max(1, len(raices_exp)))
                    )
                if codigos_q:
                    coinc_cod = sum(1 for c in codigos_q if c in texto)
                    if coinc_cod > 0:
                        coincidencias_globales += 1
                        puntuaciones[indice] += 2.0 * (coinc_cod / len(codigos_q))

        # Penalizar tablas de contenido en consultas específicas
        for indice in list(puntuaciones):
            if fragmentos[indice]["es_toc"]:
                puntuaciones[indice] *= 0.25

        principales = [idx for idx, _ in puntuaciones.most_common(n_principales)]

        # Recuperar fragmentos vecinos priorizando anclas y sus continuaciones
        orden_prioridad: list[int] = []
        for desplazamiento in (0, 1, -1, 2):
            for indice in principales:
                vecino = indice + desplazamiento
                if vecino in fragmentos and vecino not in orden_prioridad:
                    orden_prioridad.append(vecino)

        elegidos = _seleccionar_con_limite(
            orden_prioridad, limite_chars, preservar_orden=True
        )
        scores_map = {idx: float(puntuaciones.get(idx, 0.0)) for idx in elegidos}
        return elegidos, coincidencias_globales, scores_map

    def _recuperar_general(query: str, busca_objetivo: bool, ampliado: bool) -> tuple[list[int], int]:
        limite_chars = LIMITE_CONTEXTO_AMPLIADO if ampliado else LIMITE_CONTEXTO
        candidatos: list[int] = []

        # 1. Portada / primer fragmento
        if indices_ordenados:
            candidatos.append(indices_ordenados[0])

        # 2. Primer fragmento de tabla de contenido (si existe, útil para visión general)
        toc_indices = [i for i in indices_ordenados[:8] if fragmentos[i]["es_toc"]]
        if toc_indices and not busca_objetivo:
            candidatos.append(toc_indices[0])

        # 3. Primeros fragmentos sustantivos del cuerpo (no TOC)
        cuerpo_inicial = [i for i in indices_ordenados[1:] if not fragmentos[i]["es_toc"]]
        for i in cuerpo_inicial[: (3 if ampliado else 2)]:
            candidatos.append(i)

        # 4. Si se pregunta específicamente por objetivo/objeto/alcance, buscarlos activamente
        coincidencias_globales = 1
        if busca_objetivo:
            terminos_obj = {"objetivo", "objeto", "alcance", "proposito", "finalidad", "aplicacion"}
            scores_obj: Counter[int] = Counter()
            for i in indices_ordenados:
                if fragmentos[i]["es_toc"]:
                    continue
                texto_norm = normalizar(_limpiar_encabezado_repetido(i, fragmentos[i]["texto"]))
                for term in terminos_obj:
                    if re.search(rf"\b{term}\b", texto_norm):
                        scores_obj[i] += 2.0 if i < 20 else 1.0
                if re.search(
                    r"(?:articulo\s+\d+(?:\.\d+)*\.?\s+objeto\b|titulo\s+\d+\s*[–-]\s*objeto\b"
                    r"|tiene\s+por\s+objeto\b|tiene\s+como\s+objetivo\b"
                    r"|objetivo\s+(?:general|principal|del\s+documento)\b)",
                    texto_norm,
                ):
                    scores_obj[i] += 10.0
            # Complementar con búsqueda semántica específica
            docs_obj = chroma_db.similarity_search(
                f"{query} objeto objetivo alcance proposito campo de aplicacion",
                k=min(5, max(1, total_fragmentos)),
            )
            for pos, doc in enumerate(docs_obj):
                idx = int(doc.metadata["chunk_index"])
                if idx in fragmentos and not fragmentos[idx]["es_toc"]:
                    scores_obj[idx] += (5 - pos) / 5.0
            prioritarios_obj: list[int] = []
            for idx, _ in scores_obj.most_common(3):
                prioritarios_obj.append(idx)
                if idx + 1 in fragmentos and not fragmentos[idx + 1]["es_toc"]:
                    prioritarios_obj.append(idx + 1)
            candidatos = prioritarios_obj + [c for c in candidatos if c not in prioritarios_obj]

        # 5. Búsqueda semántica de la consulta + muestra distribuida del documento
        docs_sem = chroma_db.similarity_search(query, k=min(3, max(1, total_fragmentos)))
        for doc in docs_sem:
            idx = int(doc.metadata["chunk_index"])
            if idx in fragmentos and not fragmentos[idx]["es_toc"]:
                candidatos.append(idx)

        if len(cuerpo_inicial) >= 4:
            candidatos.append(cuerpo_inicial[len(cuerpo_inicial) // 2])
            if ampliado:
                candidatos.append(cuerpo_inicial[(len(cuerpo_inicial) * 3) // 4])

        elegidos = _seleccionar_con_limite(
            candidatos, limite_chars, preservar_orden=busca_objetivo
        )
        return elegidos, coincidencias_globales

    def _recuperar_resumen(query: str, ampliado: bool) -> tuple[list[int], int]:
        limite_chars = LIMITE_CONTEXTO_AMPLIADO if ampliado else LIMITE_CONTEXTO
        candidatos: list[int] = []

        if indices_ordenados:
            candidatos.append(indices_ordenados[0])

        no_toc = [i for i in indices_ordenados if not fragmentos[i]["es_toc"]]
        if not no_toc:
            no_toc = list(indices_ordenados)

        # Seleccionar bloques representativos distribuidos a lo largo del documento
        num_bloques = 6 if ampliado else 5
        if len(no_toc) <= num_bloques:
            candidatos.extend(no_toc)
        else:
            for k_pos in range(num_bloques):
                pos = int(round(k_pos * (len(no_toc) - 1) / (num_bloques - 1)))
                candidatos.append(no_toc[pos])

        # Incluir primer TOC si aporta mapa de secciones y hay espacio
        toc_indices = [i for i in indices_ordenados[:6] if fragmentos[i]["es_toc"]]
        if toc_indices:
            candidatos.insert(1, toc_indices[0])

        elegidos = _seleccionar_con_limite(candidatos, limite_chars)
        return elegidos, 1

    def recuperar_paquete(
        query: str,
        tipo_consulta: str = "especifica",
        busca_objetivo: bool = False,
        ampliado: bool = False,
    ) -> dict[str, Any]:
        if not fragmentos:
            return {
                "fragmentos": [],
                "total_fragmentos_doc": 0,
                "total_paginas_doc": 0,
                "coincidencias_globales": 0,
                "doc_id": doc_id,
            }

        if tipo_consulta == "resumen":
            elegidos, coinc = _recuperar_resumen(query, ampliado)
            scores_map = {idx: float(len(elegidos) - pos) for pos, idx in enumerate(elegidos)}
        elif tipo_consulta == "general":
            elegidos, coinc = _recuperar_general(query, busca_objetivo, ampliado)
            scores_map = {idx: float(len(elegidos) - pos) for pos, idx in enumerate(elegidos)}
        else:
            elegidos, coinc, scores_map = _recuperar_especifica(query, ampliado)

        partes = [
            {
                "id": idx,
                "pagina": fragmentos[idx]["pagina"],
                "texto": _limpiar_encabezado_repetido(idx, fragmentos[idx]["texto"]),
                "score": round(scores_map.get(idx, 0.0), 4),
            }
            for idx in elegidos
        ]

        return {
            "fragmentos": partes,
            "total_fragmentos_doc": total_fragmentos,
            "total_paginas_doc": total_paginas,
            "coincidencias_globales": coinc,
            "doc_id": doc_id,
            "nombre_archivo": nombre_archivo,
        }

    def buscar_en_documento(query: str) -> str:
        tipo, busca_obj = clasificar_tipo_consulta(query)
        paquete = recuperar_paquete(query, tipo, busca_obj, ampliado=False)
        return json.dumps(paquete, ensure_ascii=False)

    tool_rag = Tool(
        name="BUSCAR_EN_DOCUMENTO",
        func=buscar_en_documento,
        description="Recupera fragmentos verificados del PDF activo.",
    )
    # Adjuntar metadatos de aislamiento y función estructurada
    object.__setattr__(tool_rag, "_recuperar_paquete", recuperar_paquete)
    object.__setattr__(tool_rag, "_doc_id", doc_id)
    object.__setattr__(tool_rag, "_nombre_archivo", nombre_archivo)
    return tool_rag


# =============================================================================
# CONSULTA DOCUMENTAL A TRAVES DEL HARNESS INDEPENDIENTE
# =============================================================================

def responder_documento_detallado(
    query: str,
    tool_rag: Optional[Tool],
    *,
    modelo_generador: str = OLLAMA_MODEL,
    modelo_verificador: str = MODELO_VERIFICADOR,
    invocar_generador=None,
    invocar_verificador=None,
    host: str = OLLAMA_HOST,
) -> ResultadoDocumental:
    """Ejecuta una consulta documental completa a través del harness documental."""
    if tool_rag is None:
        return consultar_documento(query, None, doc_activo=False)

    recuperar_fn = getattr(tool_rag, "_recuperar_paquete", None)
    if recuperar_fn is None:
        # Compatibilidad con herramientas creadas externamente
        def recuperar_fn(q, tipo_consulta, busca_objetivo, ampliado):
            raw = tool_rag.invoke(q)
            data = json.loads(raw)
            if "total_fragmentos_doc" not in data:
                data["total_fragmentos_doc"] = len(data.get("fragmentos", []))
            return data

    return consultar_documento(
        query,
        recuperar_fn,
        doc_activo=True,
        modelo_generador=modelo_generador,
        modelo_verificador=modelo_verificador,
        invocar_generador=invocar_generador,
        invocar_verificador=invocar_verificador,
        host=host,
    )


def responder_documento(query: str, tool_rag: Optional[Tool]) -> tuple[str, str]:
    """Interfaz compatible que devuelve (respuesta_texto, fuentes_verificadas)."""
    resultado = responder_documento_detallado(query, tool_rag)
    return resultado.respuesta, resultado.fuentes


__all__ = [
    "OLLAMA_MODEL",
    "EMBEDDING_MODEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "K",
    "CACHE_DIR",
    "cargar_pdf_con_descripcion",
    "cargar_pdf_con_estado",
    "crear_herramienta",
    "responder_documento",
    "responder_documento_detallado",
    "configurar_diagnostico",
    "diagnostico_activo",
    "ResultadoDocumental",
]
