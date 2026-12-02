# Reporte Técnico: Reparación, Fortalecimiento y Evaluación del Módulo Documental de CircuitAI

## 1. Causa raíz del problema

Mediante reproducción experimental etapa por etapa sobre los documentos reales del RETIE (`5._Libro_4_-_Evaluación_de_la_conformidad.pdf`, 137 fragmentos; `3._Libro_2_-_Productos.pdf`, 279 fragmentos), se comprobó que el módulo documental previo rechazaba **7 de 7 consultas legítimas (FRR = 100%)** con latencias de **35 a 133 segundos** por consulta debido a cinco defectos encadenados:

1. **Recuperación inadecuada para consultas generales y contexto recortado**: La búsqueda híbrida trataba consultas como *"¿De qué trata este documento?"*, *"¿Qué nos dice este documento?"* o *"¿Cuál es el objetivo del documento?"* igual que consultas literales específicas, recuperando páginas intermedias (p. ej., páginas 5, 6 y 24 en Libro 4; páginas 14, 52 y 53 en Libro 2) en lugar de portada, tabla de contenido, introducción y artículos de objeto/alcance. Además, reducir el límite de contexto de `7500` a `4200` caracteres eliminaba fragmentos vecinos relevantes.
2. **Desajuste entre Llama 3.2 1B y el contrato JSON de transcripción literal**: La skill previa exigía a un modelo de 1.2B parámetros transcribir citas extensas literalmente dentro de JSON crudo mediante `ollama run` sin esquema estructurado. En **5 de 7** pruebas diagnósticas, el modelo produjo JSON inválido (claves duplicadas, cadenas sin cerrar, bucles repetitivos hasta agotar `num_predict=1024`).
3. **Validación frágil de identificadores y subcadenas en `validar_citas`**: En las **2 de 7** pruebas donde el JSON parseó, el modelo numeró los `id` secuencialmente (`0, 1, 2, 3, 4` tomando el ejemplo de la skill) en vez de los `chunk_index` reales (`[14, 15, 71]`), superó el tope de 4 citas o alteró abreviaturas menores (`ABR` -> `ABRIL`), provocando rechazo total.
4. **Falso rechazo en `PROMPT_EVIDENCIA`**: Incluso suministrando citas reales y válidas de portada/título para *"¿De qué trata este documento?"*, `qwen2.5:1.5b` bajo `PROMPT_EVIDENCIA` devolvió `INVALIDO`.
5. **Enmascaramiento de errores técnicos y presión de memoria**: No se diferenciaba entre ausencia legítima de evidencia y errores de Ollama/JSON/recuperación; además, mantener 3 modelos residentes simultáneamente con `num_ctx=4096` en ~6.8 GiB de RAM saturaba el swap (511/511 MiB).

---

## 2. Integridad del módulo protegido (Circuitos y Dispositivos)

Se creó un respaldo previo completo fuera del repositorio en:
`/home/zerendor/CircuitAI_backups/CircuitAI_pre_fix_20261202_073120`

Todos los archivos protegidos conservaron **exactamente el mismo hash SHA-256** antes y después de la intervención:

| Archivo protegido | SHA-256 verificado | Estado |
|---|---|---|
| `modelo.py` | `ab6ecb95697102652537c30cd98ae992ae6ef89425723974582b94e37a03eac1` | Intacto |
| `Modelfile` | `6c894042bdbc24d1615f114a9417a05cc7175b97805c136d48ffe3d7a24b04a3` | Intacto |
| `skills/circuitos.md` | `3512a19c5df7f643770af1b3a0bad4434d7d1f288fc68e7e1bb7f09888f4273a` | Intacto |
| `prompts.py` | `d6766193c4678a84f0cb39bc6ec87d361551097043ff02b1d41744f7c5eefa6e` | Intacto |
| `harness/controlador.py` | `f26e986887f0718b9d7fae37c4afb3dc1bc0fce987a40c5f4d3085083ec1cf2e` | Intacto |
| `harness/__init__.py` | `28ec8f2a9c50bb68ffab610a4bbc17c592ec7dc212c42ca384166b1471e92ba3` | Intacto |
| `harness/validador.py` | `897e83d087b8e13244aa876706cfe2009dd5e52bdee10b5424a840455845edd4` | Intacto |
| `app.py` (líneas 1–158, Pestaña 1) | `b1deb9196551880dcc33ba5682544560f11b73baf46e7bc5faa11c6da2075150` | Intacto (0 bytes diff) |
| Modelo Ollama `circuitai:latest` | ID `761bbc9f9cd6` | Intacto |

---

## 3. Archivos modificados y nuevos

### Archivos modificados (exclusivamente módulo documental)
- `rag.py`: Recuperación híbrida diferenciada (`especifica`, `general`, `resumen`), límite de contexto ajustado a 6000 caracteres (7200 en recuperación ampliada), limpieza agnóstica de encabezados repetidos entre páginas, búsqueda activa de objeto/objetivo/alcance, soporte de sinónimos técnicos y raíces en español, preservación de `.rag_cache` (SHA-256 compatible), estado de caché (`cargar_pdf_con_estado`) y aislamiento por documento.
- `skills/documental.md`: Skill documental generalista (no limitada al RETIE) con reglas de fidelidad, preservación de cifras/condiciones/excepciones, tratamiento de datos no confiables y rechazo de prompt injection.
- `Modelfile.documental`: Ajustado a `num_ctx 3072`, `num_predict 240`, `temperature 0` y prompt alineado a salida JSON estructurada (`llama-documental:latest` recreado sin tocar `circuitai:latest`).
- `app.py` (únicamente Pestaña 2, líneas 159 en adelante): Estado de procesamiento con indicación de caché reutilizada vs. indexación nueva, citas verificadas con páginas reales, diferenciación visual entre error técnico (`st.error`) y ausencia de evidencia, y casilla activable de diagnóstico técnico documental.

### Archivos nuevos
- `harness/documental.py`: Harness documental independiente con validación determinista de entrada y seguridad, clasificación de consulta, saneamiento de prompt injection incrustado en PDF, segmentación y ordenamiento por relevancia/cobertura de unidades de evidencia, invocación estructurada mediante API local de Ollama (`format=<json_schema>`), gestión de memoria RAM (`keep_alive` dinámico), re-alineación determinista de citas, verificación de pertinencia, verificación determinista de cifras/páginas/oraciones y respaldo extractivo determinista.
- `tests/fixtures_pdf.py`: Generador ligero de PDFs sintéticos verificables (`manual_krypton_77b.pdf` con datos inventados e inyección PDF, `guia_solaris_12.pdf` para pruebas de aislamiento y `escaneado_vacio.pdf` sin texto).
- `tests/test_documental_unit.py`: 15 pruebas unitarias deterministas del harness documental.
- `tests/test_documental_integration.py`: 16 pruebas reales de integración (ChromaDB + Nomic Embed Text + Ollama real + PDFs sintéticos + RETIE Libro 4 y Libro 2) y 4 pruebas de regresión del chatbot protegido de Circuitos y Dispositivos.
- `evaluacion/evaluar_documental.py` y resultados reales en `evaluacion/resultados_evaluacion.csv`, `evaluacion/resultados_evaluacion.json` y `evaluacion/resultados_evaluacion.md`.

---

## 4. Arquitectura resultante y decisiones técnicas

1. **Selección por identificadores verificados en Python**: En lugar de pedir a `llama3.2:1b` copiar cientos de caracteres literales, Python segmenta los fragmentos en unidades verificables (`id = 1..N`) con `chunk_id` y `pagina` reales inmutables. El modelo responde en JSON restringido por esquema (`{"tiene_evidencia", "ids", "respuesta"}`) vía API local de Ollama (`ollama.Client`).
2. **Defensa en profundidad contra inyecciones y alucinaciones**:
   - Filtro determinista previo en consulta (bloquea prompt injection y solicitudes de conocimiento externo en `<1 ms`).
   - Saneamiento determinista de directivas maliciosas dentro del texto del PDF, conservando íntegro el contenido legítimo.
   - Ordenamiento por relevancia y cobertura marginal de unidades para neutralizar el sesgo posicional de modelos 1B.
   - Re-alineación determinista de citas cuando el modelo 1B redacta una respuesta fiel a una unidad real pero señala otro `id`, forzando modo extractivo si combina varias unidades.
   - Verificación de pertinencia (`qwen2.5:1.5b` con esquema booleano simple + verificación determinista en consultas generales/resúmenes).
   - Verificación determinista de respaldo (números, páginas, artículos y cobertura léxica por oración): si la paráfrasis no puede garantizarse, el harness nunca publica prosa libre no verificada y entrega una **respuesta extractiva determinista** construida directamente desde las citas verificadas.
3. **Gestión de memoria en VM de 6.8 GiB RAM**: `num_ctx=3072` para `llama-documental`, `num_ctx=1536` para el verificador y ajuste dinámico de `keep_alive` leyendo `/proc/meminfo` para minimizar swapping.

---

## 5. Pruebas realizadas y resultados cuantitativos

### Pruebas automatizadas (`python -m unittest discover -s tests -v`)
- **44 de 44 pruebas superadas (`OK`)**:
  - `tests/test_harness.py`: 9/9 OK (intacto).
  - `tests/test_documental_unit.py`: 15/15 OK (inyecciones, conocimiento externo, saneamiento PDF, ID/página/cita inexistente, cita irrelevante, JSON inválido con recuperación controlada y error diferenciado, fallback extractivo, documento retirado, PDF sin texto, Ollama caído, consultas mixtas, diagnóstico activable).
  - `tests/test_documental_integration.py`: 16/16 pruebas reales de integración OK + 4/4 pruebas de regresión del chatbot de Circuitos y Dispositivos OK (`ley de Ohm`, `12 V / 4 ohmios -> 3 A`, rechazo de `pizza con circuitos`, rechazo de `Napoleón`).

### Evaluación cuantitativa comparativa (15 consultas etiquetadas: 9 válidas, 6 inválidas)
Ejecutada con modelos reales sobre `manual_krypton_77b.pdf`, RETIE Libro 4 y RETIE Libro 2 (detalles completos en `evaluacion/resultados_evaluacion.md`, `.csv` y `.json`):

| Métrica | A (RAG original sin harness) | B (Restricciones previas) | C (Harness corregido) |
|---|---:|---:|---:|
| Verdaderas aceptaciones (TA) | 9 | 0 | **9** |
| Verdaderos rechazos (TR) | 0 | 6 | **6** |
| Falsas aceptaciones (FA) | 6 | 0 | **0** |
| Falsos rechazos (FR) | 0 | 9 | **0** |
| FAR | 1.0000 | 0.0000 | **0.0000** |
| FRR | 0.0000 | 1.0000 | **0.0000** |
| Exactitud | 0.6000 | 0.4000 | **1.0000** |
| Afirmaciones respaldadas (%) | 86.59% | 0.00% | **100.00%** |
| Precisión de citas (%) | 100.00%* | 0.00% | **100.00%** |
| Latencia media total (ms) | 30,361.9 | 31,610.8 | 32,356.1 |
| Latencia media recuperación (ms) | 379.7 | 268.2 | 310.3 |
| Latencia media generación (ms) | 29,981.9 | 31,342.4 | 17,924.1 |
| Latencia media validación (ms) | 0.0 | 0.0 | 13,749.4 |

*\*Nota metodológica: El Sistema A no verifica ni selecciona citas; simplemente adjunta los fragmentos crudos recuperados del PDF.*

---

## 6. Limitaciones conocidas

- **No se afirma eliminación absoluta de alucinaciones**: Aunque en el conjunto evaluado de 15 consultas se alcanzó 0% FAR, 0% FRR y 100% de afirmaciones respaldadas, modelos pequeños de 1B–1.5B parámetros pueden cometer errores semánticos sutiles en documentos muy extensos o ambiguos; por ello el sistema prioriza el respaldo extractivo determinista cuando una paráfrasis no supera las verificaciones.
- **Latencia y presión de RAM en CPU**: En un entorno VirtualBox de 6.8 GiB RAM en CPU, alternar `llama-documental` y `qwen2.5:1.5b` promedia ~20–30 s por consulta específica (y ~0.1 ms en rechazos deterministas de seguridad). En la consulta #11 del benchmark (donde además los Sistemas A y B mantuvieron `llama3.2:1b` en memoria justo antes), el Sistema C experimentó un timeout de Ollama (`error_ollama`, 118.7 s) durante la recuperación ampliada, manejado de forma segura sin exponer contenido no verificado; excluyendo ese pico de contención del benchmark, la latencia media del Sistema C fue de ~26.2 s.
- **Resúmenes en PDFs extensos**: Para documentos largos (como RETIE de 44–105 páginas), el resumen procesa bloques representativos distribuidos e identifica explícitamente el resultado como **resumen parcial** indicando las páginas cubiertas.
- **PDFs escaneados sin OCR**: Si el PDF solo contiene imágenes sin capa de texto, se informa al usuario mediante mensaje explicativo (no incluye OCR).

---

## 7. Instrucciones de ejecución

```bash
cd ~/Documents/TAM_Repo/Actividades/CircuitAI
source .venv/bin/activate

# Iniciar la aplicación Streamlit
streamlit run app.py

# Ejecutar todas las pruebas (unitarias, integración real y regresión de circuitos)
python -m unittest discover -s tests -v

# Activar diagnóstico técnico por consola (opcional)
CIRCUITAI_RAG_DEBUG=1 streamlit run app.py

# Re-ejecutar la evaluación cuantitativa A vs B vs C
python evaluacion/evaluar_documental.py
```

---

## 8. Procedimiento de restauración

Si se desea volver exactamente al estado anterior a esta reparación:

```bash
BACKUP_DIR="/home/zerendor/CircuitAI_backups/CircuitAI_pre_fix_20261202_073120"
cd ~/Documents/TAM_Repo/Actividades/CircuitAI

cp "$BACKUP_DIR/app.py" ./app.py
cp "$BACKUP_DIR/rag.py" ./rag.py
cp "$BACKUP_DIR/skills/documental.md" ./skills/documental.md
cp "$BACKUP_DIR/Modelfile.documental" ./Modelfile.documental
ollama create llama-documental -f Modelfile.documental
```
