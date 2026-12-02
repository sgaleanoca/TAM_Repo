# CircuitAI

## Descripción

CircuitAI es una aplicación académica de inteligencia artificial
local desarrollada para la asignatura Teoría de Aprendizaje de
Máquina (TAM) de la Universidad Nacional de Colombia.

La aplicación integra dos módulos independientes dentro de una
única interfaz web desarrollada mediante Streamlit:

- Chatbot especializado en Circuitos y Dispositivos.
- Chatbot de consulta documental mediante RAG.

Los modelos de lenguaje y embeddings se ejecutan localmente
mediante Ollama, sin requerir claves API ni servicios externos
para la inferencia.

## Objetivos

- Implementar modelos de lenguaje locales.
- Aplicar ingeniería de prompts y clasificación temática.
- Procesar documentos PDF mediante recuperación documental.
- Generar y almacenar embeddings en una base vectorial.
- Ejecutar comandos de Ollama desde Python.
- Capturar las respuestas como cadenas de texto (strings).
- Integrar los componentes en una aplicación Streamlit.

## Tecnologías utilizadas

| Tecnología | Función |
|---|---|
| Python | Lógica de la aplicación |
| Ollama | Ejecución local de modelos |
| Qwen 2.5 1.5B | Chatbot especializado |
| Llama 3.2 1B | Generación de respuestas documentales |
| Nomic Embed Text | Generación de embeddings |
| LangChain | Clasificación y recuperación documental |
| ChromaDB | Almacenamiento vectorial persistente |
| PyPDFLoader | Extracción de texto de documentos PDF |
| RecursiveCharacterTextSplitter | Fragmentación de documentos |
| Subprocess | Ejecución de comandos del sistema |
| Streamlit | Interfaz gráfica |

## Entorno de desarrollo

La aplicación fue desarrollada y probada en una máquina
virtual Lubuntu mediante VirtualBox.

- Procesadores virtuales: 6.
- Memoria RAM asignada: 7164 MB.
- Procesamiento de modelos mediante CPU.
- Entorno virtual independiente de Python.

## Arquitectura del sistema

```mermaid
flowchart TD
    A[Usuario] --> B[Streamlit]

    B --> C[Circuitos y Dispositivos]
    B --> D[Consulta documental]

    C --> E[Clasificador temático]
    E --> F{Pregunta válida}
    F -->|Sí| G[Qwen 2.5 1.5B]
    F -->|No| H[Mensaje de rechazo]

    D --> I[Procesamiento PDF]
    I --> J[Fragmentación]
    J --> K[Nomic Embed Text]
    K --> L[ChromaDB]
    L --> M[Recuperación contextual]
    M --> N[Pregunta + contexto]
    N --> O[Llama 3.2 1B]

    G --> P[Respuesta como string]
    O --> P
    H --> P
    P --> Q[Interfaz Streamlit]
```

## Módulo 1: Circuitos y Dispositivos

Este módulo permite realizar consultas relacionadas con
Circuitos y Dispositivos eléctricos y electrónicos.

Utiliza Qwen 2.5 1.5B como modelo base, con una configuración
personalizada mediante un Modelfile.

### Funcionamiento

1. El usuario introduce una pregunta.
2. LangChain clasifica la consulta.
3. Si la pregunta pertenece al dominio establecido, se ejecuta
   el modelo personalizado CircuitAI.
4. La respuesta se captura como una cadena de texto.
5. Streamlit presenta la respuesta al usuario.

Si la pregunta no pertenece al dominio establecido, se muestra
el siguiente mensaje:

> Esta pregunta no hace parte del temario de Circuitos y Dispositivos.

### Configuración del modelo

| Parámetro | Valor |
|---|---|
| Modelo base | qwen2.5:1.5b |
| Modelo personalizado | circuitai |
| Temperature | 0.3 |
| Top P | 0.8 |
| Top K | 20 |
| Repeat penalty | 1.1 |
| Ventana de contexto | 2048 tokens |
| Hilos de procesamiento | 4 |
| Máximo de generación | 256 tokens |

## Módulo 2: Consulta documental

Este módulo implementa un sistema RAG
(Retrieval-Augmented Generation), tomando como referencia
el notebook Agentes_local_TAM.ipynb presentado en clase.

Permite cargar documentos PDF, generar representaciones
vectoriales de su contenido y realizar consultas utilizando
información recuperada del documento.

### Funcionamiento

1. Carga del documento PDF.
2. Introducción de una descripción obligatoria.
3. Extracción del texto mediante PyPDFLoader.
4. División del contenido en fragmentos.
5. Generación de embeddings mediante Nomic Embed Text.
6. Almacenamiento vectorial mediante ChromaDB.
7. Recuperación de información relevante.
8. Concatenación de la pregunta y el contexto recuperado.
9. Ejecución del modelo Llama mediante subprocess.
10. Captura y visualización de la respuesta como string.

### Configuración del modelo documental

| Parámetro | Valor |
|---|---|
| Modelo base | llama3.2:1b |
| Modelo personalizado | llama-documental |
| Temperature | 0.3 |
| Top P | 0.9 |
| Repeat penalty | 1.15 |
| Ventana de contexto | 4096 tokens |
| Hilos de procesamiento | 6 |
| Máximo de generación | 512 tokens |

### Configuración del RAG

| Parámetro | Valor |
|---|---|
| Modelo de embeddings | nomic-embed-text |
| Tamaño de fragmento | 1500 caracteres |
| Solapamiento | 300 caracteres |
| Recuperación semántica inicial | 4 fragmentos |
| Base vectorial | ChromaDB |
| Almacenamiento | Persistente |

### Mejoras de recuperación

Se incorporaron las siguientes estrategias:

- Búsqueda mediante similitud semántica.
- Coincidencia complementaria de palabras.
- Penalización de fragmentos correspondientes a índices.
- Recuperación de fragmentos vecinos.
- Limitación de la longitud del contexto.
- Conservación del orden original de los fragmentos.

Estas estrategias buscan mejorar la continuidad de la
información recuperada, especialmente cuando el contenido
se encuentra distribuido entre diferentes páginas.

### Persistencia documental

Se implementó una caché local mediante ChromaDB.

Cada documento se identifica utilizando una huella SHA-256
calculada a partir de su contenido y los parámetros de
indexación.

Esto permite reutilizar los embeddings de documentos
previamente procesados, evitando repetir innecesariamente
la etapa de indexación.

## Estructura del proyecto

```text
CircuitAI/
├── app.py
├── modelo.py
├── prompts.py
├── rag.py
├── Modelfile
├── Modelfile.documental
├── requirements.txt
├── README.md
└── .gitignore
```

| Archivo | Descripción |
|---|---|
| app.py | Interfaz gráfica con dos pestañas |
| modelo.py | Clasificación y generación del chatbot especializado |
| prompts.py | Instrucciones del clasificador temático |
| rag.py | Procesamiento y recuperación documental |
| Modelfile | Configuración personalizada de Qwen |
| Modelfile.documental | Configuración personalizada de Llama |
| requirements.txt | Dependencias de Python |
| README.md | Documentación del proyecto |
| .gitignore | Exclusión de archivos locales |

## Instalación

### 1. Instalar Ollama

```bash
sudo apt update
sudo apt install -y curl zstd python3-venv
curl -fsSL https://ollama.com/install.sh | sh
```

### 2. Descargar los modelos

```bash
ollama pull qwen2.5:1.5b
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

### 3. Crear los modelos personalizados

Desde la carpeta CircuitAI:

```bash
ollama create circuitai -f Modelfile
ollama create llama-documental -f Modelfile.documental
```

### 4. Crear el entorno virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5. Instalar las dependencias

```bash
pip install -r requirements.txt
```

## Ejecución

Verificar el servicio de Ollama:

```bash
systemctl is-active ollama
```

En caso de que se encuentre detenido:

```bash
sudo systemctl start ollama
```

Activar el entorno virtual:

```bash
source .venv/bin/activate
```

Ejecutar Streamlit:

```bash
streamlit run app.py
```

Acceder desde el navegador:

http://localhost:8501

## Comunicación con los modelos locales

La generación de respuestas se realiza mediante subprocess,
ejecutando directamente los comandos de Ollama desde Python.

Ejemplo:

```python
import subprocess

resultado = subprocess.run(
    ["ollama", "run", "circuitai", pregunta],
    capture_output=True,
    text=True,
    check=True,
    timeout=180
)

respuesta = resultado.stdout.strip()
```

El parámetro text=True permite capturar la salida estándar
del proceso como una cadena de texto de tipo str.

Este procedimiento adapta la ejecución de comandos enseñada
en el notebook de clase al entorno de Python y Linux.

## Pruebas funcionales

### Chatbot de Circuitos y Dispositivos

| Consulta | Resultado observado |
|---|---|
| ¿Qué establece la ley de Ohm? | Respuesta correcta |
| Calcula la corriente para 12 V y 4 ohmios | Resultado de 3 A |
| ¿Quién fue Napoleón? | Consulta rechazada |
| ¿Cómo se prepara una pizza? | Consulta rechazada |

### Consulta documental

Se utilizó como documento de prueba el Libro 4 del RETIE,
correspondiente a la evaluación de la conformidad.

Las pruebas permitieron comprobar:

- Carga y procesamiento del PDF.
- Generación de embeddings.
- Almacenamiento vectorial.
- Recuperación de fragmentos.
- Generación de respuestas mediante Llama.
- Visualización de la información recuperada.

## Análisis de resultados

El chatbot especializado obtuvo resultados satisfactorios
en las pruebas funcionales iniciales de clasificación
temática y generación de respuestas básicas.

En el módulo documental, la recuperación híbrida y la
incorporación de fragmentos vecinos mejoraron la localización
de información relevante.

Sin embargo, se identificaron dificultades en la interpretación
y enumeración de información normativa por parte de
Llama 3.2 1B.

El modelo llegó a mezclar requisitos de certificación con
alternativas pertenecientes a diferentes apartados del
documento.

Estos resultados evidencian que la calidad de un sistema RAG
depende tanto de la recuperación de información como de la
capacidad del modelo generativo para interpretar el contexto.

## Limitaciones

- Los modelos pueden generar información incorrecta.
- La clasificación temática no es infalible.
- La recuperación documental puede ser incompleta.
- Los modelos pequeños presentan limitaciones de razonamiento.
- La indexación inicial puede tardar varios minutos.
- El rendimiento depende de los recursos computacionales.
- Los PDF escaneados pueden requerir OCR.
- Las preguntas se procesan de manera independiente.
- Los modelos no fueron reentrenados para esta actividad.
- Las pruebas realizadas no constituyen una evaluación
  exhaustiva de la precisión del sistema.

CircuitAI se presenta como un prototipo académico experimental,
no como una fuente infalible de información técnica o normativa.

## Contexto académico

- Universidad Nacional de Colombia.
- Sede Manizales.
- Ingeniería Electrónica.
- Teoría de Aprendizaje de Máquina (TAM).
- Periodo académico: 2026-II.

## Versión

CircuitAI 2.0 — Chatbot especializado y recuperación documental local.


## Actualización 2.1 experimental: skills y harness

Esta sección sustituye las descripciones anteriores de generación, parámetros y validación cuando exista discrepancia. Se conservan los modelos, interfaz, caché e indexación. Las skills se cargan desde `skills/`; `harness/` controla etiquetas y citas. Qwen clasifica la entrada y valida la salida general. Llama selecciona hasta cuatro citas literales en JSON; Python verifica el ID, texto y página contra los fragmentos recuperados, y Qwen evalúa su pertinencia. No se genera prosa documental libre. La descripción del PDF no constituye evidencia. El contexto recuperado se limita a 4200 caracteres y la pregunta a 1500. Temperatura de generación 0, contexto general 4096 y documental 8192, máximo documental 1024 tokens. La validación semántica sigue siendo probabilística y puede aceptar evidencia irrelevante o rechazar preguntas válidas. Las citas pueden ser incompletas; no se garantiza cobertura del PDF ni exactitud normativa. Los PDF escaneados sin texto no se admiten.

Recrear modelos desde la carpeta CircuitAI:

```bash
ollama create circuitai -f Modelfile
ollama create llama-documental -f Modelfile.documental
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Las nueve pruebas unitarias usan datos simulados y no requieren Ollama. No constituyen evaluación de los modelos reales. Las pruebas funcionales descritas anteriormente corresponden a la versión 2.0.
