# TAM Lab — Laboratorio Académico Integrado de Aprendizaje de Máquina

**Universidad Nacional de Colombia · Sede Manizales**  
**Facultad de Ingeniería y Arquitectura · Programa de Ingeniería Electrónica**  
**Asignatura**: Teoría del Aprendizaje de Máquina (TAM)  
**Periodo Académico**: 2026-II  

---

## 1. Descripción General y Objetivos

**TAM Lab** es una aplicación web académica unificada desarrollada en **Python 3.12** y **Streamlit** que consolida en una sola plataforma modular, portable y de ejecución **100 % local en CPU** los tres proyectos experimentales de la asignatura **Teoría del Aprendizaje de Máquina**:

1. **`Scratchpad`**: Cuaderno experimental interactivo sobre redes neuronales densas (MLP), redes convolucionales (CNN), regresión lineal, aproximación no lineal de una función coseno y predicción de series temporales (`DNN`, `SimpleRNN`, `LSTM` y `GRU`).
2. **`MNIST` (`task_MNIST`)**: Sistema de visión por computador e inferencia neuronal para el reconocimiento de números manuscritos de una y dos cifras (**0 al 99**) mediante un Perceptrón Multicapa (`mnist_mlp.keras`) y una Red Neuronal Convolucional (`mnist_cnn.keras`), con inspección de mapas de activación (*Feature Maps*) y filtros convolucionales.
3. **`CircuitAI`**: Agente conversacional local especializado en **Circuitos y Dispositivos Eléctricos/Electrónicos** con filtro de clasificación temática (*guardrail*) y sistema de **Consulta Documental RAG** (*Retrieval-Augmented Generation*) híbrido sobre documentos PDF utilizando **Ollama**, **LangChain** y **ChromaDB**.

### Objetivos del Proyecto
- Integrar los tres proyectos en una arquitectura limpia y desacoplada (`config/`, `core/`, `modules/`, `assets/`, `tests/`) sin depender en tiempo de ejecución de las carpetas de los proyectos originales.
- Preservar con rigor científico las formulaciones matemáticas, arquitecturas neuronales, pesos entrenados, prompts e hiperparámetros originales.
- Garantizar un consumo de memoria RAM reducido mediante **carga diferida (*lazy loading*)** y almacenamiento en caché compartida (`@st.cache_resource` y `@st.cache_data`), adaptado a entornos sin aceleración GPU (`7 GB` de RAM, `6` núcleos de CPU).

---

## 2. Características Principales y Convención de Trazabilidad Científica

Con el propósito de preservar la integridad experimental y no atribuir métricas de modelos externos a celdas de cuadernos que no completaron su ejecución en el archivo original, **TAM Lab** distingue explícitamente tres categorías de resultados:

| Etiqueta en Interfaz | Categoría de Resultado | Definición y Alcance |
| :--- | :--- | :--- |
| **`Resultado Original Scratchpad`** | Resultados almacenados en el notebook original | Código fuente, salidas textuales de consola y gráficas PNG extraídas directamente de las 33 celdas de `assets/notebooks/scratchpad_General.ipynb` sin reejecutarlas automáticamente. |
| **`Resultado Complementario task_MNIST`** | Pesos y métricas del proyecto `task_MNIST` | Modelos preentrenados (`mnist_mlp.keras` y `mnist_cnn.keras`), métricas registradas en JSON y reportes de evaluación (`REPORTE_PRUEBAS.md`, `test_results.json`) pertenecientes a `task_MNIST`. |
| **`Nuevo Experimento Interactivo`** | Simulaciones ejecutadas en vivo por el usuario | Entrenamientos e inferencias calculados bajo demanda dentro de **TAM Lab** cuando el usuario modifica hiperparámetros y pulsa explícitamente un botón de ejecución. |

---

## 3. Arquitectura Modular del Sistema

```mermaid
flowchart TD
    A["app.py (Punto de Entrada Streamlit)"] --> B["Selector Segmentado Horizontal (st.segmented_control)"]
    B -->|"Sección: Inicio"| C["modules/home_view.py"]
    B -->|"Sección: Scratchpad"| D["modules/scratchpad_view.py"]
    B -->|"Sección: MNIST"| E["modules/mnist_view.py"]
    B -->|"Sección: CircuitAI"| F["modules/circuitai_view.py"]

    C --> G["config/settings.py (Diagnóstico Ligero + Verificación SHA-256)"]

    D --> H["core/scratchpad/notebook_loader.py"]
    D --> I["core/scratchpad/experiments.py (TensorFlow Diferido + clear_session)"]
    D --> J["core/mnist/cache_providers.py (@st.cache_resource compartido)"]

    E --> J
    E --> K["core/mnist/preprocessing.py & segmentation.py"]
    E --> L["core/mnist/inference.py & model_manager.py"]

    F --> M["Diagnóstico No Bloqueante de Ollama (/api/tags y /api/ps)"]
    F -->|"Importación diferida al consultar"| N["core/circuitai/modelo.py (qwen2.5:1.5b + circuitai)"]
    F -->|"Importación diferida al procesar PDF"| O["core/circuitai/rag.py (nomic-embed-text + ChromaDB + llama-documental)"]
```

### Estructura de Directorios de `TAM_Lab`

```text
TAM_Lab/
├── app.py                              # Punto de entrada principal y navegación segmentada horizontal
├── README.md                           # Documentación académica, técnica y guía de reproducibilidad
├── requirements.txt                    # Dependencias directas con versiones verificadas (Python 3.12)
├── requirements-lock.txt               # Versiones exactas congeladas del entorno funcional (149 paquetes)
├── CHECKSUMS.sha256                    # Sumas de verificación SHA-256 de los 12 activos críticos internos
├── .gitignore                          # Exclusión de .venv/, .rag_cache/, __pycache__/, secretos y datasets
├── config/
│   ├── __init__.py
│   └── settings.py                     # Rutas relativas portables, estilos CSS, diagnóstico y SHA-256
├── assets/
│   ├── notebooks/
│   │   └── scratchpad_General.ipynb    # Copia íntegra verificada del cuaderno de 33 celdas (846 KB)
│   └── mnist/
│       ├── models/
│       │   ├── mnist_mlp.keras         # Modelo MLP preentrenado (55,050 parámetros, 673 KB)
│       │   ├── mnist_cnn.keras         # Modelo CNN preentrenado (50,186 parámetros, 623 KB)
│       │   ├── training_metrics.json   # Métricas originales de entrenamiento MLP
│       │   └── cnn_training_metrics.json # Métricas originales de entrenamiento CNN
│       ├── sample_images/              # 26 imágenes manuscritas sintéticas (0–99 y casos inválidos)
│       ├── images/                     # 3 fotografías reales de prueba (prueba.jpg, prueba-2.jpg, prueba-3.jpg)
│       └── reports/
│           ├── REPORTE_PRUEBAS.md      # Reporte experimental original sobre imágenes manuscritas
│           └── test_results.json       # Resultados detallados de los 26 casos de prueba
├── core/
│   ├── __init__.py
│   ├── scratchpad/
│   │   ├── __init__.py
│   │   ├── notebook_loader.py          # Extractor JSON de código, salidas y gráficas PNG Base64
│   │   └── experiments.py              # Motores de entrenamiento bajo demanda (Regresión, Coseno, Series)
│   ├── mnist/
│   │   ├── __init__.py
│   │   ├── cache_providers.py          # Proveedores @st.cache_resource compartidos entre MNIST y Scratchpad
│   │   ├── preprocessing.py            # Polaridad automática, Top-Hat, Otsu y centro de masa (28x28)
│   │   ├── segmentation.py             # Aislamiento de 1 o 2 dígitos y corte por proyección vertical
│   │   ├── inference.py                # Reconstrucción posicional (0–99) para MLP y CNN
│   │   ├── model_manager.py            # Carga segura de modelos .keras y métricas JSON
│   │   ├── generate_test_images.py     # Generador determinista de muestras manuscritas
│   │   └── train_cnn.py                # Script CLI opcional para entrenamiento de la CNN
│   └── circuitai/
│       ├── __init__.py
│       ├── prompts.py                  # PROMPT_CLASIFICADOR y MENSAJE_RECHAZO originales
│       ├── modelo.py                   # Clasificador qwen2.5:1.5b (LangChain) y ejecución de circuitai
│       ├── rag.py                      # Ingesta PDF, embeddings Nomic, ChromaDB (.rag_cache/) y RAG híbrido
│       ├── Modelfile                   # Especificación del modelo especializado circuitai
│       └── Modelfile.documental        # Especificación del modelo documental llama-documental
├── modules/
│   ├── __init__.py
│   ├── home_view.py                    # Portada institucional, tarjetas de acceso y diagnóstico SHA-256
│   ├── scratchpad_view.py              # Laboratorio interactivo con las 5 subsecciones de Scratchpad
│   ├── mnist_view.py                   # Pestañas MLP (0–99), CNN (0–99, Feature Maps, filtros) y Comparación
│   └── circuitai_view.py               # Asistente de Circuitos, Consulta Documental RAG y gestión de RAM Ollama
└── tests/
    ├── __init__.py
    ├── test_fast_suite.py              # Pruebas rápidas sin red ni Ollama (activos, notebook, MNIST, UI)
    └── test_ollama_and_training.py     # Pruebas de entrenamientos reducidos, clear_session y Ollama en vivo
```

---

## 4. Descripción Detallada de los Módulos y Resultados Experimentales Reales

### 4.1. Módulo `Scratchpad` (`modules/scratchpad_view.py`)
Integra las **33 celdas** del cuaderno `scratchpad_General.ipynb` organizadas en cinco subsecciones académicas:

1. **Red Neuronal Densa (Celdas 0 a 4)**:
   - **Arquitectura**: `Input(784) → Dense(64, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)` (`55,050` parámetros), operando sobre intensidades `[0, 255]` sin normalizar.
   - **Estado en el notebook original**: Muestra la imagen almacenada en la Celda 0 (`x_train[0]`) y el resumen de parámetros de la Celda 3. En la Celda 4, la ejecución fue detenida manualmente por el usuario al inicio de la `Epoch 1/30` (`KeyboardInterrupt`), lo cual se reporta explícitamente sin inventar métricas.
   - **Vinculación complementaria**: Permite inspeccionar las métricas del modelo idéntico entrenado durante 30 épocas en `task_MNIST` (`mnist_mlp.keras`) y probar inferencias bajo demanda.
2. **Red Neuronal Convolucional (Celdas 5 a 13)**:
   - **Arquitectura**: `Input(28, 28, 1) → Conv2D(32, 3×3, ReLU, same, 'Convolucion_1') → MaxPooling2D(2×2) → Conv2D(64, 3×3, ReLU, same, 'Convolucion_2') → MaxPooling2D(2×2) → Flatten → Dense(10, Softmax)` (`50,186` parámetros) con entrada normalizada en `[0, 1]`.
   - **Estado en el notebook original**: Las Celdas 6 a 13 fueron guardadas sin salidas adjuntas (`outputs: []`).
   - **Simulación e inspección**: Incluye un simulador geométrico en NumPy puro (sin cargar TensorFlow) y un panel bajo demanda que reutiliza `mnist_cnn.keras` para visualizar el filtro `WC1[:, :, 0, k]` y la cuadrícula $4\times 4$ de los primeros 16 mapas de activación de `Convolucion_1`.
3. **Regresión Lineal (Celdas 14 a 18)**:
   - **Formulación**: Aproximación de $y = mx + b$ ($m = 3$, $b = 1$) sobre $x \in [-10, 10)$ con paso $0.01$ (`2,000` muestras; `80 %` train / `20 %` test) mediante una única neurona lineal `Input(1) → Dense(1)` (`2` parámetros: peso $w$ y sesgo $\hat{b}$).
   - **Laboratorio interactivo**: Permite ajustar $m$, $b$, épocas y tamaño de lote bajo demanda.
4. **Aproximación de Función Coseno (Celdas 19 a 24)**:
   - **Formulación**: Ajuste no lineal de $y = \cos(2\pi f x)$ ($f = 2\text{ Hz}$, $f_s = 1000\text{ Hz}$, $x \in [-2, 2)\text{ s}$, `4,000` muestras) con la arquitectura `Input(1) → Dense(64, ReLU) × 3 → Dense(1)` (`8,513` parámetros).
   - **Laboratorio interactivo**: Permite variar frecuencia, épocas, tamaño de lote y neuronas por capa oculta.
5. **Predicción de Series Temporales (Celdas 25 a 32)**:
   - **Formulación**: Ventanas deslizantes de entrada $w = 1000$ muestras para predecir $p = 200$ muestras futuras, evaluando predicción directa ($200$ muestras) y predicción autorregresiva realimentada a $10$ pasos ($2000$ muestras) entre cuatro arquitecturas (**DNN**, **SimpleRNN**, **LSTM** y **GRU**).
   - **Resultados originales almacenados en las Celdas 26 a 32**:

| Experimento en Notebook | Configuración de Datos y Partición | DNN (MSE Val) | SimpleRNN (MSE Val) | LSTM (MSE Val) | GRU (MSE Val) | Mejor MSE Autorregresivo (2000 m.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp. 1 (Celdas 26–29)** | Coseno puro ($N=40,000$, $194$ ventanas, 20 ép.) | **`0.002367`** | `0.012333` | `0.012573` | `0.012691` | No evaluado en Celda 29 |
| **Exp. 2 (Celda 30)** | Coseno con división cronológica 80/20 (150 ép. máx.) | **`0.000307`** | `0.013388` (63 ép.) | `0.012159` | `0.012885` | No evaluado en Celda 30 |
| **Exp. 3 (Celda 31)** | Sensor ambiental ($N=16,000$, Z-score, 60 ép. máx.) | **`0.008491`** | `0.186838` (33 ép.) | `0.193180` (53 ép.) | `0.188289` | **DNN: `0.005539`** (GRU: `0.2102`, LSTM: `0.2117`, RNN: `0.2692`) |
| **Exp. 4 (Celda 32)** | Sensor ampliado ($N=40,000$, 70/15/15, 64 u., 100 ép.) | **`0.004501`** | `0.160490` (41 ép.) | `0.106922` | `0.165826` (81 ép.) | Guardado del notebook concluyó antes de imprimir tabla test |

---

### 4.2. Módulo `MNIST` (`modules/mnist_view.py`)
Integra el sistema completo de reconocimiento de números manuscritos del **0 al 99**:

- **Pipeline de Visión por Computador**:
  1. Detección automática de polaridad por muestreo del borde perimetral e inversión si el fondo es claro.
  2. Estimación y sustracción de fondo mediante transformación morfológica *Top-Hat* (`cv2.MORPH_TOPHAT`).
  3. Binarización adaptativa/Otsu, apertura morfológica y filtrado de componentes conexas espurias.
  4. Segmentación espacial de izquierda a derecha de 1 o 2 dígitos (con corte automático por valle de proyección vertical si dos dígitos se tocan y validación estricta que rechaza lienzos vacíos o imágenes con $\ge 3$ dígitos).
  5. Redimensionamiento proporcional a caja máxima de $20\times 20$ píxeles y centrado en lienzo de $28\times 28$ mediante centro de masa $(c_y, c_x) \rightarrow (13.5, 13.5)$.

- **Comparación Cuantitativa de los Modelos Preentrenados (sobre dígitos individuales de MNIST 0–9)**:

| Métrica / Atributo | Red Densa Original (`mnist_mlp.keras`) | Red Convolucional (`mnist_cnn.keras`) |
| :--- | :---: | :---: |
| **Tensor y rango de entrada** | `(784,)` en `[0.0, 255.0]` (`normalized_0_1 = false`) | `(28, 28, 1)` en `[0.0, 1.0]` (`normalized_0_1 = true`) |
| **Parámetros entrenables** | `55,050` | `50,186` |
| **Épocas / Tamaño de lote** | `30` épocas / `batch_size = 32` | `30` épocas / `batch_size = 32` (`validation_split = 0.2`) |
| **Exactitud en Entrenamiento (`Train Accuracy`)** | `97.71 %` (`loss = 0.088044`) | **`99.97 %`** (`loss = 0.001031`) |
| **Exactitud en Validación (`Val Accuracy`)** | *No aplica (entrenado sin partición de validación)* | **`98.91 %`** (`val_loss = 0.077980`) |
| **Exactitud en Prueba Oficial MNIST (`Test Accuracy`, 10,000 dígitos)** | `95.66 %` (`test_loss = 0.235699`) | **`99.05 %`** (`test_loss = 0.062662`) |

> **Nota metodológica**: Las métricas anteriores corresponden a la clasificación de **dígitos individuales aislados (0–9)** del conjunto oficial MNIST. En la evaluación extremo a extremo del pipeline completo (preprocesamiento + segmentación + inferencia) sobre el banco de **24 imágenes manuscritas válidas (0–99)** y **2 casos de error controlado** registrados en `assets/mnist/reports/test_results.json`, el sistema obtuvo **`23 / 24` aciertos (`95.8 %`)** y **`2 / 2` rechazos controlados (`100 %`)**.

---

### 4.3. Módulo `CircuitAI` (`modules/circuitai_view.py`)
Integra los dos subsistemas conversacionales locales basados en **Ollama**:

1. **Subsistema 1 — Circuitos y Dispositivos (`core/circuitai/modelo.py`)**:
   - **Clasificador temático (*Guardrail*)**: Invoca `ChatOllama(model="qwen2.5:1.5b", temperature=0.1, repeat_penalty=1.1, num_ctx=2048, num_thread=4, num_predict=16)` con `PROMPT_CLASIFICADOR`. Si el resultado es distinto de `"VALIDO"`, devuelve inmediatamente `MENSAJE_RECHAZO` (`"Esta pregunta no hace parte del temario de Circuitos y Dispositivos."`).
   - **Generador especializado**: Si la consulta es `"VALIDO"`, ejecuta el modelo personalizado `circuitai` (`FROM qwen2.5:1.5b`, `temperature 0.3`, `top_p 0.8`, `top_k 20`, `repeat_penalty 1.1`, `num_ctx 2048`, `num_predict 256`, `timeout=180`).
2. **Subsistema 2 — Consulta Documental RAG (`core/circuitai/rag.py`)**:
   - **Procesamiento e indexación**: Requiere un archivo PDF y una descripción obligatoria; extrae el texto con `PyPDFLoader`, fragmenta con `RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)`, calcula embeddings con `nomic-embed-text` y almacena la colección en `TAM_Lab/.rag_cache/<sha256>/` con marcador `indexado.ok`.
   - **Recuperación híbrida (`BUSCAR_EN_DOCUMENTO`)**: Combina puntuación semántica por rango ($K = 4$), coincidencia léxica normalizada sin tildes, penalización ($\times 0.2$) para fragmentos de índice con puntos consecutivos (`\.{8,}`) y expansión de fragmentos vecinos ($\Delta \in (0, +1, +2, -1)$) hasta `7500` caracteres.
   - **Generación condicionada**: Invoca `llama-documental` (`FROM llama3.2:1b`, `temperature 0.3`, `top_p 0.9`, `repeat_penalty 1.15`, `num_ctx 4096`, `num_thread 6`, `num_predict 512`, `timeout=300`) y presenta tanto la respuesta como los fragmentos recuperados con número de página.

---

## 5. Requisitos de Hardware y Software

- **Sistema Operativo**: Linux (`x86_64`, verificado sobre Lubuntu / Ubuntu 24.04 LTS, kernel `6.17.0-19-generic`).
- **Memoria RAM y CPU**: Mínimo `7 GB` de RAM y `4–6` núcleos de CPU (no requiere tarjeta gráfica dedicada / GPU).
- **Intérprete de Python**: **Python `3.12`** (desarrollado y verificado con **Python `3.12.16`**).
- **Servicio Ollama** *(opcional para `Scratchpad` y `MNIST`; requerido para las funciones conversacionales de `CircuitAI`)*: Servidor local escuchando en `http://127.0.0.1:11434`.

---

## 6. Instalación y Ejecución Paso a Paso

Desde una terminal en Linux, sitúese en el directorio `TAM_Lab`:

```bash
cd /ruta/a/Actividades/TAM_Lab
```

### 6.1. Creación del Entorno Virtual e Instalación de Dependencias

```bash
# 1. Crear el entorno virtual aislado con Python 3.12
python3.12 -m venv .venv

# 2. Activar el entorno virtual
source .venv/bin/activate

# 3. Actualizar pip e instalar las dependencias verificadas
pip install --upgrade pip
pip install -r requirements.txt
# (Opcional: para replicar exactamente los 149 paquetes congelados del entorno de pruebas)
# pip install -r requirements-lock.txt

# 4. Verificar la ausencia de conflictos de dependencias
pip check
```

### 6.2. Verificación de Integridad Criptográfica de los Activos Internos

```bash
sha256sum -c CHECKSUMS.sha256
```

### 6.3. Ejecución de la Aplicación Streamlit

```bash
source .venv/bin/activate
streamlit run app.py
```

---

## 7. Configuración de Ollama para el Módulo `CircuitAI`

> **Nota de independencia**: Los módulos **Inicio**, **Scratchpad** y **MNIST** funcionan de manera **100 % autónoma** sin necesidad de que Ollama esté instalado o activo. Si Ollama está apagado, `CircuitAI` muestra un panel de diagnóstico con instrucciones claras y deshabilita de forma segura la entrada de chat sin interrumpir el resto de la aplicación.

Si desea utilizar las funciones conversacionales y de consulta documental PDF de **CircuitAI**, verifique el estado de Ollama y asegúrese de contar con los modelos necesarios ejecutando estos comandos **desde la raíz de `TAM_Lab`** *(solo es necesario descargar o crear aquellos modelos que aún no aparezcan en `ollama list`)*:

```bash
# 1. Comprobar que el servicio Ollama esté activo y listar modelos instalados
ollama list

# 2. Descargar los modelos base (solo si no aparecen en 'ollama list')
ollama pull qwen2.5:1.5b
ollama pull llama3.2:1b
ollama pull nomic-embed-text

# 3. Crear los dos modelos personalizados a partir de los Modelfiles conservados en TAM_Lab
# (Ejecutar desde la raíz de TAM_Lab; solo es necesario si no existen en 'ollama list')
ollama create circuitai -f core/circuitai/Modelfile
ollama create llama-documental -f core/circuitai/Modelfile.documental
```

### Inspección y Liberación Manual de Memoria RAM en Ollama

Ollama mantiene temporalmente en memoria RAM los modelos recién utilizados (`llama-server`) durante su ventana `keep_alive` predeterminada (5 minutos). Puede liberar esa memoria en cualquier momento mediante cualquiera de estas dos vías:

1. **Desde la interfaz gráfica de `TAM Lab`**: En la sección **CircuitAI**, abra el desplegable **"Diagnóstico del Servicio Local Ollama y Modelos Requeridos"**, revise la tabla de modelos cargados en RAM y pulse el botón **"Liberar de memoria RAM"**.
2. **Desde la terminal de Linux**:
   ```bash
   # Ver qué modelos están cargados actualmente en memoria RAM
   ollama ps

   # Descargar un modelo de la memoria RAM inmediatamente sin borrarlo del disco
   ollama stop circuitai
   ollama stop qwen2.5:1.5b
   ollama stop llama-documental
   ollama stop nomic-embed-text
   ```

---

## 8. Ejecución de Pruebas Automatizadas (`pytest`)

El directorio `TAM_Lab/tests/` incluye dos suites de pruebas automatizadas portables que no dependen de las carpetas de los proyectos originales:

1. **Suite Rápida (`tests/test_fast_suite.py`)**: Verifica integridad `SHA-256` (`CHECKSUMS.sha256`), carga del notebook (`33` celdas), preprocesamiento/segmentación e inferencia `MLP` y `CNN` en `MNIST`, simulación de ausencia de Ollama, navegación en `AppTest` e independencia de rutas. No requiere conexión de red ni servicio Ollama activo.
   ```bash
   .venv/bin/pytest tests/test_fast_suite.py -v
   ```
2. **Suite Completa con Entrenamientos e Inferencia de Ollama (`tests/test_ollama_and_training.py`)**: Ejecuta entrenamientos reducidos en `Scratchpad` verificando que `tf.keras.backend.clear_session()` preserve intactas las predicciones y *Feature Maps* de los modelos `MNIST` en caché, y prueba en vivo la clasificación temática, el pipeline RAG y la liberación manual de RAM en Ollama.
   ```bash
   .venv/bin/pytest tests/ -v
   ```

---

## 9. Solución de Problemas Frecuentes y Limitaciones Técnicas

### Solución de Problemas Frecuentes
- **El módulo `CircuitAI` aparece deshabilitado**: Verifique con `ollama list` que el servicio local responda en `http://127.0.0.1:11434` y que los modelos `qwen2.5:1.5b`, `circuitai`, `nomic-embed-text` y `llama-documental` estén listados.
- **Error `"No se encontró texto en el PDF."` al procesar un documento**: El archivo PDF corresponde a un documento escaneado como imagen sin capa de texto seleccionable (OCR). Utilice un documento PDF con texto embebido.
- **Primera carga del subconjunto de prueba oficial MNIST (0–9) en la pestaña CNN**: Las 26 imágenes manuscritas de `assets/mnist/sample_images/` y las 3 fotografías de `assets/mnist/images/` funcionan 100 % sin Internet. Únicamente el tercer modo opcional (*"Seleccionar imagen individual del conjunto de prueba MNIST (0 - 9)"*) invoca `tf.keras.datasets.mnist.load_data()`, el cual requiere que `~/.keras/datasets/mnist.npz` esté en caché local o disponer de conexión en la primera descarga.

### Limitaciones Técnicas y Académicas Documentadas
1. **Saturación de probabilidades Softmax en `mnist_mlp.keras`**: Dado que el modelo MLP original fue entrenado sobre intensidades `[0, 255]` sin normalizar, sus *logits* son de gran magnitud y saturan la capa Softmax cerca del `100 %`.
2. **Segmentación espacial limitada a 1 o 2 dígitos (rango 0–99)**: El pipeline morfológico rechaza de forma controlada imágenes sin trazos o con 3 o más componentes conexas válidas. Trazos manuscritos fuertemente superpuestos pueden no separarse mediante el corte por proyección vertical.
3. **Costo computacional en CPU de redes recurrentes (`SimpleRNN`, `LSTM`, `GRU`)**: En ventanas de longitud $w = 1000$ sobre CPU sin GPU, cada época recurrente toma entre `17 s` y `32 s`, frente a `~0.4 s` por época en la arquitectura `DNN`.
4. **Capacidad y alcance de seguridad de modelos de lenguaje de 1B–1.5B**: Los modelos `qwen2.5:1.5b` y `llama3.2:1b` permiten ejecución local en CPU, pero pueden presentar imprecisiones en razonamientos extensos o consultas ambiguas. Asimismo, el clasificador `PROMPT_CLASIFICADOR` constituye un filtro funcional académico y **no debe interpretarse como una garantía absoluta frente a ataques adversariales de *prompt injection***.

---

## 10. Créditos y Referencias Académicas

- **Contexto Académico**: Proyecto desarrollado para la asignatura **Teoría del Aprendizaje de Máquina (TAM)** del programa de **Ingeniería Electrónica**, **Universidad Nacional de Colombia, Sede Manizales** (Periodo **2026-II**).
- **Proyectos Base Integrados**:
  - `Scratchpad` (`scratchpad_General.ipynb`).
  - `task_MNIST` (`Clase_05_11_26_TAM.ipynb`, `mnist_mlp.keras`, `mnist_cnn.keras` y pipeline de segmentación 0–99).
  - `CircuitAI` (`modelo.py`, `prompts.py`, `rag.py`, `Modelfile` y `Modelfile.documental`).
- **Bibliotecas y Tecnologías Principales**: [Streamlit](https://streamlit.io/), [TensorFlow / Keras](https://www.tensorflow.org/), [Scikit-Learn](https://scikit-learn.org/), [OpenCV](https://opencv.org/), [LangChain](https://www.langchain.com/), [ChromaDB](https://www.trychroma.com/) y [Ollama](https://ollama.com/).
