# Proyecto TAM: Reconocimiento de Números Manuscritos del 0 al 99 (MLP y CNN)

## 1. Descripción del proyecto

Este proyecto académico de **Teoría de Aprendizaje de Máquina (TAM)** implementa una aplicación interactiva en Python y **Streamlit** para el reconocimiento de números manuscritos entre **0 y 99** utilizando redes neuronales entrenadas sobre el conjunto de datos **MNIST** (TensorFlow / Keras).

La aplicación integra y compara dos enfoques desarrollados en clase:
1. **Red Neuronal Densa (Perceptrón Multicapa — MLP)**, implementada a partir del cuaderno `Clase_05_11_26_TAM.ipynb`.
2. **Red Neuronal Convolucional (CNN)**, implementada a partir del cuaderno actualizado `scratchpad_General.ipynb`.

Ambos modelos clasifican dígitos individuales (10 clases, del `0` al `9`) y se apoyan en un pipeline compartido de visión por computador y segmentación espacial para detectar, ordenar de izquierda a derecha y reconstruir números completos de una o dos cifras (**0 a 99**). Además, el módulo convolucional incorpora herramientas de interpretabilidad para inspeccionar mapas de activación (*Feature Maps*) y los filtros aprendidos por la red.

---

## 2. Funcionalidades

La interfaz gráfica en Streamlit (`app.py`) se organiza en dos pestañas independientes con las siguientes capacidades:

- **Clasificación MLP de 0 a 99 (`Red Densa Original (0 al 99)`)**:
  - Preprocesamiento automático de polaridad (adaptación a fondo negro `0` y trazo claro `[0, 255]`), eliminación morfológica de fondo (*Top-Hat*), umbralización de Otsu y segmentación espacial de 1 o 2 dígitos.
  - Inferencia por dígito con el modelo denso `models/mnist_mlp.keras` en el rango original `[0, 255]` y reconstrucción posicional (decenas y unidades).
- **Clasificación CNN de 0 a 99 mediante segmentación (`Red Convolucional (CNN)`)**:
  - Reutilización del pipeline de segmentación espacial para separar 1 o 2 dígitos manuscritos, normalizando cada recorte de $28 \times 28$ píxeles al rango **`[0, 1]`** con forma `(28, 28, 1)`.
  - Clasificación independiente de cada segmento con `models/mnist_cnn.keras` y combinación ordenada del número entre `0` y `99` (incluyendo manejo explícito de ceros iniciales como `"07"` $\rightarrow$ valor `7`).
- **Reconocimiento individual de dígitos del 0 al 9**:
  - Tanto en imágenes manuscritas de un solo dígito como mediante un selector interactivo del conjunto de prueba oficial de **MNIST** en la pestaña CNN.
- **Carga de imágenes propias y galería de prueba**:
  - Soporte para subir archivos locales (`PNG`, `JPG`, `JPEG`, `BMP`, `WebP`) o seleccionar muestras de la galería de imágenes manuscritas generadas en `tests/sample_images/`.
- **Visualización de predicciones y probabilidades**:
  - Desglose visual de la imagen original, cajas delimitadoras ordenadas (`D1`, `D2`), recortes normalizados a $28 \times 28$ y gráficas de barras con la distribución de probabilidades **Softmax** de las 10 clases para cada dígito.
- **Visualización de Feature Maps (`Convolucion_1` y `Convolucion_2`)**:
  - Extracción de salidas intermedias mediante `tf.keras.Model` sobre el dígito individual seleccionado (permitiendo elegir cuál de los dos dígitos segmentados analizar) y representación de los primeros **16 mapas de características** en una cuadrícula $4 \times 4$.
- **Visualización de filtros convolucionales aprendidos**:
  - Inspección interactiva de los 32 kernels de $3 \times 3$ aprendidos en la capa `Convolucion_1` (`get_weights()[0]` con forma `(3, 3, 1, 32)`), mostrando tanto el mapa de calor en escala de grises como su matriz numérica exacta.

---

## 3. Arquitecturas

Ambos modelos están construidos con la **Functional API** de Keras en `src/model_manager.py` y cuentan únicamente con **10 neuronas de salida (`0` al `9`)**. Ninguno de los dos es un clasificador directo de 100 clases; el reconocimiento de números de dos cifras (`0` a `99`) se logra segmentando la imagen en dígitos individuales, clasificando cada uno por separado y combinando sus predicciones posicionalmente:

$$\text{Número} = \sum_{i=0}^{n-1} d_i \cdot 10^{n - 1 - i} \in [0, 99], \quad n \in \{1, 2\}$$

### 3.1 Red Neuronal Densa (MLP — `Clase_05_11_26_TAM.ipynb`)
Opera sobre vectores aplanados con intensidades sin normalizar en **`[0, 255]`**:

| Capa | Tipo | Configuración | Forma de salida | Parámetros |
| :--- | :--- | :--- | :--- | ---: |
| Entrada | `InputLayer` | `shape=(784,)` ($28 \times 28$ aplanado) | `(None, 784)` | 0 |
| Oculta 1 | `Dense` | 64 unidades, activación `ReLU` | `(None, 64)` | 50.240 |
| Oculta 2 | `Dense` | 64 unidades, activación `ReLU` | `(None, 64)` | 4.160 |
| Salida | `Dense` | 10 unidades, activación `Softmax` | `(None, 10)` | 650 |
| **Total** | | **Archivo**: `models/mnist_mlp.keras` | | **55.050** |

### 3.2 Red Neuronal Convolucional (CNN — `scratchpad_General.ipynb`)
Opera sobre tensores 2D con canal explícito `(28, 28, 1)` e intensidades normalizadas en **`[0, 1]`**:

| Nombre de capa | Tipo | Configuración | Forma de salida | Parámetros |
| :--- | :--- | :--- | :--- | ---: |
| `Input` | `InputLayer` | `shape=(28, 28, 1)` | `(None, 28, 28, 1)` | 0 |
| `Convolucion_1` | `Conv2D` | 32 filtros, kernel $3 \times 3$, `ReLU`, `strides=1`, `padding="same"` | `(None, 28, 28, 32)` | 320 |
| `Pooling_1` | `MaxPooling2D` | `pool_size=(2, 2)` | `(None, 14, 14, 32)` | 0 |
| `Convolucion_2` | `Conv2D` | 64 filtros, kernel $3 \times 3$, `ReLU`, `strides=1`, `padding="same"` | `(None, 14, 14, 64)` | 18.496 |
| `Pooling_2` | `MaxPooling2D` | `pool_size=(2, 2)` | `(None, 7, 7, 64)` | 0 |
| `Flatten` | `Flatten` | Aplanado de mapas $7 \times 7 \times 64$ | `(None, 3136)` | 0 |
| `Densa` | `Dense` | 10 unidades, activación `Softmax` | `(None, 10)` | 31.370 |
| **Total** | | **Archivo**: `models/mnist_cnn.keras` | | **50.186** |

---

## 4. Entrenamiento CNN

El modelo convolucional fue entrenado siguiendo la configuración definida en las celdas 6 a 9 de `scratchpad_General.ipynb` (reproducible mediante `src/train_cnn.py`) y sus métricas quedaron registradas en `models/cnn_training_metrics.json`:

### 4.1 Configuración de entrenamiento
- **Épocas (`epochs`)**: `30`
- **Tamaño de lote (`batch_size`)**: `32`
- **Partición de validación (`validation_split`)**: `0.2` (48.000 imágenes de entrenamiento y 12.000 de validación)
- **Optimizador**: `Adam`
- **Función de pérdida**: `sparse_categorical_crossentropy`
- **Métrica**: `accuracy`
- **Normalización de entrada**: Píxeles en `float32` escalados a `[0.0, 1.0]` con forma `(28, 28, 1)`

### 4.2 Resultados obtenidos (dígitos MNIST individuales)
- **Exactitud en entrenamiento (`final_train_accuracy`)**: **99,97 %** (pérdida: `0,0010`)
- **Exactitud en validación (`final_val_accuracy`)**: **98,91 %** (pérdida: `0,0780`)
- **Exactitud en prueba (`test_accuracy`)**: **99,05 %** (pérdida: `0,0627`)
- **Parámetros totales entrenables**: **50.186**

*(En comparación, el modelo MLP original de 55.050 parámetros entrenado durante 30 épocas alcanzó **97,71 %** en entrenamiento y **95,66 %** en prueba).*

> **Notas importantes sobre las métricas**:
> 1. **Evaluación sobre dígitos individuales**: Las exactitudes reportadas corresponden exclusivamente a la clasificación de dígitos aislados del conjunto MNIST (`0` al `9`), no a la tasa de acierto extremo a extremo sobre imágenes compuestas por números de dos cifras.
> 2. **Observación sobre posible sobreajuste (*overfitting*)**: Al entrenar durante 30 épocas completas, la exactitud de entrenamiento alcanza prácticamente el 100 % (`99,97 %` con pérdida `0,0010`), mientras que la exactitud en validación (`98,91 %`) y prueba (`99,05 %`) se estabiliza alrededor del 99 % con una pérdida mayor (`~0,06–0,08`). Esta brecha indica un ligero sobreajuste a las muestras de entrenamiento en las últimas épocas, aunque la capacidad de generalización sobre el conjunto de prueba de MNIST se mantiene alta (`99,05 %`).

---

## 5. Estructura del proyecto

```text
task_MNIST/
├── app.py                            # Aplicación principal en Streamlit (pestañas MLP y CNN)
├── requirements.txt                  # Dependencias de Python
├── pytest.ini                        # Configuración de pruebas con pytest
├── README.md                         # Documentación del proyecto
├── Clase_05_11_26_TAM.ipynb          # Cuaderno de referencia original (Red Densa MLP)
├── scratchpad_General.ipynb          # Cuaderno actualizado (CNN, filtros y Feature Maps)
├── images/                           # Imágenes adicionales de prueba manual
├── models/
│   ├── mnist_mlp.keras               # Modelo MLP entrenado (30 épocas, entrada [0, 255])
│   ├── training_metrics.json         # Métricas de entrenamiento y prueba del MLP
│   ├── mnist_cnn.keras               # Modelo CNN entrenado (30 épocas, entrada [0, 1])
│   └── cnn_training_metrics.json     # Métricas de entrenamiento, validación y prueba de la CNN
├── src/
│   ├── __init__.py
│   ├── model_manager.py              # Definición, carga y persistencia de arquitecturas MLP y CNN
│   ├── train_cnn.py                  # Script CLI independiente para entrenar la CNN
│   ├── preprocessing.py              # Preprocesamiento de imagen y adaptación geométrica 28×28
│   ├── segmentation.py               # Segmentación espacial de 1 o 2 dígitos (0 a 99)
│   └── inference.py                  # Pipelines de inferencia 0–99 para MLP y CNN
└── tests/
    ├── generate_test_images.py       # Generador de galería de imágenes manuscritas de prueba
    ├── evaluate_suite.py             # Evaluación experimental del pipeline
    ├── test_pipeline.py              # Pruebas automatizadas unitarias e integrales
    ├── test_results.json             # Registro JSON de pruebas
    ├── REPORTE_PRUEBAS.md            # Reporte técnico de pruebas del pipeline
    └── sample_images/                # Galería de imágenes manuscritas (1 y 2 dígitos)
```

---

## 6. Instalación y ejecución

Instrucciones reproducibles en sistemas **Linux** desde la carpeta raíz del proyecto (`Actividades/task_MNIST`):

### 6.1 Crear y activar un entorno virtual
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 6.2 Instalar dependencias
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 6.3 Ejecutar la aplicación en Streamlit
Los modelos preentrenados (`models/mnist_mlp.keras` y `models/mnist_cnn.keras`) ya se incluyen listos para inferencia:
```bash
python -m streamlit run app.py
```

### 6.4 Entrenar opcionalmente el modelo CNN
Si se desea reentrenar la red convolucional desde cero (30 épocas por defecto o un número menor para pruebas rápidas):
```bash
python -m src.train_cnn --epochs 30
```

---

## 7. Limitaciones

- **Clasificación nativa de dígitos individuales**: Tanto el MLP como la CNN tienen una capa de salida de 10 clases (`0` a `9`), por lo que solo clasifican un dígito a la vez en un lienzo de $28 \times 28$ píxeles.
- **Dependencia de la etapa de segmentación para el rango 0–99**: El reconocimiento correcto de números de dos cifras depende directamente de que `src/segmentation.py` logre aislar cada dígito de izquierda a derecha. Si dos dígitos manuscritos están excesivamente superpuestos, o si la imagen contiene ruido fuerte o más de dos componentes principales, la segmentación puede fallar o ser rechazada.
- **Diferencia de dominio frente a imágenes propias**: El `99,05 %` de exactitud de la CNN (y `95,66 %` del MLP) se mide sobre la partición de prueba estándar de MNIST. En fotografías o trazos propios con caligrafía atípica, iluminación muy irregular o grosores extremos, el desempeño real puede ser menor.
- **Feature Maps por dígito individual**: Dado que la entrada de la CNN es de forma `(1, 28, 28, 1)`, los mapas de activación de `Convolucion_1` y `Convolucion_2` se calculan y visualizan sobre el **dígito segmentado seleccionado** (`Dígito 1` o `Dígito 2`), nunca sobre la imagen completa de dos cifras sin segmentar.
