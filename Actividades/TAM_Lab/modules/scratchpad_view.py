"""
Vista completa del módulo Scratchpad (Etapa 5).

Transforma el cuaderno `scratchpad_General.ipynb` (33 celdas, 5 secciones) en un
laboratorio académico interactivo dentro de TAM Lab, respetando estrictamente:
- Carga sin importar TensorFlow ni ejecutar celdas al abrir o navegar.
- Diferenciación explícita entre:
  1) Resultados originales de `Scratchpad` (salidas y gráficas PNG almacenadas en el notebook).
  2) Resultados complementarios de `task_MNIST` (referencia clara para la Etapa 6 sin atribuirlos al notebook).
  3) Nuevos experimentos interactivos ejecutados bajo demanda por el usuario.
- Gestión eficiente de memoria RAM (7 GB, 6 núcleos CPU, sin GPU): cierre inmediato
  de figuras Matplotlib (`plt.close(fig)`), limpieza de sesión Keras y advertencias
  antes de configuraciones costosas.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.mnist.cache_providers import (
    ensure_samples_available,
    get_cached_cnn_model,
    get_cached_mlp_model,
    render_cnn_feature_maps_figures,
    render_cnn_filter_figure,
    render_probabilities_chart,
)
from core.mnist.inference import predict_number_from_image, predict_number_from_image_cnn
from core.mnist.model_manager import get_cnn_training_metrics, get_training_metrics
from core.mnist.preprocessing import ImageProcessingError
from core.mnist.segmentation import SegmentationError
from core.scratchpad.experiments import (
    CosineExperimentResult,
    LinearRegressionResult,
    TimeSeriesExperimentResult,
    run_cosine_experiment,
    run_linear_regression_experiment,
    run_time_series_single_model_experiment,
)
from core.scratchpad.notebook_loader import (
    ScratchpadSectionData,
    load_scratchpad_notebook,
)


def _badge_original() -> None:
    st.markdown(
        '<span class="tam-badge tam-badge-orig">Resultado Original Scratchpad</span>',
        unsafe_allow_html=True,
    )


def _badge_complementary() -> None:
    st.markdown(
        '<span class="tam-badge tam-badge-comp">Resultado Complementario task_MNIST</span>',
        unsafe_allow_html=True,
    )


def _badge_experiment() -> None:
    st.markdown(
        '<span class="tam-badge tam-badge-exp">Nuevo Experimento Interactivo</span>',
        unsafe_allow_html=True,
    )


def _render_notebook_cells_expander(section: ScratchpadSectionData) -> None:
    """Muestra el código fuente original celda por celda dentro de un bloque expandible."""
    c_start, c_end = section.cell_range
    with st.expander(
        f"Ver código fuente original del notebook (Celdas {c_start} a {c_end})",
        expanded=False,
    ):
        for cell in section.cells:
            if cell.cell_type == "markdown":
                st.caption(f"Celda {cell.index} [Markdown]: `{cell.source.strip()}`")
            else:
                st.markdown(f"**Celda {cell.index} (Código Python)**")
                st.code(cell.source, language="python")


# =============================================================================
# SUBSECCIÓN 1: RED NEURONAL DENSA (CELDAS 0 A 4)
# =============================================================================

def _render_dense_section(section: ScratchpadSectionData) -> None:
    st.markdown("### 1. Red Neuronal Densa (Perceptrón Multicapa — Celdas 0 a 4)")
    st.markdown(
        "**Descripción y objetivo**: Construir un Perceptrón Multicapa (MLP) mediante la "
        "*Functional API* de Keras para clasificar dígitos manuscritos del conjunto **MNIST** "
        "(`60,000` imágenes de entrenamiento y `10,000` de prueba de $28 \\times 28$ píxeles) "
        "en `10` clases (`0` al `9`), operando directamente sobre vectores aplanados de `784` "
        "componentes en el rango de intensidades original `[0, 255]`."
    )

    # Fundamento matemático
    with st.container(border=True):
        st.markdown("#### Fundamento Matemático *(Explicación académica coherente con el código)*")
        st.markdown(
            "Cada imagen $\\mathbf{X} \\in \\{0, 1, \\dots, 255\\}^{28 \\times 28}$ se aplana en un vector "
            "$\\mathbf{x} \\in \\mathbb{R}^{784}$ y atraviesa dos capas ocultas densas con activación $\\text{ReLU}$ "
            "seguidas de una capa de salida $\\text{Softmax}$ de 10 unidades:"
        )
        st.latex(
            r"""
            \mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1), \quad
            \mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2), \quad
            \hat{y}_k = \text{Softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=0}^{9} e^{z_j}}
            """
        )
        st.markdown("La red se optimiza con **Adam** minimizando la entropía cruzada categórica dispersa (*Sparse Categorical Crossentropy*):")
        st.latex(
            r"""
            \mathcal{L}_{\text{SCCE}}(y, \hat{\mathbf{y}}) = -\ln\left(\hat{y}_{y}\right), \quad y \in \{0, 1, \dots, 9\}
            """
        )

    # Arquitectura y parámetros originales
    col_arch, col_params = st.columns([1.4, 1])
    with col_arch:
        st.markdown("#### Arquitectura Neuronal Original (Celda 2 y 3)")
        arch_df = pd.DataFrame(
            [
                {"Capa": "InputLayer", "Configuración": "shape=(784,)", "Salida": "(None, 784)", "Parámetros": "0"},
                {"Capa": "Dense (Cp1)", "Configuración": "64 unidades, ReLU", "Salida": "(None, 64)", "Parámetros": "50,240"},
                {"Capa": "Dense (Cp2)", "Configuración": "64 unidades, ReLU", "Salida": "(None, 64)", "Parámetros": "4,160"},
                {"Capa": "Dense (Out)", "Configuración": "10 unidades, Softmax", "Salida": "(None, 10)", "Parámetros": "650"},
                {"Capa": "Total", "Configuración": "Functional API", "Salida": "10 clases", "Parámetros": "55,050 (215.04 KB)"},
            ]
        )
        st.dataframe(arch_df, width="stretch", hide_index=True)

    with col_params:
        st.markdown("#### Parámetros Originales (Celdas 1 a 4)")
        st.markdown(
            """
            - **Preprocesamiento**: `reshape(N, 28*28)` con intensidades en `[0, 255]` *(sin dividir por 255)*.
            - **Optimizador**: `'adam'`
            - **Función de pérdida**: `'sparse_categorical_crossentropy'`
            - **Métrica**: `['accuracy']`
            - **Épocas (`epochs`)**: `30`
            - **Tamaño de lote (`batch_size`)**: `32`
            """
        )

    _render_notebook_cells_expander(section)

    # Resultados y gráficas originales almacenados en el notebook
    st.markdown("#### Resultados y Gráficas Almacenados en `scratchpad_General.ipynb`")
    _badge_original()

    col_img, col_out = st.columns([1, 1.6])
    with col_img:
        png_list = section.all_png_images
        if png_list:
            cell_idx, _, png_bytes = png_list[0]
            st.image(
                png_bytes,
                caption=f"Gráfica original almacenada en Celda {cell_idx}: Muestra x_train[0] (28×28 en escala de grises)",
                width=280,
            )

    with col_out:
        st.markdown("**Salidas textuales registradas en las Celdas 3 y 4 del notebook:**")
        cell3_texts = "\n".join(section.cells[3].text_outputs)
        st.code(cell3_texts, language="text")

        st.warning(
            "**Nota de integridad científica sobre la Celda 4 del notebook original**:\n\n"
            "En `scratchpad_General.ipynb`, la ejecución de `Model.fit(x_train, y_train, epochs=30, batch_size=32)` "
            "en la **Celda 4** fue detenida manualmente por el usuario al iniciar la `Epoch 1/30` (`KeyboardInterrupt`). "
            "Por tanto, el archivo `scratchpad_General.ipynb` no almacena métricas finales de entrenamiento para esta celda."
        )

    # Interpretación técnica y vinculación complementaria con task_MNIST (Etapa 6)
    with st.container(border=True):
        st.markdown("#### Interpretación Técnica y Modelo Complementario (`task_MNIST`)")
        _badge_complementary()
        mlp_metrics = get_training_metrics()
        st.markdown(
            f"""
            1. **Efecto del rango `[0, 255]` sin normalizar**: Al introducir píxeles con valores de hasta `255` en dos capas densas `ReLU`, las combinaciones lineales producen *logits* de gran magnitud antes de la capa `Softmax`, provocando que las probabilidades predichas tiendan a saturarse cerca de `1.0` (`100%`).
            2. **Ausencia de invarianza espacial**: Al aplanar la matriz $28 \\times 28$ a un vector de `784` elementos en la primera capa (`50,240` parámetros solo en `Cp1`), la red pierde la topología bidimensional de vecindad entre píxeles.
            3. **Resultado complementario de `task_MNIST` (`mnist_mlp.keras`)**: Aunque la Celda 4 de `scratchpad_General.ipynb` fue interrumpida con `KeyboardInterrupt`, esta misma arquitectura de `{mlp_metrics.get('total_params', 55050):,}` parámetros se entrenó durante `{mlp_metrics.get('epochs', 30)}` épocas completas en `task_MNIST` (`Clase_05_11_26_TAM.ipynb`), alcanzando sobre dígitos individuales de MNIST:
               - **Exactitud en entrenamiento (`final_train_accuracy`)**: `{mlp_metrics.get('final_train_accuracy', 0.9771) * 100:.2f}%` (pérdida: `{mlp_metrics.get('final_train_loss', 0.0880):.4f}`)
               - **Exactitud en prueba (`test_accuracy`)**: `{mlp_metrics.get('test_accuracy', 0.9566) * 100:.2f}%` (pérdida: `{mlp_metrics.get('test_loss', 0.2357):.4f}`)
            """
        )

        st.divider()
        st.markdown("##### Verificación Interactiva con el Modelo Preentrenado `mnist_mlp.keras` *(Bajo demanda)*")
        st.caption(
            "Reutiliza las funciones de `core/mnist/` sin recargar el modelo si ya está en caché. "
            "Etiquetado explícitamente como **Resultado complementario de task_MNIST**."
        )
        samples = ensure_samples_available()
        default_s = "single_digit_3.png" if "single_digit_3.png" in samples else list(samples.keys())[0]
        sp_mlp_col1, sp_mlp_col2 = st.columns([1.4, 1])
        with sp_mlp_col1:
            sp_mlp_sample = st.selectbox(
                "Seleccione una imagen manuscrita de prueba (`assets/mnist/sample_images`):",
                options=list(samples.keys()),
                index=list(samples.keys()).index(default_s),
                key="sp_mlp_comp_sample_sel",
            )
        with sp_mlp_col2:
            st.write("")
            run_sp_mlp = st.button(
                "Probar inferencia con mnist_mlp.keras",
                type="primary",
                width="stretch",
                key="sp_btn_comp_mlp",
            )

        if run_sp_mlp and sp_mlp_sample:
            try:
                mlp_model = get_cached_mlp_model()
                pil_img = Image.open(samples[sp_mlp_sample])
                st.session_state["sp_comp_mlp_res"] = predict_number_from_image(pil_img, model=mlp_model)
                st.session_state["sp_comp_mlp_name"] = sp_mlp_sample
            except (ImageProcessingError, SegmentationError) as err:
                st.session_state["sp_comp_mlp_res"] = None
                st.warning(f"Error controlado de validación/segmentación en `{sp_mlp_sample}`: {err}")

        sp_mlp_res = st.session_state.get("sp_comp_mlp_res")
        if sp_mlp_res is not None:
            r_c1, r_c2, r_c3 = st.columns([1, 1, 1.8])
            with r_c1:
                st.image(
                    sp_mlp_res.segmentation.annotated_rgb,
                    caption=f"Segmentación ({st.session_state.get('sp_comp_mlp_name', '')})",
                    width=180,
                )
            with r_c2:
                st.metric("Número Reconocido", f"{sp_mlp_res.recognized_number}", delta=f"Dígitos: {sp_mlp_res.formatted_string}")
                st.metric("Confianza Softmax", f"{sp_mlp_res.joint_confidence * 100:.2f}%")
            with r_c3:
                dp0 = sp_mlp_res.digit_predictions[0]
                fig_p = render_probabilities_chart(dp0.probabilities, dp0.predicted_digit)
                st.pyplot(fig_p, width="stretch")
                plt.close(fig_p)


# =============================================================================
# SUBSECCIÓN 2: RED NEURONAL CONVOLUCIONAL (CELDAS 5 A 13)
# =============================================================================

def _render_cnn_section(section: ScratchpadSectionData) -> None:
    st.markdown("### 2. Red Neuronal Convolucional (CNN — Celdas 5 a 13)")
    st.markdown(
        "**Descripción y objetivo**: Diseñar una Red Neuronal Convolucional (CNN) sobre MNIST "
        "normalizando las imágenes al intervalo `[0, 1]` con canal explícito `(28, 28, 1)`, "
        "y construir un submodelo extractor sobre la capa `Convolucion_1` para inspeccionar "
        "visualmente los filtros $3 \\times 3$ (`WC1`) y los primeros 16 mapas de activación (*Feature Maps*)."
    )

    with st.container(border=True):
        st.markdown("#### Fundamento Matemático *(Explicación académica coherente con el código)*")
        st.markdown(
            "Dada una imagen normalizada $\\mathbf{X} \\in [0, 1]^{28 \\times 28 \\times 1}$, una capa `Conv2D` "
            "con relleno `padding='same'` y paso `strides=1` calcula para cada canal de salida $k$ el mapa de activación:"
        )
        st.latex(
            r"""
            \mathbf{A}^{(k)}_{i,j} = \text{ReLU}\left( \sum_{u=-1}^{1} \sum_{v=-1}^{1} \sum_{c=1}^{C_{\text{in}}} \mathbf{W}^{(k)}_{u,v,c} \, \mathbf{X}_{i+u, j+v, c} + b^{(k)} \right)
            """
        )
        st.markdown(
            "Posteriormente, `MaxPooling2D(pool_size=(2, 2))` reduce a la mitad la resolución espacial "
            "conservando la activación máxima en cada ventana $2 \\times 2$, otorgando invarianza local a traslaciones:"
        )
        st.latex(
            r"""
            \mathbf{P}^{(k)}_{i,j} = \max_{0 \le u, v \le 1} \mathbf{A}^{(k)}_{2i+u, \, 2j+v}
            """
        )

    col_arch, col_params = st.columns([1.5, 1])
    with col_arch:
        st.markdown("#### Arquitectura CNN y Dimensiones por Capa (Celda 7)")
        cnn_arch_df = pd.DataFrame(
            [
                {"Nombre": "Input", "Tipo": "InputLayer", "Configuración": "shape=(28, 28, 1)", "Tensor Salida": "(None, 28, 28, 1)", "Parámetros": "0"},
                {"Nombre": "Convolucion_1", "Tipo": "Conv2D", "Configuración": "32 filtros, 3×3, ReLU, same", "Tensor Salida": "(None, 28, 28, 32)", "Parámetros": "320"},
                {"Nombre": "Pooling_1", "Tipo": "MaxPooling2D", "Configuración": "pool_size=(2, 2)", "Tensor Salida": "(None, 14, 14, 32)", "Parámetros": "0"},
                {"Nombre": "Convolucion_2", "Tipo": "Conv2D", "Configuración": "64 filtros, 3×3, ReLU, same", "Tensor Salida": "(None, 14, 14, 64)", "Parámetros": "18,496"},
                {"Nombre": "Pooling_2", "Tipo": "MaxPooling2D", "Configuración": "pool_size=(2, 2)", "Tensor Salida": "(None, 7, 7, 64)", "Parámetros": "0"},
                {"Nombre": "Flatten", "Tipo": "Flatten", "Configuración": "7 × 7 × 64 → 3136", "Tensor Salida": "(None, 3136)", "Parámetros": "0"},
                {"Nombre": "Densa", "Tipo": "Dense", "Configuración": "10 unidades, Softmax", "Tensor Salida": "(None, 10)", "Parámetros": "31,370"},
                {"Nombre": "Total", "Tipo": "Model", "Configuración": "Functional API", "Tensor Salida": "10 clases", "Parámetros": "50,186"},
            ]
        )
        st.dataframe(cnn_arch_df, width="stretch", hide_index=True)

    with col_params:
        st.markdown("#### Parámetros Originales (Celdas 6 a 13)")
        st.markdown(
            """
            - **Preprocesamiento**: `(x.astype('float32') / 255.0)[..., np.newaxis]` $\\rightarrow [0.0, 1.0]$.
            - **Optimizador**: `'adam'`
            - **Función de pérdida**: `'sparse_categorical_crossentropy'`
            - **Épocas (`epochs`)**: `30`
            - **Tamaño de lote (`batch_size`)**: `32`
            - **Validación (`validation_split`)**: `0.2`
            - **Kernels `Convolucion_1`**: `(3, 3, 1, 32)` (Celda 10: `WC1[:, :, 0, 2]`).
            - **Submodelo Feature Maps**: `outputs=Model.get_layer("Convolucion_1").output` (Celdas 11–13).
            """
        )

    _render_notebook_cells_expander(section)

    st.markdown("#### Estado de Salidas en `scratchpad_General.ipynb`")
    _badge_original()
    st.info(
        "**Registro de auditoría del notebook original**:\n\n"
        "En el archivo `scratchpad_General.ipynb`, las **Celdas 6 a 13** contienen el código fuente completo "
        "de la arquitectura CNN, la extracción del filtro `WC1[:, :, 0, 2]` y la cuadrícula $4 \\times 4$ de los "
        "primeros 16 mapas de activación de `Convolucion_1`, pero **fueron guardadas sin salidas de ejecución (`outputs: []`)** "
        "dentro del archivo `.ipynb`."
    )

    # Explorador interactivo ligero de dimensiones y filtros (sin cargar TensorFlow)
    with st.container(border=True):
        st.markdown("#### Simulador Interactivo de Geometría Convolucional y Kernels $3 \\times 3$ (En CPU, sin reentrenar)")
        _badge_experiment()
        st.caption(
            "Permite verificar la transformación matemática de un dígito $28 \\times 28$ a través de kernels $3 \\times 3$ "
            "como se formula en las Celdas 10 a 13, sin necesidad de cargar TensorFlow ni reentrenar 30 épocas."
        )

        c_sel1, c_sel2 = st.columns(2)
        with c_sel1:
            pattern_name = st.selectbox(
                "Seleccione patrón de entrada de prueba (28×28 normalizado en [0, 1]):",
                options=[
                    "Dígito sintético '7' (trazos horizontales y diagonales)",
                    "Dígito sintético '0' (contorno cerrado)",
                    "Dígito sintético '4' (trazos verticales y horizontales)",
                ],
                key="sp_cnn_pattern_sel",
            )
        with c_sel2:
            filter_type = st.selectbox(
                "Seleccione operador convolucional 3×3 a inspeccionar:",
                options=[
                    "Detector de bordes verticales (Sobel X)",
                    "Detector de bordes horizontales (Sobel Y)",
                    "Realce de contornos / Laplaciano",
                    "Detector diagonal principal",
                ],
                key="sp_cnn_filter_sel",
            )

        # Generar imagen sintética 28x28 en [0, 1]
        img_28 = np.zeros((28, 28), dtype=np.float32)
        if "'7'" in pattern_name:
            img_28[5:8, 6:22] = 1.0
            for r_i, r in enumerate(range(7, 23)):
                c = max(7, 20 - int(r_i * 0.7))
                img_28[r, c : c + 3] = 1.0
        elif "'0'" in pattern_name:
            yy, xx = np.ogrid[:28, :28]
            dist = np.sqrt(((yy - 13.5) / 9.0) ** 2 + ((xx - 13.5) / 6.5) ** 2)
            img_28[(dist >= 0.72) & (dist <= 1.08)] = 1.0
        else:
            img_28[5:16, 7:10] = 1.0
            img_28[14:17, 7:22] = 1.0
            img_28[5:23, 17:20] = 1.0

        kernels_dict = {
            "Detector de bordes verticales (Sobel X)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
            "Detector de bordes horizontales (Sobel Y)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
            "Realce de contornos / Laplaciano": np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32),
            "Detector diagonal principal": np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32),
        }
        k_mat = kernels_dict[filter_type]

        # Convolución 2D padding='same' + ReLU + MaxPooling(2,2) en NumPy puro
        padded = np.pad(img_28, 1, mode="constant")
        conv_raw = np.zeros((28, 28), dtype=np.float32)
        for i in range(28):
            for j in range(28):
                conv_raw[i, j] = float(np.sum(padded[i : i + 3, j : j + 3] * k_mat))
        fmap_relu = np.maximum(0.0, conv_raw)
        pooled_14 = fmap_relu.reshape(14, 2, 14, 2).max(axis=(1, 3))

        fig, axes = plt.subplots(1, 4, figsize=(12, 3.1))
        axes[0].imshow(img_28, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0].set_title("Entrada (28×28×1)", fontsize=9.5)
        axes[0].axis("off")

        im_k = axes[1].imshow(k_mat, cmap="gray")
        axes[1].set_title("Kernel 3×3", fontsize=9.5)
        axes[1].set_xticks([0, 1, 2])
        axes[1].set_yticks([0, 1, 2])
        for r in range(3):
            for c in range(3):
                axes[1].text(c, r, f"{k_mat[r, c]:.1f}", ha="center", va="center", color="red", fontsize=8.5)
        fig.colorbar(im_k, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(fmap_relu, cmap="viridis")
        axes[2].set_title("Convolucion_1 + ReLU (28×28)", fontsize=9.5)
        axes[2].axis("off")

        axes[3].imshow(pooled_14, cmap="viridis")
        axes[3].set_title("Pooling_1 Max 2×2 (14×14)", fontsize=9.5)
        axes[3].axis("off")

        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with st.container(border=True):
        st.markdown("#### Modelo CNN Preentrenado, Filtros Reales y Feature Maps (`task_MNIST`)")
        _badge_complementary()
        cnn_metrics = get_cnn_training_metrics()
        st.markdown(
            f"""
            **Resultado complementario de `task_MNIST` (`mnist_cnn.keras`)**:
            Aunque las Celdas 6 a 13 de `scratchpad_General.ipynb` fueron guardadas sin salidas de ejecución en el archivo `.ipynb`, el entrenamiento de `{cnn_metrics.get('epochs', 30)}` épocas (`batch_size={cnn_metrics.get('batch_size', 32)}`, `validation_split={cnn_metrics.get('validation_split', 0.2)}`) de esta misma arquitectura (`{cnn_metrics.get('total_params', 50186):,}` parámetros) se ejecutó y persistió en `task_MNIST` (`cnn_training_metrics.json`), obteniendo sobre dígitos individuales de MNIST:
            - **Exactitud en entrenamiento (`final_train_accuracy`)**: `{cnn_metrics.get('final_train_accuracy', 0.9997) * 100:.2f}%` (pérdida: `{cnn_metrics.get('final_train_loss', 0.0010):.4f}`)
            - **Exactitud en validación (`final_val_accuracy`)**: `{cnn_metrics.get('final_val_accuracy', 0.9891) * 100:.2f}%` (pérdida: `{cnn_metrics.get('final_val_loss', 0.0780):.4f}`)
            - **Exactitud en prueba (`test_accuracy`)**: `{cnn_metrics.get('test_accuracy', 0.9905) * 100:.2f}%` (pérdida: `{cnn_metrics.get('test_loss', 0.0627):.4f}`)
            """
        )

        st.divider()
        st.markdown("##### Inspección Bajo Demanda de los Kernels Reales (`WC1`) y Mapas de Activación de `mnist_cnn.keras`")
        st.caption(
            "Al pulsar el botón, se carga en caché compartida `mnist_cnn.keras` desde `assets/mnist/models/` "
            "para ejecutar las Celdas 10 a 13 sobre una muestra manuscrita real."
        )
        samples_cnn = ensure_samples_available()
        def_cnn_s = "single_digit_7.png" if "single_digit_7.png" in samples_cnn else list(samples_cnn.keys())[0]
        sc1, sc2, sc3 = st.columns([1.3, 1, 1])
        with sc1:
            sp_cnn_sample = st.selectbox(
                "Muestra manuscrita:",
                options=list(samples_cnn.keys()),
                index=list(samples_cnn.keys()).index(def_cnn_s),
                key="sp_cnn_comp_sample_sel",
            )
        with sc2:
            sp_cnn_f_idx = st.slider(
                "Índice de filtro WC1 (Celda 10, original=2):",
                min_value=0,
                max_value=31,
                value=2,
                key="sp_cnn_comp_filter_idx",
            )
        with sc3:
            st.write("")
            run_sp_cnn = st.button(
                "Inspeccionar mnist_cnn.keras",
                type="primary",
                width="stretch",
                key="sp_btn_comp_cnn",
            )

        if run_sp_cnn and sp_cnn_sample:
            try:
                cnn_model = get_cached_cnn_model()
                pil_img = Image.open(samples_cnn[sp_cnn_sample])
                st.session_state["sp_comp_cnn_res"] = predict_number_from_image_cnn(pil_img, cnn_model=cnn_model)
                st.session_state["sp_comp_cnn_active"] = True
            except (ImageProcessingError, SegmentationError) as err:
                st.session_state["sp_comp_cnn_res"] = None
                st.warning(f"Error controlado en `{sp_cnn_sample}`: {err}")

        if st.session_state.get("sp_comp_cnn_active") and st.session_state.get("sp_comp_cnn_res") is not None:
            cnn_model = get_cached_cnn_model()
            cnn_res = st.session_state["sp_comp_cnn_res"]
            dp0 = cnn_res.digit_predictions[0]
            norm_28 = dp0.segmented_digit.mnist_28x28.astype("float32") / 255.0
            tensor_in = norm_28[np.newaxis, ..., np.newaxis]

            kernels_w = cnn_model.get_layer("Convolucion_1").get_weights()[0]
            fig_k, k_mat = render_cnn_filter_figure(kernels_w, sp_cnn_f_idx)
            fig_in, fig_maps, fm_shape = render_cnn_feature_maps_figures(cnn_model, tensor_in, "Convolucion_1")

            k_c1, k_c2, k_c3 = st.columns([1, 1, 1.3])
            with k_c1:
                st.pyplot(fig_k, width="stretch")
                plt.close(fig_k)
            with k_c2:
                st.pyplot(fig_in, width="stretch")
                plt.close(fig_in)
                st.metric("Predicción CNN (1er dígito)", f"{dp0.predicted_digit}", delta=f"Confianza: {dp0.confidence * 100:.2f}%")
            with k_c3:
                st.write(f"Matriz 3×3 `WC1[:, :, 0, {sp_cnn_f_idx}]` (shape total `{kernels_w.shape}`):")
                st.dataframe(k_mat, width="stretch")

            st.caption(f"Primeros 16 mapas de activación de `Convolucion_1` (Celda 13, shape `{fm_shape}`):")
            st.pyplot(fig_maps, width="stretch")
            plt.close(fig_maps)


# =============================================================================
# SUBSECCIÓN 3: REGRESIÓN LINEAL (CELDAS 14 A 18)
# =============================================================================

def _render_regression_section(section: ScratchpadSectionData) -> None:
    st.markdown("### 3. Regresión Lineal con Red Neuronal (Celdas 14 a 18)")
    st.markdown(
        "**Descripción y objetivo**: Estimar los parámetros de una relación lineal continua "
        "$y = mx + b$ en el dominio $x \\in [-10, 10)$ con paso `0.01` (`2,000` puntos) utilizando "
        "una única neurona densa sin función de activación no lineal (`Input(1) → Dense(1)`), "
        "dividiendo los datos en `80%` entrenamiento (`1,600` muestras) y `20%` prueba (`400` muestras)."
    )

    with st.container(border=True):
        st.markdown("#### Fundamento Matemático *(Explicación académica coherente con el código)*")
        st.markdown(
            "Una capa `Dense(1)` con activación lineal aplica la transformación afín $\\hat{y} = w x + \\hat{b}$, "
            "donde el peso $w \\in \\mathbb{R}$ corresponde a la pendiente $m$ y el sesgo $\\hat{b} \\in \\mathbb{R}$ "
            "al intercepto $b$. El optimizador **Adam** minimiza el Error Cuadrático Medio ($\\text{MSE}$) y "
            "monitorea el Error Absoluto Medio ($\\text{MAE}$):"
        )
        st.latex(
            r"""
            \hat{y}_i = w \, x_i + \hat{b}, \qquad
            \text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2, \qquad
            \text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|
            """
        )

    col_arch, col_params = st.columns([1.2, 1])
    with col_arch:
        st.markdown("#### Arquitectura Neuronal Original (Celda 16)")
        reg_df = pd.DataFrame(
            [
                {"Capa": "InputLayer", "Configuración": "shape=(1,)", "Salida": "(None, 1)", "Parámetros": "0"},
                {"Capa": "Dense", "Configuración": "1 unidad, activación lineal", "Salida": "(None, 1)", "Parámetros": "2 (w y b)"},
            ]
        )
        st.dataframe(reg_df, width="stretch", hide_index=True)

    with col_params:
        st.markdown("#### Parámetros Originales (Celdas 15 a 17)")
        st.markdown(
            """
            - **Dominio $x$**: `np.arange(-10, 10, 0.01).reshape(-1, 1)` (`2,000` muestras)
            - **Pendiente original ($m$)**: `3`
            - **Intercepto original ($b$)**: `1`
            - **Partición**: `train_test_split(test_size=0.20, random_state=42)`
            - **Épocas (`epochs`)**: `100`
            - **Tamaño de lote (`batch_size`)**: `32`
            """
        )

    _render_notebook_cells_expander(section)

    st.markdown("#### Estado de Resultados en `scratchpad_General.ipynb`")
    _badge_original()
    st.info(
        "**Registro de auditoría del notebook original**:\n\n"
        "Las **Celdas 15 a 18** de `scratchpad_General.ipynb` contienen la formulación original "
        "(`m = 3`, `b = 1`, `epochs = 100`, `batch_size = 32`), pero fueron guardadas en el archivo `.ipynb` "
        "con `outputs: []`. Puede ejecutar la configuración original o personalizar los parámetros en el "
        "**Laboratorio Interactivo** inferior."
    )

    # Laboratorio Interactivo de Regresión Lineal
    with st.container(border=True):
        st.markdown("#### Laboratorio Interactivo — Regresión Lineal (Bajo demanda)")
        _badge_experiment()
        st.caption(
            "Los controles inician con los valores predeterminados exactos del notebook (`m=3.0`, `b=1.0`, "
            "`epochs=100`, `batch_size=32`). El entrenamiento solo se ejecuta al pulsar el botón."
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            m_val = st.number_input("Pendiente objetivo (m):", min_value=-20.0, max_value=20.0, value=3.0, step=0.5, key="sp_reg_m")
        with c2:
            b_val = st.number_input("Intercepto objetivo (b):", min_value=-20.0, max_value=20.0, value=1.0, step=0.5, key="sp_reg_b")
        with c3:
            epochs_val = st.slider("Épocas (epochs):", min_value=10, max_value=300, value=100, step=10, key="sp_reg_epochs")
        with c4:
            batch_val = st.selectbox("Tamaño de lote (batch_size):", options=[16, 32, 64, 128], index=1, key="sp_reg_batch")

        run_reg = st.button("Ejecutar experimento de Regresión Lineal", type="primary", key="sp_btn_run_reg")

        if run_reg:
            prog_bar = st.progress(0.0, text="Inicializando entrenamiento de regresión lineal...")

            def _update_reg_prog(ep: int, total_ep: int, loss_v: float) -> None:
                prog_bar.progress(
                    min(1.0, ep / float(total_ep)),
                    text=f"Entrenando época {ep}/{total_ep} — MSE: {loss_v:.6f}",
                )

            res = run_linear_regression_experiment(
                m=float(m_val),
                b=float(b_val),
                epochs=int(epochs_val),
                batch_size=int(batch_val),
                progress_callback=_update_reg_prog,
            )
            prog_bar.empty()
            st.session_state["scratchpad_reg_result"] = res

        reg_res: LinearRegressionResult | None = st.session_state.get("scratchpad_reg_result")
        if reg_res is not None:
            st.success(
                f"Experimento finalizado en `{reg_res.elapsed_sec:.2f} s` "
                f"(`{reg_res.n_train}` train / `{reg_res.n_test}` test)."
            )
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric("Peso aprendido (w ≈ m)", f"{reg_res.m_learned:.5f}", delta=f"Objetivo m = {reg_res.m_true:.2f}")
            with m_col2:
                st.metric("Sesgo aprendido (b̂ ≈ b)", f"{reg_res.b_learned:.5f}", delta=f"Objetivo b = {reg_res.b_true:.2f}")
            with m_col3:
                st.metric("MSE en Prueba (Test)", f"{reg_res.test_mse:.6e}")
            with m_col4:
                st.metric("MAE en Prueba (Test)", f"{reg_res.test_mae:.6e}")

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
            axes[0].plot(reg_res.x_test_sorted, reg_res.y_test_sorted, label=f"Datos reales (y = {reg_res.m_true}x + {reg_res.b_true})", linewidth=2.2)
            axes[0].plot(reg_res.x_test_sorted, reg_res.y_pred_sorted, "--", label=f"Predicción Dense(1) (ŷ = {reg_res.m_learned:.3f}x + {reg_res.b_learned:.3f})", linewidth=2.0)
            axes[0].set_title("Conjunto de Prueba: Real vs. Predicción (Celda 18)")
            axes[0].set_xlabel("x")
            axes[0].set_ylabel("y")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()

            axes[1].plot(range(1, len(reg_res.loss_history) + 1), reg_res.loss_history, color="tab:red", label="MSE (Entrenamiento)")
            axes[1].plot(range(1, len(reg_res.mae_history) + 1), reg_res.mae_history, color="tab:orange", label="MAE (Entrenamiento)")
            axes[1].set_yscale("log")
            axes[1].set_title("Curva de convergencia (escala logarítmica)")
            axes[1].set_xlabel("Época")
            axes[1].set_ylabel("Error")
            axes[1].grid(True, alpha=0.3)
            axes[1].legend()

            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)


# =============================================================================
# SUBSECCIÓN 4: EJEMPLO DE COSENO (CELDAS 19 A 24)
# =============================================================================

def _render_cosine_section(section: ScratchpadSectionData) -> None:
    st.markdown("### 4. Aproximación No Lineal de una Función Coseno (Celdas 19 a 24)")
    st.markdown(
        "**Descripción y objetivo**: Aproximar una señal periódica no lineal $y = \\cos(2\\pi f x)$ "
        "con frecuencia $f = 2\\text{ Hz}$ y frecuencia de muestreo $f_s = 1000\\text{ Hz}$ en el intervalo "
        "$x \\in [-2, 2)\\text{ s}$ (`4,000` muestras, `8` ciclos completos) empleando una red neuronal "
        "profunda con tres capas ocultas `Dense(64, activation='relu')`."
    )

    with st.container(border=True):
        st.markdown("#### Fundamento Matemático *(Explicación académica coherente con el código)*")
        st.markdown(
            "A diferencia del caso lineal, una única neurona no puede aproximar una función oscilatoria. "
            "Por el **Teorema de Aproximación Universal**, una composición de capas densas con activaciones "
            "no lineales $\\text{ReLU}(z) = \\max(0, z)$ genera una función continua lineal a trozos capaz de "
            "ajustar la onda cosenoidal en un intervalo acotado:"
        )
        st.latex(
            r"""
            y(x) = \cos(2\pi f x), \qquad
            \hat{y}(x) = \mathbf{W}_4 \, \text{ReLU}\!\left(\mathbf{W}_3 \, \text{ReLU}\!\left(\mathbf{W}_2 \, \text{ReLU}(\mathbf{W}_1 x + \mathbf{b}_1) + \mathbf{b}_2\right) + \mathbf{b}_3\right) + b_4
            """
        )

    col_arch, col_params = st.columns([1.3, 1])
    with col_arch:
        st.markdown("#### Arquitectura Neuronal Original (Celda 22)")
        cos_df = pd.DataFrame(
            [
                {"Capa": "InputLayer", "Configuración": "shape=(1,)", "Salida": "(None, 1)", "Parámetros": "0"},
                {"Capa": "Dense (d1)", "Configuración": "64 unidades, ReLU", "Salida": "(None, 64)", "Parámetros": "128"},
                {"Capa": "Dense (d2)", "Configuración": "64 unidades, ReLU", "Salida": "(None, 64)", "Parámetros": "4,160"},
                {"Capa": "Dense (d3)", "Configuración": "64 unidades, ReLU", "Salida": "(None, 64)", "Parámetros": "4,160"},
                {"Capa": "Dense (output)", "Configuración": "1 unidad, lineal", "Salida": "(None, 1)", "Parámetros": "65"},
                {"Capa": "Total", "Configuración": "Functional API", "Salida": "Escalar continuo", "Parámetros": "8,513"},
            ]
        )
        st.dataframe(cos_df, width="stretch", hide_index=True)

    with col_params:
        st.markdown("#### Parámetros Originales (Celdas 20 a 23)")
        st.markdown(
            """
            - **Frecuencia de señal ($f$)**: `2 Hz`
            - **Frecuencia de muestreo ($f_s$)**: `1000 Hz`
            - **Dominio temporal ($x$)**: `[-2, 2) s` (`4,000` muestras)
            - **Partición**: `80%` train (`3,200`) / `20%` test (`800`), `random_state=42`
            - **Épocas (`epochs`)**: `300`
            - **Tamaño de lote (`batch_size`)**: `32`
            """
        )

    _render_notebook_cells_expander(section)

    st.markdown("#### Estado de Resultados en `scratchpad_General.ipynb`")
    _badge_original()
    st.info(
        "**Registro de auditoría del notebook original**:\n\n"
        "Las **Celdas 20 a 24** definen la señal coseno, la gráfica de partición ordenada por índices "
        "(`np.argsort`) y el entrenamiento de `300` épocas, pero fueron guardadas en el archivo `.ipynb` "
        "sin salidas adjuntas (`outputs: []`). Puede ejecutar la simulación en el **Laboratorio Interactivo** inferior."
    )

    with st.container(border=True):
        st.markdown("#### Laboratorio Interactivo — Aproximación de Función Coseno (Bajo demanda)")
        _badge_experiment()
        st.caption(
            "Los valores predeterminados corresponden exactamente al notebook original (`f=2.0 Hz`, `fs=1000 Hz`, "
            "`epochs=300`, `batch_size=32`). Para pruebas rápidas en CPU puede reducir el número de épocas."
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            freq_val = st.slider("Frecuencia f (Hz):", min_value=0.5, max_value=4.0, value=2.0, step=0.5, key="sp_cos_freq")
        with c2:
            epochs_cos = st.slider("Épocas (epochs):", min_value=20, max_value=400, value=300, step=20, key="sp_cos_epochs")
        with c3:
            batch_cos = st.selectbox("Tamaño de lote (batch_size):", options=[16, 32, 64, 128], index=1, key="sp_cos_batch")
        with c4:
            units_cos = st.selectbox("Neuronas por capa oculta:", options=[32, 64, 128], index=1, key="sp_cos_units")

        if epochs_cos >= 250:
            st.caption("ℹ️ Nota de rendimiento en CPU: 300 épocas sobre 3,200 muestras tardan aproximadamente 10–18 segundos.")

        run_cos = st.button("Ejecutar experimento de Función Coseno", type="primary", key="sp_btn_run_cos")

        if run_cos:
            prog_bar = st.progress(0.0, text="Entrenando red neuronal para aproximar la señal coseno...")

            def _update_cos_prog(ep: int, total_ep: int, loss_v: float) -> None:
                prog_bar.progress(
                    min(1.0, ep / float(total_ep)),
                    text=f"Época {ep}/{total_ep} — MSE Train: {loss_v:.6f}",
                )

            cos_res = run_cosine_experiment(
                freq_hz=float(freq_val),
                fs_hz=1000,
                epochs=int(epochs_cos),
                batch_size=int(batch_cos),
                hidden_units=int(units_cos),
                progress_callback=_update_cos_prog,
            )
            prog_bar.empty()
            st.session_state["scratchpad_cos_result"] = cos_res

        cos_saved: CosineExperimentResult | None = st.session_state.get("scratchpad_cos_result")
        if cos_saved is not None:
            st.success(
                f"Experimento completado en `{cos_saved.elapsed_sec:.2f} s` "
                f"(`{cos_saved.total_params:,}` parámetros, `{cos_saved.epochs}` épocas)."
            )
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.metric("MSE Entrenamiento", f"{cos_saved.final_train_mse:.6f}")
            with mc2:
                st.metric("MAE Entrenamiento", f"{cos_saved.final_train_mae:.6f}")
            with mc3:
                st.metric("MSE Prueba (Test 20%)", f"{cos_saved.test_mse:.6f}")
            with mc4:
                st.metric("MAE Prueba (Test 20%)", f"{cos_saved.test_mae:.6f}")

            fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
            axes[0].scatter(cos_saved.x_test_sorted, cos_saved.y_test_sorted, s=10, alpha=0.5, color="tab:blue", label="Señal real y_test")
            axes[0].scatter(cos_saved.x_test_sorted, cos_saved.y_pred_sorted, s=10, alpha=0.65, color="tab:orange", label="Predicción neuronal")
            axes[0].set_title(f"Aproximación en Conjunto de Prueba (f = {cos_saved.freq_hz} Hz — Celda 24)")
            axes[0].set_xlabel("Tiempo (s)")
            axes[0].set_ylabel("Amplitud")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()

            axes[1].plot(range(1, len(cos_saved.loss_history) + 1), cos_saved.loss_history, color="tab:green", label="MSE Train")
            axes[1].plot(range(1, len(cos_saved.mae_history) + 1), cos_saved.mae_history, color="tab:purple", label="MAE Train")
            axes[1].set_title("Evolución del Error durante el Entrenamiento")
            axes[1].set_xlabel("Época")
            axes[1].set_ylabel("Error")
            axes[1].grid(True, alpha=0.3)
            axes[1].legend()

            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)


# =============================================================================
# SUBSECCIÓN 5: PREDICCIÓN DE SERIES TEMPORALES (CELDAS 25 A 32)
# =============================================================================

def _render_time_series_section(section: ScratchpadSectionData) -> None:
    st.markdown("### 5. Predicción de Series Temporales: DNN vs. SimpleRNN vs. LSTM vs. GRU (Celdas 25 a 32)")
    st.markdown(
        "**Descripción y objetivo**: Formular la predicción de series temporales mediante ventanas "
        "deslizantes de longitud $w = 1000$ muestras de entrada para pronosticar un horizonte de "
        "$p = 200$ muestras futuras, comparando cuatro arquitecturas (**DNN**, **SimpleRNN**, **LSTM** y **GRU**) "
        "a lo largo de **cuatro experimentos evolutivos** registrados en las Celdas 26 a 32."
    )

    with st.container(border=True):
        st.markdown("#### Fundamento Matemático *(Explicación académica coherente con el código)*")
        st.markdown(
            "Dada una serie temporal discreta $\\{y_t\\}_{t=0}^{N-1}$, cada muestra supervisada en el instante "
            "$i$ toma una ventana histórica $\\mathbf{x}_i \\in \\mathbb{R}^{w}$ y predice el bloque futuro "
            "$\\mathbf{y}_i \\in \\mathbb{R}^{p}$:"
        )
        st.latex(
            r"""
            \mathbf{x}_i = \left[y_i, \, y_{i+1}, \, \dots, \, y_{i+w-1}\right]^\top \in \mathbb{R}^{1000},
            \qquad
            \mathbf{y}_i = \left[y_{i+w}, \, y_{i+w+1}, \, \dots, \, y_{i+w+p-1}\right]^\top \in \mathbb{R}^{200}
            """
        )
        st.markdown(
            "En la **predicción autorregresiva** a $K = 10$ pasos (horizonte total $H = K \\cdot p = 2000$ muestras), "
            "la ventana se actualiza iterativamente descartando las $p$ muestras más antiguas e incorporando "
            "el bloque recién predicho $\\hat{\\mathbf{y}}^{(k)}$:"
        )
        st.latex(
            r"""
            \hat{\mathbf{y}}^{(k)} = f_{\theta}\!\left(\mathbf{v}^{(k)}\right), \qquad
            \mathbf{v}^{(k+1)} = \text{concat}\!\left(\mathbf{v}^{(k)}_{p:w}, \; \hat{\mathbf{y}}^{(k)}\right), \quad k = 1, \dots, 10
            """
        )

    # Tabla comparativa de los 4 experimentos originales (Celdas 26-32)
    st.markdown("#### Comparación Metodológica de los 4 Experimentos Originales (Celdas 26 a 32)")
    _badge_original()

    exp_summary_df = pd.DataFrame(
        [
            {
                "Experimento": "Exp. 1 (Celdas 26–29)",
                "Señal y Tamaño": "Coseno puro (f=2 Hz, fs=10 kHz, N=40,000)",
                "Partición y Ventanas": "194 ventanas (w=1000, p=200), val_split=0.2",
                "Unidades / Épocas": "DNN: 64 | RNN/LSTM/GRU: 32 | 20 épocas (batch 16)",
                "Mejor Resultado Almacenado": "DNN (MSE val = 0.002367)",
            },
            {
                "Experimento": "Exp. 2 (Celda 30)",
                "Señal y Tamaño": "Coseno puro (N=40,000)",
                "Partición y Ventanas": "División cronológica 80/20 (Train: 124, Val: 31)",
                "Unidades / Épocas": "DNN: 64 | Recurrentes: 32 | 150 ép. + EarlyStopping",
                "Mejor Resultado Almacenado": "DNN (Mejor MSE val = 0.000307)",
            },
            {
                "Experimento": "Exp. 3 (Celda 31)",
                "Señal y Tamaño": "Sensor ambiental (tendencia + 2 ciclos + ruido, N=16,000)",
                "Partición y Ventanas": "75% train / 25% test, Z-score, paso=100 (Train: 88, Val: 21)",
                "Unidades / Épocas": "DNN: 64 | Recurrentes: 32 | 60 ép. + Eval. Autorregresiva (2000 m.)",
                "Mejor Resultado Almacenado": "DNN (MSE val = 0.008491 | MSE autorreg. = 0.005539)",
            },
            {
                "Experimento": "Exp. 4 (Celda 32)",
                "Señal y Tamaño": "Sensor ambiental ampliado (N=40,000)",
                "Partición y Ventanas": "70% train / 15% val / 15% test, paso=50 (537 / 97 / 97)",
                "Unidades / Épocas": "64 unidades en todos | 100 ép. (batch 32) + EarlyStopping",
                "Mejor Resultado Almacenado": "DNN (Mejor MSE val = 0.004501)",
            },
        ]
    )
    st.dataframe(exp_summary_df, width="stretch", hide_index=True)

    # Pestañas internas para consultar los resultados y gráficas originales de cada uno de los 4 experimentos
    st.markdown("#### Explorador Detallado de los 4 Experimentos Almacenados en `scratchpad_General.ipynb`")
    exp_tabs = st.tabs([
        "Exp. 1: Coseno Base (Celdas 26–29)",
        "Exp. 2: Coseno Cronológico + Callbacks (Celda 30)",
        "Exp. 3: Sensor Sintético + Autorregresión (Celda 31)",
        "Exp. 4: Sensor 40k Muestras y 64 Unidades (Celda 32)",
    ])

    cell_by_idx = {c.index: c for c in section.cells}

    # --- Pestaña Exp 1 (Celdas 26-29) ---
    with exp_tabs[0]:
        _badge_original()
        st.markdown(
            "**Metodología (Celdas 26–29)**: Generación de $40,000$ muestras de $y = \\cos(2\\pi \\cdot 2 t)$ "
            "con $f_s = 10,000\\text{ Hz}$. Se construyen `194` ventanas de entrada $(194, 1000)$ y salida $(194, 200)$ "
            "y se entrenan los cuatro modelos durante `20` épocas con `batch_size=16` y `validation_split=0.2`."
        )
        e1_c1, e1_c2 = st.columns(2)
        with e1_c1:
            if cell_by_idx[26].png_images:
                st.image(
                    cell_by_idx[26].png_images[0],
                    caption="Gráfica original Celda 26: Señal coseno y primera ventana (1000 entrada + 200 salida)",
                    width="stretch",
                )
            st.markdown("**Métricas originales almacenadas (Celda 29):**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Modelo": "DNN", "Unidades": 64, "Épocas": 20, "MSE Final Validación": 0.002367},
                        {"Modelo": "RNN (SimpleRNN)", "Unidades": 32, "Épocas": 20, "MSE Final Validación": 0.012333},
                        {"Modelo": "LSTM", "Unidades": 32, "Épocas": 20, "MSE Final Validación": 0.012573},
                        {"Modelo": "GRU", "Unidades": 32, "Épocas": 20, "MSE Final Validación": 0.012691},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        with e1_c2:
            if cell_by_idx[29].png_images:
                st.image(
                    cell_by_idx[29].png_images[0],
                    caption="Gráfica original Celda 29: Comparación de MSE en Validación (DNN vs RNN vs LSTM vs GRU)",
                    width="stretch",
                )
            with st.expander("Ver salida de consola original (Celdas 27–29)"):
                st.code(
                    f"Celda 27: {''.join(cell_by_idx[27].text_outputs)}\n"
                    f"Celda 28:\n{''.join(cell_by_idx[28].text_outputs)}\n"
                    f"Celda 29:\n{''.join(cell_by_idx[29].text_outputs)}",
                    language="text",
                )

    # --- Pestaña Exp 2 (Celda 30) ---
    with exp_tabs[1]:
        _badge_original()
        st.markdown(
            "**Metodología (Celda 30)**: Separación estrictamente cronológica `80%` entrenamiento / `20%` prueba "
            "antes de crear ventanas (`Train: (124, 1000)`, `Validación: (31, 1000)`), desactivando el barajado "
            "(`shuffle=False`) e incorporando `EarlyStopping(patience=15)` y `ReduceLROnPlateau(patience=6)` hasta `150` épocas."
        )
        e2_c1, e2_c2 = st.columns([1.1, 1.3])
        with e2_c1:
            st.markdown("**Métricas originales almacenadas (Celda 30):**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Modelo": "DNN", "Épocas Ejecutadas": 150, "Mejor MSE Validación": 0.000307},
                        {"Modelo": "LSTM", "Épocas Ejecutadas": 150, "Mejor MSE Validación": 0.012159},
                        {"Modelo": "GRU", "Épocas Ejecutadas": 150, "Mejor MSE Validación": 0.012885},
                        {"Modelo": "RNN (SimpleRNN)", "Épocas Ejecutadas": 63, "Mejor MSE Validación": 0.013388},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            with st.expander("Ver salida de consola original (Celda 30)"):
                st.code("".join(cell_by_idx[30].text_outputs), language="text")
        with e2_c2:
            if cell_by_idx[30].png_images:
                st.image(
                    cell_by_idx[30].png_images[0],
                    caption="Gráfica original Celda 30: Comparación de MSE de validación (150 épocas máx.)",
                    width="stretch",
                )

    # --- Pestaña Exp 3 (Celda 31) ---
    with exp_tabs[2]:
        _badge_original()
        st.markdown(
            "**Metodología (Celda 31)**: Simulación realista de un sensor ambiental ($N = 16,000$) con "
            "tendencia lineal ($0.000025t$), ciclo lento (periodo $2400$), ciclo rápido (periodo $450$) y "
            "ruido gaussiano ($\\sigma = 0.025$). Normalización Z-score calculada exclusivamente sobre el "
            "conjunto de entrenamiento (`75%`), evaluación de **predicción directa** ($200$ muestras) y "
            "**predicción autorregresiva** ($10$ pasos $= 2000$ muestras futuras sobre datos no vistos)."
        )
        e3_c1, e3_c2 = st.columns(2)
        with e3_c1:
            st.markdown("**Tabla de resultados originales almacenados (Celda 31):**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Modelo": "DNN", "Épocas": 60, "Mejor MSE Validación (norm.)": 0.008491, "MSE Autorregresivo (2000 muestras)": 0.005539},
                        {"Modelo": "GRU", "Épocas": 60, "Mejor MSE Validación (norm.)": 0.188289, "MSE Autorregresivo (2000 muestras)": 0.210247},
                        {"Modelo": "LSTM", "Épocas": 53, "Mejor MSE Validación (norm.)": 0.193180, "MSE Autorregresivo (2000 muestras)": 0.211682},
                        {"Modelo": "RNN", "Épocas": 33, "Mejor MSE Validación (norm.)": 0.186838, "MSE Autorregresivo (2000 muestras)": 0.269231},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            st.success("Mejor modelo original en predicción autorregresiva (Celda 31): **DNN** (`MSE = 0.005539`).")
            with st.expander("Ver salida de consola original completa (Celda 31)"):
                st.code("\n".join(cell_by_idx[31].text_outputs), language="text")

        with e3_c2:
            if len(cell_by_idx[31].png_images) >= 2:
                st.image(
                    cell_by_idx[31].png_images[0],
                    caption="Gráfica original 1 (Celda 31): Serie temporal sintética (Entrenamiento vs. Prueba)",
                    width="stretch",
                )
                st.image(
                    cell_by_idx[31].png_images[1],
                    caption="Gráfica original 2 (Celda 31): Comparación de MSE en validación",
                    width="stretch",
                )

        if len(cell_by_idx[31].png_images) >= 3:
            st.image(
                cell_by_idx[31].png_images[2],
                caption="Gráfica original 3 (Celda 31): Predicción directa (200 muestras) vs. Predicción autorregresiva (2000 muestras)",
                width="stretch",
            )

    # --- Pestaña Exp 4 (Celda 32) ---
    with exp_tabs[3]:
        _badge_original()
        st.markdown(
            "**Metodología (Celda 32)**: Ampliación a $N = 40,000$ muestras con triple partición cronológica "
            "(`70%` entrenamiento $= 28,000$, `15%` validación $= 6,000$, `15%` prueba $= 6,000$), paso entre "
            "ventanas de `50` muestras (`537` ventanas train, `97` val, `97` test) y homologación a **`64` unidades** "
            "ocultas en las cuatro arquitecturas hasta `100` épocas."
        )
        e4_c1, e4_c2 = st.columns([1.15, 1.35])
        with e4_c1:
            st.markdown("**Parámetros y métricas de validación almacenados en Celda 32:**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Modelo": "DNN", "Parámetros": "77,064", "Épocas Ejecutadas": 100, "Mejor MSE Validación": 0.004501},
                        {"Modelo": "LSTM", "Parámetros": "29,896", "Épocas Ejecutadas": 100, "Mejor MSE Validación": 0.106922},
                        {"Modelo": "RNN (SimpleRNN)", "Parámetros": "17,224", "Épocas Ejecutadas": 41, "Mejor MSE Validación": 0.160490},
                        {"Modelo": "GRU", "Parámetros": "25,864", "Épocas Ejecutadas": 81, "Mejor MSE Validación": 0.165826},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            st.warning(
                "**Nota de integridad científica sobre la Celda 32**:\n\n"
                "En el archivo `scratchpad_General.ipynb`, la Celda 32 completó el entrenamiento de los 4 modelos "
                "y almacenó las gráficas de la serie temporal y de las curvas de pérdida en escala logarítmica, "
                "pero el guardado del notebook finalizó antes de que se imprimiera la tabla final de evaluación en prueba (secciones 11–14 del script)."
            )
            with st.expander("Ver salida de consola original (Celda 32)"):
                st.code("\n".join(cell_by_idx[32].text_outputs), language="text")

        with e4_c2:
            if len(cell_by_idx[32].png_images) >= 1:
                st.image(
                    cell_by_idx[32].png_images[0],
                    caption="Gráfica original 1 (Celda 32): División cronológica Entrenamiento / Validación / Prueba (40,000 muestras)",
                    width="stretch",
                )
            if len(cell_by_idx[32].png_images) >= 2:
                st.image(
                    cell_by_idx[32].png_images[1],
                    caption="Gráfica original 2 (Celda 32): Error de entrenamiento y validación en escala logarítmica",
                    width="stretch",
                )

    _render_notebook_cells_expander(section)

    # Interpretación técnica global de series temporales
    with st.container(border=True):
        st.markdown("#### Interpretación Técnica de los Resultados de Series Temporales")
        st.markdown(
            """
            1. **Superioridad de la arquitectura DNN sobre arquitecturas recurrentes en ventanas largas ($w = 1000$)**:
               En los cuatro experimentos, la red densa (`DNN`) alcanza un error de validación y autorregresivo significativamente menor (`MSE ≈ 0.0055` en Exp. 3 frente a `> 0.21` en `GRU/LSTM/RNN`). Esto ocurre porque la `DNN` tiene acceso simultáneo directo a los `1000` instantes pasados en su primera capa densa, mientras que `SimpleRNN`, `LSTM` y `GRU` deben comprimir una secuencia de `1000` pasos de tiempo en un único vector de estado oculto final de dimensión `32` o `64` antes de proyectar las `200` salidas futuras, sufriendo un cuello de botella de información y desvanecimiento de gradiente a largo plazo.
            2. **Acumulación de error en predicción autorregresiva**:
               Al realimentar las $200$ muestras predichas durante $10$ pasos consecutivos ($2000$ muestras), cualquier desfase de amplitud o frecuencia en el primer paso se amplifica exponencialmente en los pasos siguientes.
            """
        )

    # Laboratorio Interactivo de Series de Tiempo (un experimento y una arquitectura a la vez)
    with st.container(border=True):
        st.markdown("#### Laboratorio Interactivo — Series Temporales (Selección por Experimento y Arquitectura)")
        _badge_experiment()
        st.caption(
            "Para proteger los recursos de la máquina virtual (7 GB RAM, CPU sin GPU), seleccione explícitamente "
            "**un experimento** y **una arquitectura** (`DNN`, `RNN`, `LSTM` o `GRU`) para entrenar bajo demanda."
        )

        ts_c1, ts_c2, ts_c3, ts_c4 = st.columns(4)
        with ts_c1:
            exp_choice = st.selectbox(
                "Configuración experimental:",
                options=[
                    "exp3_celda31",
                    "exp1_celda29",
                    "exp2_celda30",
                    "exp4_celda32",
                ],
                format_func=lambda k: {
                    "exp1_celda29": "Exp. 1 (Celda 29 — Coseno Base)",
                    "exp2_celda30": "Exp. 2 (Celda 30 — Coseno Cronológico)",
                    "exp3_celda31": "Exp. 3 (Celda 31 — Sensor + Autorregresión)",
                    "exp4_celda32": "Exp. 4 (Celda 32 — Sensor 40k, 64 u.)",
                }[k],
                index=0,
                key="sp_ts_exp_choice",
            )
        with ts_c2:
            arch_choice = st.selectbox(
                "Arquitectura neuronal (1 a la vez):",
                options=["DNN", "RNN", "LSTM", "GRU"],
                index=0,
                key="sp_ts_arch_choice",
            )
        with ts_c3:
            default_ep = {"exp1_celda29": 20, "exp2_celda30": 60, "exp3_celda31": 60, "exp4_celda32": 60}[exp_choice]
            epochs_ts = st.slider(
                "Épocas máximas:",
                min_value=5,
                max_value=150,
                value=default_ep,
                step=5,
                key="sp_ts_epochs",
            )
        with ts_c4:
            default_bs_idx = 0 if exp_choice in ("exp1_celda29", "exp3_celda31") else 1
            batch_ts = st.selectbox(
                "Tamaño de lote (batch_size):",
                options=[16, 32, 64],
                index=default_bs_idx,
                key="sp_ts_batch",
            )

        if arch_choice in ("RNN", "LSTM", "GRU") and epochs_ts > 15:
            st.warning(
                f"⚠️ **Aviso de costo computacional en CPU**: Las redes recurrentes (`{arch_choice}`) procesan "
                f"secuencias de `w = 1000` pasos temporales paso a paso. En CPU sin GPU, `{epochs_ts}` épocas "
                f"pueden tardar varios minutos. Para una verificación interactiva rápida con `{arch_choice}` se recomienda "
                "usar entre `5` y `15` épocas, o elegir la arquitectura `DNN` (que entrena en ~2–5 segundos)."
            )

        run_ts = st.button(
            f"Entrenar y evaluar {arch_choice} ({exp_choice})",
            type="primary",
            key="sp_btn_run_ts",
        )

        if run_ts:
            prog_bar = st.progress(0.0, text=f"Entrenando arquitectura {arch_choice} en {exp_choice}...")

            def _update_ts_prog(ep: int, total_ep: int, val_l: float) -> None:
                prog_bar.progress(
                    min(1.0, ep / float(total_ep)),
                    text=f"Entrenando {arch_choice}: época {ep}/{total_ep} — MSE Val: {val_l:.6f}",
                )

            ts_res = run_time_series_single_model_experiment(
                experiment_id=exp_choice,
                architecture=arch_choice,
                epochs=int(epochs_ts),
                batch_size=int(batch_ts),
                progress_callback=_update_ts_prog,
            )
            prog_bar.empty()
            st.session_state["scratchpad_ts_result"] = ts_res

        ts_saved: TimeSeriesExperimentResult | None = st.session_state.get("scratchpad_ts_result")
        if ts_saved is not None:
            st.success(
                f"Experimento `{ts_saved.experiment_id}` con **{ts_saved.architecture}** completado en "
                f"`{ts_saved.elapsed_sec:.2f} s` (`{ts_saved.total_params:,}` parámetros, "
                f"`{ts_saved.epochs_run}` épocas ejecutadas)."
            )
            tm1, tm2, tm3, tm4 = st.columns(4)
            with tm1:
                st.metric("Mejor MSE Validación", f"{ts_saved.best_val_mse:.6f}")
            with tm2:
                st.metric("MSE Predicción Directa (200 m.)", f"{ts_saved.direct_mse:.6f}")
            with tm3:
                st.metric(
                    "MSE Autorregresivo (2000 m.)",
                    f"{ts_saved.autoreg_mse:.6f}" if ts_saved.autoreg_mse is not None else "N/A",
                )
            with tm4:
                st.metric("Ventanas Train / Val", f"{ts_saved.train_windows[0]} / {ts_saved.val_windows[0]}")

            fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))

            # 1. Curva de entrenamiento y validación
            axes[0].plot(ts_saved.train_loss_history, label="Train MSE", color="tab:blue")
            axes[0].plot(ts_saved.val_loss_history, label="Val MSE", color="tab:orange")
            axes[0].set_yscale("log")
            axes[0].set_title(f"Curva de pérdida ({ts_saved.architecture})")
            axes[0].set_xlabel("Épocas")
            axes[0].set_ylabel("MSE (log)")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()

            # 2. Predicción directa (200 muestras)
            axes[1].plot(ts_saved.t_initial, ts_saved.y_initial, color="black", label="1000 iniciales")
            axes[1].plot(ts_saved.t_direct, ts_saved.y_true_direct, color="gray", linewidth=2.2, label="Señal real (200)")
            axes[1].plot(ts_saved.t_direct, ts_saved.y_pred_direct, color="tab:blue", label=f"Predicción {ts_saved.architecture}")
            axes[1].axvline(ts_saved.w, color="black", linestyle=":")
            axes[1].set_title("Predicción directa (200 muestras)")
            axes[1].set_xlabel("Muestras")
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(fontsize=8)

            # 3. Predicción autorregresiva (2000 muestras)
            axes[2].plot(ts_saved.t_initial, ts_saved.y_initial, color="black", label="1000 iniciales")
            if ts_saved.t_autoreg is not None and ts_saved.y_true_autoreg is not None and ts_saved.y_pred_autoreg is not None:
                axes[2].plot(ts_saved.t_autoreg, ts_saved.y_true_autoreg, color="gray", linewidth=2.0, label="Real futura (2000)")
                axes[2].plot(
                    ts_saved.t_autoreg,
                    ts_saved.y_pred_autoreg,
                    color="tab:red",
                    label=f"Autorreg. {ts_saved.architecture} (MSE={ts_saved.autoreg_mse:.4f})",
                )
            axes[2].axvline(ts_saved.w, color="black", linestyle=":")
            axes[2].set_title("Predicción autorregresiva (2000 muestras)")
            axes[2].set_xlabel("Muestras")
            axes[2].grid(True, alpha=0.3)
            axes[2].legend(fontsize=8)

            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)


# =============================================================================
# PUNTO DE ENTRADA DE LA VISTA SCRATCHPAD
# =============================================================================

def render() -> None:
    """Renderiza el laboratorio interactivo completo del módulo Scratchpad."""
    st.subheader("Módulo Scratchpad — Laboratorio Académico de Redes Neuronales y Series de Tiempo")
    st.caption(
        "Integración fiel del cuaderno `scratchpad_General.ipynb` (33 celdas) desde "
        "`TAM_Lab/assets/notebooks/scratchpad_General.ipynb` con carga en caché y ejecución bajo demanda."
    )

    try:
        sections = load_scratchpad_notebook()
    except Exception as exc:
        st.error(f"Error al cargar el notebook de Scratchpad: {exc}")
        return

    sub_tabs = st.tabs([
        "1. Red neuronal densa",
        "2. Red neuronal convolucional",
        "3. Regresión lineal",
        "4. Aproximación de función coseno",
        "5. Predicción de series temporales",
    ])

    with sub_tabs[0]:
        _render_dense_section(sections["densa"])

    with sub_tabs[1]:
        _render_cnn_section(sections["cnn"])

    with sub_tabs[2]:
        _render_regression_section(sections["regresion"])

    with sub_tabs[3]:
        _render_cosine_section(sections["coseno"])

    with sub_tabs[4]:
        _render_time_series_section(sections["series"])
