"""
Interfaz gráfica web local desarrollada en Streamlit para el reconocimiento
de números manuscritos entre 0 y 99 utilizando el modelo original de TAM.

Ejecución local:
    .venv/bin/streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.inference import (
    NumberRecognitionResult,
    predict_number_from_image,
    predict_number_from_image_cnn,
)
from src.model_manager import (
    DEFAULT_CNN_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    get_cnn_training_metrics,
    get_training_metrics,
    load_cnn_mnist_data,
    load_trained_cnn_model,
    load_trained_model,
)
from src.preprocessing import ImageProcessingError
from src.segmentation import SegmentationError
from tests.generate_test_images import SAMPLE_IMAGES_DIR, generate_all_test_images


st.set_page_config(
    page_title="Proyecto TAM — Reconocimiento de Números (0 al 99)",
    page_icon="🔢",
    layout="wide",
)


@st.cache_resource
def get_cached_model():
    """Carga el modelo `.keras` una sola vez en memoria caché de Streamlit."""
    return load_trained_model(DEFAULT_MODEL_PATH, auto_train_if_missing=True)


@st.cache_resource
def get_cached_cnn_model():
    """Carga el modelo CNN `.keras` en memoria caché de Streamlit."""
    return load_trained_cnn_model(DEFAULT_CNN_MODEL_PATH)


@st.cache_resource
def get_cached_cnn_test_samples():
    """Carga un subconjunto de prueba de MNIST normalizado [0, 1] con forma (N, 28, 28, 1)."""
    _, (x_test, y_test) = load_cnn_mnist_data()
    return x_test[:100], y_test[:100]


def ensure_samples_available() -> Dict[str, Path]:
    """Garantiza que las imágenes manuscritas de ejemplo existan en disco."""
    if not SAMPLE_IMAGES_DIR.exists() or not list(SAMPLE_IMAGES_DIR.glob("*.png")):
        generate_all_test_images(SAMPLE_IMAGES_DIR)
    files = sorted(SAMPLE_IMAGES_DIR.glob("*.png"))
    return {f.name: f for f in files}


def render_probabilities_chart(probabilities: list[float], predicted_digit: int):
    """Genera una gráfica de barras clara para las 10 probabilidades Softmax (0 al 9)."""
    fig, ax = plt.subplots(figsize=(5.5, 2.6), dpi=110)
    classes = list(range(10))
    colors = ["#1f77b4" if c != predicted_digit else "#2ca02c" for c in classes]
    bars = ax.bar(classes, [p * 100.0 for p in probabilities], color=colors, width=0.65)

    ax.set_xticks(classes)
    ax.set_xticklabels([str(c) for c in classes], fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Probabilidad (%)", fontsize=9)
    ax.set_xlabel("Clase de dígito (0 - 9)", fontsize=9)
    ax.set_title("Distribución de probabilidades Softmax", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, prob in zip(bars, probabilities):
        pct = prob * 100.0
        if pct >= 1.0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(103.0, pct + 2.0),
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    return fig


def render_cnn_feature_maps_figures(
    cnn_model: tf.keras.Model,
    img_input: np.ndarray,
    layer_name: str = "Convolucion_1",
):
    """
    Genera las figuras de Matplotlib para la imagen de entrada y los primeros 16
    mapas de activación (4x4) siguiendo las celdas 11, 12 y 13 de `scratchpad_General.ipynb`.
    """
    intermediate_model = tf.keras.Model(
        inputs=cnn_model.inputs,
        outputs=cnn_model.get_layer(layer_name).output,
    )
    activations = intermediate_model.predict(img_input, verbose=0)

    fig_in, ax_in = plt.subplots(figsize=(3, 3))
    ax_in.imshow(img_input[0, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
    ax_in.set_title("Imagen de entrada (28×28)")
    ax_in.axis("off")
    fig_in.tight_layout()

    fig_maps, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        mapa = activations[0, :, :, i]
        vmin = float(mapa.min())
        vmax = float(mapa.max()) if float(mapa.max()) > vmin else vmin + 1.0
        ax.imshow(mapa, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(f"Canal {i + 1}", fontsize=10)
        ax.axis("off")
    fig_maps.suptitle(f"Primeros 16 mapas de activación de {layer_name}", fontsize=14)
    fig_maps.tight_layout()

    return fig_in, fig_maps, activations.shape


def render_cnn_filter_figure(kernels: np.ndarray, filter_index: int):
    """
    Visualiza la matriz 3x3 de un filtro de `Convolucion_1` siguiendo las celdas 10 y 13.
    `kernels` tiene forma (3, 3, 1, 32).
    """
    kernel_2d = kernels[:, :, 0, filter_index]
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    im = ax.imshow(kernel_2d, cmap="gray")
    ax.set_title(f"Filtro {filter_index + 1} (índice {filter_index}) — Convolucion_1", fontsize=10)
    ax.set_xticks(range(kernel_2d.shape[1]))
    ax.set_yticks(range(kernel_2d.shape[0]))
    for r in range(kernel_2d.shape[0]):
        for c in range(kernel_2d.shape[1]):
            val = kernel_2d[r, c]
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8, color="red")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig, kernel_2d


def render_cnn_tab() -> None:
    """Renderiza la pestaña 'Red Convolucional (CNN)' con reconocimiento 0-99, Feature Maps y filtros."""
    st.subheader("🧠 Red Neuronal Convolucional (CNN) — Reconocimiento 0 al 99")
    st.markdown(
        "**Arquitectura (`scratchpad_General.ipynb`)**: `Input(28, 28, 1) → Conv2D(32, 3×3, ReLU, same) → "
        "MaxPooling2D(2×2) → Conv2D(64, 3×3, ReLU, same) → MaxPooling2D(2×2) → Flatten → Dense(10, Softmax)`\n\n"
        "Reconoce números manuscritos del **0 al 99** segmentando de izquierda a derecha 1 o 2 dígitos y "
        "clasificando cada dígito individualmente en formato `(28, 28, 1)` normalizado en `[0, 1]`."
    )

    if not DEFAULT_CNN_MODEL_PATH.exists():
        st.warning(
            "⚠️ **Modelo CNN entrenado no encontrado** (`models/mnist_cnn.keras`).\n\n"
            "Para utilizar la clasificación CNN, visualizar los Feature Maps y los filtros aprendidos, "
            "entrene primero el modelo ejecutando en la terminal:\n\n"
            "```bash\n"
            ".venv/bin/python -m src.train_cnn --epochs 30\n"
            "```"
        )
        return

    try:
        cnn_model = get_cached_cnn_model()
    except Exception as exc:
        st.error(f"❌ Error al cargar el modelo CNN desde `{DEFAULT_CNN_MODEL_PATH}`: {exc}")
        return

    cnn_metrics = get_cnn_training_metrics()
    if cnn_metrics:
        st.caption(
            f"Modelo cargado: `{DEFAULT_CNN_MODEL_PATH.name}` | "
            f"Épocas entrenadas: `{cnn_metrics.get('epochs', 'N/A')}` | "
            f"Exactitud Test MNIST: `{cnn_metrics.get('test_accuracy', 0.0) * 100:.2f}%`"
        )

    st.divider()

    # =========================================================================
    # A. Clasificación CNN (0 al 99)
    # =========================================================================
    st.markdown("### A. Clasificación CNN (Números de 0 a 99 con 1 o 2 dígitos)")

    cnn_source_mode = st.radio(
        "Seleccione el origen de la imagen para la CNN:",
        options=[
            "Subir archivo propio (1 o 2 dígitos, 0 al 99)",
            "Probar con galería de imágenes manuscritas (0 al 99)",
            "Seleccionar imagen individual del conjunto de prueba MNIST (0 - 9)",
        ],
        index=1,
        key="cnn_input_mode",
    )

    feature_map_tensors: List[np.ndarray] = []
    feature_map_labels: List[str] = []

    if cnn_source_mode == "Seleccionar imagen individual del conjunto de prueba MNIST (0 - 9)":
        x_test_sub, y_test_sub = get_cached_cnn_test_samples()
        sample_idx = st.slider(
            "Índice de imagen del conjunto de prueba MNIST:",
            min_value=0,
            max_value=len(x_test_sub) - 1,
            value=0,
            key="cnn_mnist_sample_idx",
        )
        single_tensor = x_test_sub[sample_idx : sample_idx + 1]  # (1, 28, 28, 1) en [0, 1]
        true_label = int(y_test_sub[sample_idx])

        probs_cnn = cnn_model.predict(single_tensor, verbose=0)[0]
        pred_digit_cnn = int(np.argmax(probs_cnn))
        conf_cnn = float(probs_cnn[pred_digit_cnn])

        col_img_cnn, col_pred_cnn = st.columns([1, 2])
        with col_img_cnn:
            fig_in_preview, ax_p = plt.subplots(figsize=(2.6, 2.6))
            ax_p.imshow(single_tensor[0, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
            ax_p.set_title("Entrada MNIST (28×28×1) [0, 1]", fontsize=9)
            ax_p.axis("off")
            fig_in_preview.tight_layout()
            st.pyplot(fig_in_preview, width="stretch")
            plt.close(fig_in_preview)
            st.caption(f"Etiqueta real MNIST: {true_label}")

        with col_pred_cnn:
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric("Número / Dígito Identificado (0 – 9)", f"{pred_digit_cnn}")
            with m_col2:
                st.metric("Probabilidad Individual Softmax", f"{conf_cnn * 100:.2f}%")

            fig_probs_cnn = render_probabilities_chart([float(p) for p in probs_cnn], pred_digit_cnn)
            st.pyplot(fig_probs_cnn, width="stretch")
            plt.close(fig_probs_cnn)

        feature_map_tensors = [single_tensor]
        feature_map_labels = [f"Dígito único MNIST #{sample_idx} (Predicción: {pred_digit_cnn})"]

    else:
        cnn_selected_image: Image.Image | None = None
        cnn_source_name: str = ""

        if cnn_source_mode == "Subir archivo propio (1 o 2 dígitos, 0 al 99)":
            cnn_uploaded = st.file_uploader(
                "Cargue una imagen manuscrita con 1 o 2 dígitos (números del 0 al 99):",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
                key="cnn_file_uploader",
            )
            if cnn_uploaded is not None:
                try:
                    cnn_selected_image = Image.open(cnn_uploaded)
                    cnn_source_name = cnn_uploaded.name
                except Exception as exc:
                    st.error(f"❌ No se pudo abrir el archivo subido: {exc}")
        else:
            samples = ensure_samples_available()
            default_sample = "two_digits_47.png" if "two_digits_47.png" in samples else list(samples.keys())[0]
            chosen_cnn_sample = st.selectbox(
                "Seleccione una imagen manuscrita de prueba (1 o 2 dígitos):",
                options=list(samples.keys()),
                index=list(samples.keys()).index(default_sample),
                key="cnn_gallery_selectbox",
            )
            if chosen_cnn_sample:
                cnn_selected_image = Image.open(samples[chosen_cnn_sample])
                cnn_source_name = chosen_cnn_sample

        if cnn_selected_image is not None:
            try:
                cnn_result = predict_number_from_image_cnn(cnn_selected_image, cnn_model=cnn_model)
            except (ImageProcessingError, SegmentationError) as err:
                st.error(f"⚠️ **No se pudo procesar o segmentar la imagen**: {err}")
                st.caption(
                    "Solo se admiten imágenes con 1 o 2 dígitos claramente visibles (números del 0 al 99)."
                )
                cnn_result = None
            except Exception as unexpected:
                st.error(f"❌ **Error inesperado en clasificación CNN**: {unexpected}")
                cnn_result = None

            if cnn_result is not None:
                # 1. Imagen original, segmentación y número reconstruido
                top_c1, top_c2, top_c3 = st.columns([1.1, 1.1, 1.4])
                with top_c1:
                    st.markdown("**Imagen Original**")
                    st.image(cnn_selected_image, caption=f"Origen: {cnn_source_name}", width=230)
                with top_c2:
                    st.markdown("**Segmentación (Izquierda → Derecha)**")
                    st.image(
                        cnn_result.segmentation.annotated_rgb,
                        caption=f"Dígitos detectados: {cnn_result.num_digits}",
                        width=230,
                    )
                with top_c3:
                    st.markdown("**Resultado Reconstruido (0 – 99)**")
                    st.metric(
                        label="Número Completo Reconocido",
                        value=f"{cnn_result.recognized_number}",
                        delta=f"Dígitos leídos: '{cnn_result.formatted_string}'",
                    )
                    if cnn_result.num_digits == 2 and cnn_result.digit_predictions[0].predicted_digit == 0:
                        st.info(
                            f"ℹ️ Dígitos reconocidos: **`{cnn_result.formatted_string}`** "
                            f"(con cero inicial). Su valor numérico es **`{cnn_result.recognized_number}`**."
                        )

                for warn in cnn_result.warnings:
                    st.warning(f"ℹ️ {warn}")

                # 2. Desglose de cada dígito segmentado y su probabilidad individual
                st.markdown("#### Dígitos Segmentados y Clasificación Individual CNN")
                cnn_digit_cols = st.columns(cnn_result.num_digits)

                for idx, dp in enumerate(cnn_result.digit_predictions):
                    norm_28x28 = dp.segmented_digit.mnist_28x28.astype("float32") / 255.0
                    tensor_1_28_28_1 = norm_28x28[np.newaxis, ..., np.newaxis]
                    feature_map_tensors.append(tensor_1_28_28_1)
                    feature_map_labels.append(
                        f"Dígito {idx + 1} — {dp.role_label} (Predicción CNN: {dp.predicted_digit})"
                    )

                    with cnn_digit_cols[idx]:
                        st.markdown(f"**Dígito {idx + 1}: {dp.role_label}**")
                        d_c1, d_c2 = st.columns([1, 1.5])
                        with d_c1:
                            st.image(
                                dp.segmented_digit.mnist_28x28,
                                caption="Segmento 28×28 [0, 1]",
                                width=125,
                            )
                        with d_c2:
                            st.markdown(
                                f"""
                                - **Predicción CNN**: **`{dp.predicted_digit}`**
                                - **Probabilidad individual**: **`{dp.confidence * 100:.2f}%`**
                                - **Caja (x, y, w, h)**: `{dp.segmented_digit.bbox}`
                                """
                            )
                        fig_d = render_probabilities_chart(dp.probabilities, dp.predicted_digit)
                        st.pyplot(fig_d, width="stretch")
                        plt.close(fig_d)

    st.divider()

    # =========================================================================
    # B. Feature Maps
    # =========================================================================
    st.markdown("### B. Feature Maps (Mapas de Activación por Dígito Individual)")
    if feature_map_tensors:
        fm_sel_col1, fm_sel_col2 = st.columns(2)
        with fm_sel_col1:
            if len(feature_map_tensors) > 1:
                selected_digit_pos = st.radio(
                    "Seleccione cuál dígito segmentado desea analizar:",
                    options=list(range(len(feature_map_tensors))),
                    format_func=lambda i: feature_map_labels[i],
                    horizontal=True,
                    key="cnn_fm_digit_selector",
                )
            else:
                selected_digit_pos = 0
                st.caption(f"Analizando: **{feature_map_labels[0]}**")

        with fm_sel_col2:
            conv_layer_choice = st.selectbox(
                "Seleccione la capa convolucional a inspeccionar:",
                options=["Convolucion_1", "Convolucion_2"],
                index=0,
                key="cnn_feature_map_layer",
            )

        chosen_tensor = feature_map_tensors[selected_digit_pos]
        fig_fm_in, fig_fm_grid, fm_shape = render_cnn_feature_maps_figures(
            cnn_model=cnn_model,
            img_input=chosen_tensor,
            layer_name=conv_layer_choice,
        )
        st.caption(
            f"Salida intermedia de `{conv_layer_choice}` para **{feature_map_labels[selected_digit_pos]}** "
            f"con forma `{fm_shape}`. Primeros 16 canales (Canales 1 al 16) en cuadrícula 4×4."
        )
        fm_col_in, fm_col_grid = st.columns([1, 2.5])
        with fm_col_in:
            st.pyplot(fig_fm_in, width="stretch")
            plt.close(fig_fm_in)
        with fm_col_grid:
            st.pyplot(fig_fm_grid, width="stretch")
            plt.close(fig_fm_grid)
    else:
        st.info("👆 Cargue o seleccione una imagen válida en el apartado A para visualizar los Feature Maps.")

    st.divider()

    # =========================================================================
    # C. Filtros convolucionales
    # =========================================================================
    st.markdown("### C. Filtros Convolucionales (`Convolucion_1`)")
    kernels_conv1 = cnn_model.get_layer("Convolucion_1").get_weights()[0]
    num_filters = int(kernels_conv1.shape[-1])
    st.markdown(
        f"- **Forma de los kernels** `(alto, ancho, canales_in, canales_out)`: `{kernels_conv1.shape}`"
    )

    selected_filter_idx = st.slider(
        "Seleccione el índice del filtro de `Convolucion_1` (0 a 31):",
        min_value=0,
        max_value=num_filters - 1,
        value=2,
        key="cnn_filter_slider",
    )

    filt_col_plot, filt_col_matrix = st.columns([1.2, 1.5])
    fig_filter, kernel_matrix = render_cnn_filter_figure(kernels_conv1, selected_filter_idx)
    with filt_col_plot:
        st.pyplot(fig_filter, width="stretch")
        plt.close(fig_filter)
    with filt_col_matrix:
        st.markdown(
            f"**Filtro seleccionado**: Filtro `{selected_filter_idx + 1}` "
            f"(índice `{selected_filter_idx}`, rebanada `WC1[:, :, 0, {selected_filter_idx}]`)"
        )
        st.write("Matriz 3×3 de pesos aprendidos:")
        st.dataframe(kernel_matrix)


def render_original_tab(input_mode: str) -> None:
    """Renderiza el flujo original intacto de reconocimiento de números (0 al 99)."""
    selected_image: Image.Image | None = None
    source_name: str = ""

    if input_mode == "Subir archivo propio (Arrastrar y soltar)":
        uploaded_file = st.file_uploader(
            "Arrastre y suelte una imagen manuscrita aquí o haga clic en 'Browse files'",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            help="Admite imágenes con 1 o 2 dígitos escritos a mano (números del 0 al 99).",
        )
        if uploaded_file is not None:
            try:
                selected_image = Image.open(uploaded_file)
                source_name = uploaded_file.name
            except Exception as exc:
                st.error(f"❌ No se pudo leer el archivo subido: {exc}")
    else:
        samples = ensure_samples_available()
        chosen_name = st.selectbox(
            "Seleccione una imagen manuscrita de prueba:",
            options=list(samples.keys()),
            index=list(samples.keys()).index("two_digits_47.png")
            if "two_digits_47.png" in samples
            else 0,
        )
        if chosen_name:
            selected_image = Image.open(samples[chosen_name])
            source_name = chosen_name

    if selected_image is None:
        st.markdown(
            "👆 **Cargue una imagen desde su computador** en el recuadro superior "
            "(o elija una imagen de la galería en el panel lateral) para comenzar."
        )
        return

    # Mostrar la imagen cargada y el botón de ejecución
    col_preview, col_action = st.columns([1, 1.4])
    with col_preview:
        st.subheader("🖼️ Imagen Cargada")
        st.image(selected_image, caption=f"Archivo: {source_name}", width=280)

    with col_action:
        st.subheader("🚀 Ejecutar Reconocimiento")
        st.write(
            "Al presionar el botón, el sistema preprocesará la imagen al formato MNIST (`[0, 255]`, "
            "fondo negro, trazo blanco), segmentará los dígitos de izquierda a derecha y reconstruirá "
            "el número entre **0 y 99**."
        )
        run_btn = st.button("🔍 Reconocer Número", type="primary", width="stretch")

    if not run_btn:
        return

    try:
        model = get_cached_model()
        with st.spinner("Procesando imagen, segmentando dígitos y ejecutando inferencia..."):
            result: NumberRecognitionResult = predict_number_from_image(selected_image, model=model)
    except (ImageProcessingError, SegmentationError) as err:
        st.error(f"⚠️ **No se pudo procesar la imagen**: {err}")
        st.caption(
            "Sugerencia: Verifique que la imagen contenga únicamente 1 o 2 dígitos claramente visibles "
            "y separados entre sí."
        )
        return
    except Exception as unexpected:
        st.error(f"❌ **Error inesperado al procesar la imagen**: {unexpected}")
        return

    st.divider()

    # 1. Resultado principal del número identificado (0 al 99)
    st.subheader("✅ Resultado del Reconocimiento")
    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric(
            label="Número Identificado (0 – 99)",
            value=f"{result.recognized_number}",
            delta=f"Lectura posicional: '{result.formatted_string}'",
        )
    with res_col2:
        st.metric(
            label="Dígitos Detectados",
            value=f"{result.num_digits}",
            delta="Un dígito (0–9)" if result.num_digits == 1 else "Dos dígitos (Decena y Unidad)",
        )
    with res_col3:
        st.metric(
            label="Probabilidad Softmax Conjunta",
            value=f"{result.joint_confidence * 100:.2f}%",
            delta="Producto de confianzas individuales",
        )

    for warn in result.warnings:
        st.warning(f"ℹ️ {warn}")

    # 2. Etapas de Preprocesamiento y Segmentación
    with st.expander("🔬 Ver etapas de preprocesamiento y segmentación espacial", expanded=True):
        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            st.image(
                result.segmentation.annotated_rgb,
                caption="1. Detección y orden de lectura (Izquierda → Derecha)",
                width=260,
            )
        with p_col2:
            st.image(
                result.preprocessed.binary_mask,
                caption="2. Máscara binaria umbralizada (Otsu + limpieza)",
                width=260,
            )
        with p_col3:
            st.image(
                result.preprocessed.normalized_gray,
                caption=(
                    "3. Intensidades estilo MNIST [0, 255] "
                    f"({'Polaridad invertida' if result.preprocessed.inverted_polarity else 'Polaridad original'})"
                ),
                width=260,
            )

    # 3. Desglose individual por dígito y probabilidades de clasificación
    st.subheader("📊 Predicciones Individuales por Dígito")
    digit_cols = st.columns(result.num_digits)

    for idx, dp in enumerate(result.digit_predictions):
        with digit_cols[idx]:
            st.markdown(f"### Dígito {idx + 1}: **{dp.role_label}**")
            sub_c1, sub_c2 = st.columns([1, 1.5])
            with sub_c1:
                st.image(
                    dp.segmented_digit.mnist_28x28,
                    caption="Entrada 28×28 px [0, 255]",
                    width=130,
                )
            with sub_c2:
                st.markdown(
                    f"""
                    - **Clase predicha**: **`{dp.predicted_digit}`**
                    - **Probabilidad Softmax**: **`{dp.confidence * 100:.2f}%`**
                    - **Caja (x, y, w, h)**: `{dp.segmented_digit.bbox}`
                    - **Separado por proyección**: `{"Sí" if dp.segmented_digit.split_by_projection else "No"}`
                    """
                )

            fig = render_probabilities_chart(dp.probabilities, dp.predicted_digit)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            with st.expander(f"Ver tabla completa de probabilidades (Dígito {idx + 1})"):
                prob_rows = {
                    f"Clase {c}": f"{dp.probabilities[c] * 100:.4f}%"
                    for c in range(10)
                }
                st.table(prob_rows)


def main() -> None:
    st.title("🔢 Reconocimiento de Números Manuscritos (0 al 99)")
    st.markdown(
        "**Proyecto TAM** — Aplicación local basada en el modelo MLP entrenado sobre MNIST "
        "(`Clase_05_11_26_TAM.ipynb`) con segmentación espacial e inferencia independiente por dígito."
    )

    # Barra lateral con información técnica del modelo y selector rápido de pruebas
    with st.sidebar:
        st.header("⚙️ Información del Modelo")
        metrics = get_training_metrics()
        st.markdown(
            f"""
            - **Archivo**: `{DEFAULT_MODEL_PATH.name}`
            - **Arquitectura**: `Input(784) → Dense(64, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)`
            - **Parámetros entrenables**: `{metrics.get('total_params', 55050):,}`
            - **Rango de entrada**: `[0, 255]` *(sin normalizar a 0–1)*
            - **Épocas de entrenamiento**: `{metrics.get('epochs', 30)}`
            - **Exactitud Train / Test MNIST**: `{metrics.get('final_train_accuracy', 0.9771)*100:.2f}%` / `{metrics.get('test_accuracy', 0.9566)*100:.2f}%`
            """
        )

        st.divider()
        st.subheader("🧪 Modo de Entrada")
        input_mode = st.radio(
            "Seleccione el origen de la imagen:",
            options=[
                "Subir archivo propio (Arrastrar y soltar)",
                "Probar con galería de imágenes manuscritas",
            ],
            index=0,
        )

        st.divider()
        st.info(
            "💡 **Nota académica sobre Softmax**:\n\n"
            "El modelo original opera sobre intensidades `[0, 255]` sin normalizar. "
            "Esto genera *logits* elevados que saturan la función Softmax cerca del 100%. "
            "Por tanto, una probabilidad cercana a 1.0 indica alta activación relativa, "
            "no garantía absoluta de exactitud."
        )

    tab_mlp, tab_cnn = st.tabs([
        "Red Densa Original (0 al 99)",
        "Red Convolucional (CNN)",
    ])

    with tab_mlp:
        render_original_tab(input_mode)

    with tab_cnn:
        render_cnn_tab()


if __name__ == "__main__":
    main()
