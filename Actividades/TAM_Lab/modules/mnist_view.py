"""
Vista completa del módulo MNIST (Etapa 6).

Integra el 100 % de las funcionalidades del proyecto original `task_MNIST` dentro
de `TAM_Lab` utilizando copias locales en `assets/mnist/` y `core/mnist/`:
1. Pestaña 1 — Red Densa Original (MLP, 0 al 99):
   - Preprocesamiento en rango `[0, 255]`, detección automática de polaridad,
     filtro morfológico Top-Hat, Otsu, segmentación de 1 o 2 dígitos, centrado
     por centro de masa (`28x28`), visualización de etapas intermedias,
     probabilidades Softmax y reconstrucción del número (0–99).
2. Pestaña 2 — Red Convolucional (CNN, 0 al 99):
   - Reconocimiento 0–99 sobre imágenes propias o galería manuscrita, y clasificación
     individual sobre muestras del conjunto de prueba oficial de MNIST (descarga/carga
     bajo demanda), normalización `[0, 1]`, visualización de Feature Maps (`4x4`) de
     `Convolucion_1` y `Convolucion_2` por dígito segmentado, e inspección interactiva
     de los 32 filtros `3x3` de `Convolucion_1`.
3. Pestaña 3 — Comparación Experimental y Reporte de Pruebas:
   - Comparativa arquitectónica y cuantitativa MLP vs. CNN, diferenciación explícita
     entre exactitud de clasificación de dígitos individuales MNIST (0–9) y tasa de
     acierto del sistema extremo a extremo (0–99) sobre imágenes manuscritas,
     resultados de `test_results.json` y visualización íntegra de `REPORTE_PRUEBAS.md`.
"""

from __future__ import annotations

import json
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from config.settings import MNIST_REPORTS_DIR
from core.mnist.cache_providers import (
    ensure_samples_available,
    get_cached_cnn_model,
    get_cached_cnn_test_samples,
    get_cached_mlp_model,
    render_cnn_feature_maps_figures,
    render_cnn_filter_figure,
    render_probabilities_chart,
)
from core.mnist.inference import (
    NumberRecognitionResult,
    predict_number_from_image,
    predict_number_from_image_cnn,
)
from core.mnist.model_manager import (
    DEFAULT_CNN_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    get_cnn_training_metrics,
    get_training_metrics,
)
from core.mnist.preprocessing import ImageProcessingError
from core.mnist.segmentation import SegmentationError


def _badge_complementary() -> None:
    st.markdown(
        '<span class="tam-badge tam-badge-comp">Resultado Complementario task_MNIST</span>',
        unsafe_allow_html=True,
    )


# =============================================================================
# PESTAÑA 1: RED DENSA ORIGINAL (MLP, 0 AL 99)
# =============================================================================

def _render_mlp_tab() -> None:
    st.markdown("### Red Neuronal Densa Original (MLP) — Reconocimiento de Números (0 al 99)")
    _badge_complementary()

    metrics = get_training_metrics()

    # Resumen técnico, arquitectura y formulación matemática
    with st.expander("Arquitectura MLP, Formulación Matemática y Parámetros Reales (`mnist_mlp.keras`)", expanded=False):
        c_arch, c_math = st.columns([1.15, 1.25])
        with c_arch:
            st.markdown(
                f"""
                - **Archivo del modelo**: `{DEFAULT_MODEL_PATH.name}`
                - **Cuaderno de origen**: `Clase_05_11_26_TAM.ipynb` (`task_MNIST`)
                - **Arquitectura**: `Input(784) → Dense(64, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)`
                - **Parámetros entrenables**: `{metrics.get('total_params', 55050):,}`
                - **Rango de entrada**: `[0, 255]` *(sin dividir entre 255)*
                - **Épocas / Lote**: `{metrics.get('epochs', 30)}` épocas / `batch_size = {metrics.get('batch_size', 32)}`
                - **Exactitud Train / Test (dígitos MNIST 0–9)**: `{metrics.get('final_train_accuracy', 0.9771) * 100:.2f}%` / `{metrics.get('test_accuracy', 0.9566) * 100:.2f}%`
                """
            )
        with c_math:
            st.markdown("**Preprocesamiento morfológico, centro de masa y reconstrucción posicional:**")
            st.latex(
                r"""
                (c_y, c_x) = \left( \frac{\sum_{y,x} y \, I(y,x)}{\sum_{y,x} I(y,x)}, \; \frac{\sum_{y,x} x \, I(y,x)}{\sum_{y,x} I(y,x)} \right) \longrightarrow (13.5, \, 13.5)
                """
            )
            st.latex(
                r"""
                \hat{N} = \sum_{i=0}^{n-1} \hat{d}_i \cdot 10^{\,n - 1 - i} \in [0, 99], \qquad
                P_{\text{conjunta}} = \prod_{i=0}^{n-1} \max_{k} \text{Softmax}(\mathbf{z}^{(i)})_k, \quad n \in \{1, 2\}
                """
            )
        st.info(
            "**Nota académica sobre Softmax en `[0, 255]`**: Como el modelo MLP original opera sobre intensidades "
            "`[0, 255]` sin normalizar, las combinaciones lineales producen *logits* elevados que saturan la función "
            "Softmax cerca del `100%`. Por tanto, una probabilidad cercana a `1.0` indica alta activación relativa, "
            "no garantía absoluta frente a muestras fuera de distribución."
        )

    input_mode = st.radio(
        "Seleccione el origen de la imagen para el modelo MLP:",
        options=[
            "Probar con galería de imágenes manuscritas (26 muestras sintéticas + 3 fotos)",
            "Subir archivo propio (Arrastrar y soltar)",
        ],
        index=0,
        horizontal=True,
        key="mnist_mlp_input_mode",
    )

    selected_image: Image.Image | None = None
    source_name: str = ""

    if input_mode == "Subir archivo propio (Arrastrar y soltar)":
        uploaded_file = st.file_uploader(
            "Arrastre y suelte una imagen manuscrita aquí o haga clic en 'Browse files'",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            help="Admite imágenes con 1 o 2 dígitos escritos a mano (números del 0 al 99).",
            key="mnist_mlp_file_uploader",
        )
        if uploaded_file is not None:
            try:
                selected_image = Image.open(uploaded_file)
                source_name = uploaded_file.name
            except Exception as exc:
                st.error(f"❌ No se pudo leer el archivo subido: {exc}")
    else:
        samples = ensure_samples_available()
        default_key = "two_digits_47.png" if "two_digits_47.png" in samples else list(samples.keys())[0]
        chosen_name = st.selectbox(
            "Seleccione una imagen manuscrita de prueba:",
            options=list(samples.keys()),
            index=list(samples.keys()).index(default_key),
            key="mnist_mlp_gallery_selectbox",
        )
        if chosen_name:
            selected_image = Image.open(samples[chosen_name])
            source_name = chosen_name

    if selected_image is None:
        st.info("Cargue una imagen desde su computador o elija una muestra de la galería para comenzar.")
        return

    col_preview, col_action = st.columns([1, 1.4])
    with col_preview:
        st.markdown("#### Imagen Seleccionada")
        st.image(selected_image, caption=f"Archivo: {source_name}", width=260)

    with col_action:
        st.markdown("#### Ejecutar Reconocimiento con MLP")
        st.write(
            "Al presionar el botón, el sistema cargará en caché `mnist_mlp.keras`, preprocesará la imagen "
            "al formato MNIST (`[0, 255]`, fondo negro, trazo blanco), segmentará los dígitos de izquierda "
            "a derecha y reconstruirá el número entre **0 y 99**."
        )
        run_btn = st.button(
            "Reconocer Número con MLP",
            type="primary",
            width="stretch",
            key="mnist_mlp_run_btn",
        )

    if run_btn:
        try:
            model = get_cached_mlp_model()
            with st.spinner("Procesando imagen, segmentando dígitos y ejecutando inferencia MLP..."):
                result: NumberRecognitionResult = predict_number_from_image(selected_image, model=model)
            st.session_state["mnist_mlp_last_result"] = result
            st.session_state["mnist_mlp_last_source"] = source_name
        except (ImageProcessingError, SegmentationError) as err:
            st.session_state["mnist_mlp_last_result"] = None
            st.error(f"⚠️ **No se pudo procesar la imagen (`{source_name}`)**: {err}")
            st.caption(
                "Sugerencia: Verifique que la imagen contenga únicamente 1 o 2 dígitos claramente visibles "
                "y separados entre sí."
            )
            return
        except Exception as unexpected:
            st.session_state["mnist_mlp_last_result"] = None
            st.error(f"❌ **Error inesperado al procesar la imagen**: {unexpected}")
            return

    saved_result: NumberRecognitionResult | None = st.session_state.get("mnist_mlp_last_result")
    saved_source: str = st.session_state.get("mnist_mlp_last_source", "")

    if saved_result is None:
        return

    st.divider()
    st.markdown(f"#### Resultado del Reconocimiento MLP (Imagen: `{saved_source}`)")
    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric(
            label="Número Identificado (0 – 99)",
            value=f"{saved_result.recognized_number}",
        )
        st.caption(f"Lectura posicional: `{saved_result.formatted_string}`")
    with res_col2:
        st.metric(
            label="Dígitos Detectados",
            value=f"{saved_result.num_digits}",
        )
        st.caption("Un dígito (0–9)" if saved_result.num_digits == 1 else "Dos dígitos (Decena y Unidad)")
    with res_col3:
        st.metric(
            label="Probabilidad Softmax Conjunta",
            value=f"{saved_result.joint_confidence * 100:.2f}%",
        )
        st.caption("Producto de confianzas individuales")

    for warn in saved_result.warnings:
        st.warning(f"Aviso: {warn}")

    with st.expander("Ver etapas de preprocesamiento y segmentación espacial", expanded=True):
        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            st.image(
                saved_result.segmentation.annotated_rgb,
                caption="1. Detección y orden de lectura (Izquierda → Derecha)",
                width=250,
            )
        with p_col2:
            st.image(
                saved_result.preprocessed.binary_mask,
                caption="2. Máscara binaria umbralizada (Otsu + limpieza)",
                width=250,
            )
        with p_col3:
            st.image(
                saved_result.preprocessed.normalized_gray,
                caption=(
                    "3. Intensidades estilo MNIST [0, 255] "
                    f"({'Polaridad invertida' if saved_result.preprocessed.inverted_polarity else 'Polaridad original'})"
                ),
                width=250,
            )

    st.markdown("#### Predicciones Individuales por Dígito (MLP)")
    digit_cols = st.columns(saved_result.num_digits)

    for idx, dp in enumerate(saved_result.digit_predictions):
        with digit_cols[idx]:
            st.markdown(f"##### Dígito {idx + 1}: **{dp.role_label}**")
            sub_c1, sub_c2 = st.columns([1, 1.5])
            with sub_c1:
                st.image(
                    dp.segmented_digit.mnist_28x28,
                    caption="Entrada 28×28 px [0, 255]",
                    width=125,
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


# =============================================================================
# PESTAÑA 2: RED CONVOLUCIONAL (CNN, 0 AL 99, FEATURE MAPS Y FILTROS)
# =============================================================================

def _render_cnn_tab() -> None:
    st.markdown("### Red Neuronal Convolucional (CNN) — Reconocimiento 0 al 99, Feature Maps y Filtros")
    _badge_complementary()
    st.markdown(
        "**Arquitectura (`scratchpad_General.ipynb` entrenada en `task_MNIST`)**: "
        "`Input(28, 28, 1) → Conv2D(32, 3×3, ReLU, same, 'Convolucion_1') → MaxPooling2D(2×2, 'Pooling_1') → "
        "Conv2D(64, 3×3, ReLU, same, 'Convolucion_2') → MaxPooling2D(2×2, 'Pooling_2') → Flatten → Dense(10, Softmax, 'Densa')`\n\n"
        "Reconoce números manuscritos del **0 al 99** segmentando de izquierda a derecha 1 o 2 dígitos y "
        "clasificando cada dígito individualmente en formato `(28, 28, 1)` normalizado en `[0, 1]`."
    )

    if not DEFAULT_CNN_MODEL_PATH.exists():
        st.warning(
            f"⚠️ **Modelo CNN entrenado no encontrado** (`{DEFAULT_CNN_MODEL_PATH}`).\n\n"
            "Para entrenar el modelo puede ejecutar:\n"
            "```bash\n"
            ".venv/bin/python -m core.mnist.train_cnn --epochs 30\n"
            "```"
        )
        return

    cnn_metrics = get_cnn_training_metrics()
    if cnn_metrics:
        st.caption(
            f"Modelo disponible: `{DEFAULT_CNN_MODEL_PATH.name}` | "
            f"Parámetros: `{cnn_metrics.get('total_params', 50186):,}` | "
            f"Épocas entrenadas: `{cnn_metrics.get('epochs', 30)}` | "
            f"Exactitud Train / Val / Test (dígitos MNIST 0–9): "
            f"`{cnn_metrics.get('final_train_accuracy', 0.0) * 100:.2f}%` / "
            f"`{cnn_metrics.get('final_val_accuracy', 0.0) * 100:.2f}%` / "
            f"`{cnn_metrics.get('test_accuracy', 0.0) * 100:.2f}%`"
        )

    st.divider()
    st.markdown("#### A. Clasificación CNN (Números de 0 a 99 con 1 o 2 dígitos)")

    cnn_source_mode = st.radio(
        "Seleccione el origen de la imagen para la CNN:",
        options=[
            "Probar con galería de imágenes manuscritas (0 al 99)",
            "Subir archivo propio (1 o 2 dígitos, 0 al 99)",
            "Seleccionar imagen individual del conjunto de prueba MNIST (0 - 9)",
        ],
        index=0,
        key="mnist_cnn_input_mode",
    )

    try:
        cnn_model = get_cached_cnn_model()
    except Exception as exc:
        st.error(f"❌ Error al cargar el modelo CNN desde `{DEFAULT_CNN_MODEL_PATH}`: {exc}")
        return

    feature_map_tensors: List[np.ndarray] = []
    feature_map_labels: List[str] = []

    if cnn_source_mode == "Seleccionar imagen individual del conjunto de prueba MNIST (0 - 9)":
        try:
            x_test_sub, y_test_sub = get_cached_cnn_test_samples()
        except Exception as exc:
            st.warning(
                f"⚠️ No se pudo cargar o descargar el conjunto de prueba de MNIST ({exc}). "
                "Las opciones con imágenes locales (galería o archivos propios) siguen 100 % operativas."
            )
            return

        sample_idx = st.slider(
            "Índice de imagen del conjunto de prueba MNIST:",
            min_value=0,
            max_value=len(x_test_sub) - 1,
            value=0,
            key="mnist_cnn_sample_idx",
        )
        single_tensor = x_test_sub[sample_idx : sample_idx + 1]  # (1, 28, 28, 1) en [0, 1]
        true_label = int(y_test_sub[sample_idx])

        probs_cnn = np.asarray(cnn_model(single_tensor, training=False))[0]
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
                key="mnist_cnn_file_uploader",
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
                key="mnist_cnn_gallery_selectbox",
            )
            if chosen_cnn_sample:
                cnn_selected_image = Image.open(samples[chosen_cnn_sample])
                cnn_source_name = chosen_cnn_sample

        if cnn_selected_image is not None:
            try:
                cnn_result = predict_number_from_image_cnn(cnn_selected_image, cnn_model=cnn_model)
            except (ImageProcessingError, SegmentationError) as err:
                st.error(f"⚠️ **No se pudo procesar o segmentar la imagen (`{cnn_source_name}`)**: {err}")
                st.caption(
                    "Solo se admiten imágenes con 1 o 2 dígitos claramente visibles (números del 0 al 99)."
                )
                cnn_result = None
            except Exception as unexpected:
                st.error(f"❌ **Error inesperado en clasificación CNN**: {unexpected}")
                cnn_result = None

            if cnn_result is not None:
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
                    )
                    st.caption(f"Dígitos leídos: `{cnn_result.formatted_string}`")
                    if cnn_result.num_digits == 2 and cnn_result.digit_predictions[0].predicted_digit == 0:
                        st.info(
                            f"Dígitos reconocidos: **`{cnn_result.formatted_string}`** "
                            f"(con cero inicial). Su valor numérico es **`{cnn_result.recognized_number}`**."
                        )

                for warn in cnn_result.warnings:
                    st.warning(f"Aviso: {warn}")

                st.markdown("##### Dígitos Segmentados y Clasificación Individual CNN")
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

    # B. Feature Maps
    st.markdown("#### B. Feature Maps (Mapas de Activación por Dígito Individual)")
    if feature_map_tensors:
        fm_sel_col1, fm_sel_col2 = st.columns(2)
        with fm_sel_col1:
            if len(feature_map_tensors) > 1:
                selected_digit_pos = st.radio(
                    "Seleccione cuál dígito segmentado desea analizar:",
                    options=list(range(len(feature_map_tensors))),
                    format_func=lambda i: feature_map_labels[i],
                    horizontal=True,
                    key="mnist_cnn_fm_digit_selector",
                )
            else:
                selected_digit_pos = 0
                st.caption(f"Analizando: **{feature_map_labels[0]}**")

        with fm_sel_col2:
            conv_layer_choice = st.selectbox(
                "Seleccione la capa convolucional a inspeccionar:",
                options=["Convolucion_1", "Convolucion_2"],
                index=0,
                key="mnist_cnn_feature_map_layer",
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

    # C. Filtros convolucionales
    st.markdown("#### C. Filtros Convolucionales Aprendidos (`Convolucion_1`)")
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
        key="mnist_cnn_filter_slider",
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
        st.dataframe(kernel_matrix, width="stretch")


# =============================================================================
# PESTAÑA 3: COMPARACIÓN EXPERIMENTAL Y REPORTE DE PRUEBAS
# =============================================================================

def _render_experimental_comparison_tab() -> None:
    st.markdown("### Comparación Experimental: MLP vs. CNN y Reporte de Pruebas Manuscritas")
    _badge_complementary()

    mlp_m = get_training_metrics()
    cnn_m = get_cnn_training_metrics()

    st.markdown("#### 1. Comparación Cuantitativa sobre Dígitos Individuales de MNIST (0 al 9)")
    st.warning(
        "**Distinción metodológica importante**:\n\n"
        "1. **Clasificación individual en MNIST (0 al 9)**: Las métricas de entrenamiento, validación y prueba "
        "registradas en `training_metrics.json` y `cnn_training_metrics.json` evalúan la capacidad de cada red "
        "para clasificar **dígitos individuales aislados** de $28 \\times 28$ píxeles del dataset oficial MNIST (`10,000` imágenes de test).\n"
        "2. **Reconocimiento completo de números de dos cifras (0 al 99)**: El desempeño del sistema extremo a extremo "
        "sobre imágenes compuestas por 1 o 2 dígitos manuscritos depende adicionalmente de las etapas de "
        "**preprocesamiento morfológico** y **segmentación espacial** (`core/mnist/segmentation.py`). Por tanto, la "
        "exactitud de prueba sobre MNIST no debe atribuirse automáticamente a la tasa de reconocimiento de números del 0 al 99."
    )

    comp_rows = [
        {
            "Atributo / Métrica": "Archivo de pesos (.keras)",
            "Red Densa Original (MLP)": mlp_m.get("model_path", "models/mnist_mlp.keras"),
            "Red Convolucional (CNN)": cnn_m.get("model_path", "models/mnist_cnn.keras"),
        },
        {
            "Atributo / Métrica": "Forma y rango de entrada",
            "Red Densa Original (MLP)": f"(784,) en {mlp_m.get('input_intensity_range', [0, 255])} (normalized_0_1={mlp_m.get('normalized_0_1', False)})",
            "Red Convolucional (CNN)": f"(28, 28, 1) en {cnn_m.get('input_intensity_range', [0.0, 1.0])} (normalized_0_1={cnn_m.get('normalized_0_1', True)})",
        },
        {
            "Atributo / Métrica": "Parámetros totales entrenables",
            "Red Densa Original (MLP)": f"{mlp_m.get('total_params', 55050):,}",
            "Red Convolucional (CNN)": f"{cnn_m.get('total_params', 50186):,}",
        },
        {
            "Atributo / Métrica": "Épocas / Tamaño de lote",
            "Red Densa Original (MLP)": f"{mlp_m.get('epochs', 30)} épocas / batch {mlp_m.get('batch_size', 32)}",
            "Red Convolucional (CNN)": f"{cnn_m.get('epochs', 30)} épocas / batch {cnn_m.get('batch_size', 32)} (val_split={cnn_m.get('validation_split', 0.2)})",
        },
        {
            "Atributo / Métrica": "Exactitud final de entrenamiento (Train Accuracy)",
            "Red Densa Original (MLP)": f"{mlp_m.get('final_train_accuracy', 0.0) * 100:.2f}%",
            "Red Convolucional (CNN)": f"{cnn_m.get('final_train_accuracy', 0.0) * 100:.2f}%",
        },
        {
            "Atributo / Métrica": "Pérdida final de entrenamiento (Train Loss)",
            "Red Densa Original (MLP)": f"{mlp_m.get('final_train_loss', 0.0):.6f}",
            "Red Convolucional (CNN)": f"{cnn_m.get('final_train_loss', 0.0):.6f}",
        },
        {
            "Atributo / Métrica": "Exactitud final de validación (Val Accuracy)",
            "Red Densa Original (MLP)": "No aplica (entrenado sin validation_split en cuaderno original)",
            "Red Convolucional (CNN)": f"{cnn_m.get('final_val_accuracy', 0.0) * 100:.2f}%",
        },
        {
            "Atributo / Métrica": "Pérdida final de validación (Val Loss)",
            "Red Densa Original (MLP)": "No aplica (no registrada en training_metrics.json)",
            "Red Convolucional (CNN)": f"{cnn_m.get('final_val_loss', 0.0):.6f}",
        },
        {
            "Atributo / Métrica": "Exactitud en conjunto de prueba MNIST (Test Accuracy)",
            "Red Densa Original (MLP)": f"{mlp_m.get('test_accuracy', 0.0) * 100:.2f}%",
            "Red Convolucional (CNN)": f"{cnn_m.get('test_accuracy', 0.0) * 100:.2f}%",
        },
        {
            "Atributo / Métrica": "Pérdida en conjunto de prueba MNIST (Test Loss)",
            "Red Densa Original (MLP)": f"{mlp_m.get('test_loss', 0.0):.6f}",
            "Red Convolucional (CNN)": f"{cnn_m.get('test_loss', 0.0):.6f}",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    with st.expander("Ver archivos JSON originales de métricas (`training_metrics.json` y `cnn_training_metrics.json`)"):
        j_c1, j_c2 = st.columns(2)
        with j_c1:
            st.markdown("**`training_metrics.json` (MLP)**")
            st.json(mlp_m)
        with j_c2:
            st.markdown("**`cnn_training_metrics.json` (CNN)**")
            st.json(cnn_m)

    st.divider()

    # 2. Resultados del suite de pruebas sobre imágenes manuscritas (0-99)
    st.markdown("#### 2. Evaluación del Pipeline Extremo a Extremo sobre Imágenes Manuscritas (0 al 99)")
    test_results_path = MNIST_REPORTS_DIR / "test_results.json"
    report_md_path = MNIST_REPORTS_DIR / "REPORTE_PRUEBAS.md"

    if test_results_path.exists():
        test_data = json.loads(test_results_path.read_text(encoding="utf-8"))
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric(
                "Casos Manuscritos Evaluados (0–99)",
                f"{test_data.get('total_valid_cases', 24)}",
            )
            st.caption("6 categorías caligráficas")
        with m2:
            st.metric(
                "Predicciones Exactas del Número Completo",
                f"{test_data.get('correct_valid_cases', 23)} / {test_data.get('total_valid_cases', 24)}",
            )
            st.caption(f"Exactitud pipeline: {test_data.get('accuracy_percent', 95.8)}%")
        with m3:
            st.metric(
                "Validación de Errores Controlados",
                f"{test_data.get('error_cases_passed', 2)} / {test_data.get('error_cases_total', 2)}",
            )
            st.caption("Lienzo vacío y >2 dígitos rechazados")

        results_list = test_data.get("results", [])
        if results_list:
            df_cases = pd.DataFrame(results_list)
            st.dataframe(df_cases, width="stretch", hide_index=True)

    if report_md_path.exists():
        with st.expander("Ver Reporte Experimental Original Completo (`REPORTE_PRUEBAS.md`)", expanded=False):
            st.markdown(report_md_path.read_text(encoding="utf-8"))


# =============================================================================
# PUNTO DE ENTRADA DE LA VISTA MNIST
# =============================================================================

def render() -> None:
    """Renderiza el módulo completo de reconocimiento de números manuscritos MNIST (0 al 99)."""
    st.subheader("Módulo MNIST — Reconocimiento de Números Manuscritos del 0 al 99 (MLP y CNN)")
    st.caption(
        "Integración completa de `task_MNIST`: preprocesamiento morfológico, segmentación espacial "
        "de 1 o 2 dígitos, inferencia con `mnist_mlp.keras` y `mnist_cnn.keras`, Feature Maps, filtros y reporte experimental."
    )

    tab_mlp, tab_cnn, tab_comp = st.tabs([
        "1. Red Densa Original (MLP, 0 al 99)",
        "2. Red Convolucional (CNN, 0 al 99)",
        "3. Comparación Experimental y Reporte",
    ])

    with tab_mlp:
        _render_mlp_tab()

    with tab_cnn:
        _render_cnn_tab()

    with tab_comp:
        _render_experimental_comparison_tab()
