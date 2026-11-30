"""
Proveedores compartidos de recursos en caché (`@st.cache_resource`) y funciones de
visualización para los modelos MLP y CNN de MNIST dentro de `TAM_Lab`.

Importante:
- NO importa TensorFlow en el nivel superior del archivo (`top-level`).
- Centraliza `@st.cache_resource` para que tanto la sección `MNIST` como las
  subsecciones 1 y 2 de `Scratchpad` reutilicen la misma instancia en memoria
  de `mnist_mlp.keras` y `mnist_cnn.keras` sin duplicar consumo de RAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from config.settings import MNIST_IMAGES_DIR, MNIST_SAMPLES_DIR
from core.mnist.generate_test_images import generate_all_test_images
from core.mnist.model_manager import (
    DEFAULT_CNN_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    load_cnn_mnist_data,
    load_trained_cnn_model,
    load_trained_model,
)

if TYPE_CHECKING:
    import tensorflow as tf


@st.cache_resource(show_spinner="Cargando modelo MLP preentrenado (mnist_mlp.keras)...")
def get_cached_mlp_model() -> "tf.keras.Model":
    """Carga `mnist_mlp.keras` una única vez en memoria caché compartida de Streamlit."""
    return load_trained_model(DEFAULT_MODEL_PATH, auto_train_if_missing=False)


@st.cache_resource(show_spinner="Cargando modelo CNN preentrenado (mnist_cnn.keras)...")
def get_cached_cnn_model() -> "tf.keras.Model":
    """Carga `mnist_cnn.keras` una única vez en memoria caché compartida de Streamlit."""
    return load_trained_cnn_model(DEFAULT_CNN_MODEL_PATH)


@st.cache_resource(show_spinner="Cargando subconjunto de prueba de MNIST...")
def get_cached_cnn_test_samples() -> Tuple[np.ndarray, np.ndarray]:
    """
    Carga las primeras 100 muestras del conjunto de prueba oficial de MNIST
    normalizadas en `[0, 1]` con forma `(100, 28, 28, 1)`.
    Solo se invoca bajo demanda cuando el usuario selecciona explícitamente el modo
    de muestras de prueba de MNIST.
    """
    _, (x_test, y_test) = load_cnn_mnist_data()
    return x_test[:100], y_test[:100]


def ensure_samples_available() -> Dict[str, Path]:
    """
    Garantiza que las imágenes manuscritas de ejemplo existan en `assets/mnist/sample_images`
    e incorpora también las fotografías adicionales de `assets/mnist/images`.
    Opera 100 % sin conexión a Internet.
    """
    if not MNIST_SAMPLES_DIR.exists() or not list(MNIST_SAMPLES_DIR.glob("*.png")):
        generate_all_test_images(MNIST_SAMPLES_DIR)

    files = sorted(MNIST_SAMPLES_DIR.glob("*.png"))
    catalog: Dict[str, Path] = {f.name: f for f in files}

    if MNIST_IMAGES_DIR.exists():
        for extra in sorted(MNIST_IMAGES_DIR.glob("*.jpg")):
            catalog[f"images/{extra.name}"] = extra

    return catalog


def render_probabilities_chart(probabilities: list[float], predicted_digit: int):
    """Genera una gráfica de barras para las 10 probabilidades Softmax (0 al 9)."""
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


@st.cache_resource(show_spinner=False)
def _get_cached_feature_map_extractor(layer_name: str = "Convolucion_1") -> "tf.keras.Model":
    """Construye y almacena en caché el submodelo extractor de activaciones intermedias."""
    import tensorflow as tf

    cnn_model = get_cached_cnn_model()
    return tf.keras.Model(
        inputs=cnn_model.input,
        outputs=cnn_model.get_layer(layer_name).output,
    )


def render_cnn_feature_maps_figures(
    cnn_model: "tf.keras.Model",
    img_input: np.ndarray,
    layer_name: str = "Convolucion_1",
):
    """
    Genera las figuras de Matplotlib para la imagen de entrada y los primeros 16
    mapas de activación (4x4) siguiendo las celdas 11, 12 y 13 de `scratchpad_General.ipynb`.
    """
    intermediate_model = _get_cached_feature_map_extractor(layer_name)
    activations = np.asarray(intermediate_model(img_input, training=False))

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
    `kernels` tiene forma `(3, 3, 1, 32)`.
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
