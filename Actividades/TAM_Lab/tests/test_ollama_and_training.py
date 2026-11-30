"""
Pruebas de integración completa con entrenamientos reducidos e inferencia real de Ollama (`tests/test_ollama_and_training.py`).

Estas pruebas se separan de la suite rápida porque:
- Ejecutan entrenamientos reducidos en TensorFlow/Keras y verifican la equivalencia numérica de MNIST
  antes y después de `tf.keras.backend.clear_session()`.
- Consultan el servicio local de Ollama (`http://127.0.0.1:11434`) para validar clasificación temática,
  indexación documental RAG en un archivo PDF sintético en memoria y descarga manual de modelos en RAM (`keep_alive: 0`).
  Si Ollama no está activo en el entorno donde se ejecuta `pytest`, las pruebas dependientes de Ollama
  se omiten automáticamente con `pytest.skip`.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class _InMemoryPDF(io.BytesIO):
    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


def _build_sample_pdf_bytes() -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(6, 4))
        fig.text(
            0.1,
            0.7,
            "LEY DE OHM EN CIRCUITOS ELECTRICOS\n"
            "La tension V es igual al producto de la corriente I por la resistencia R (V = I * R).\n"
            "Para 24 V y 6 ohmios, la corriente es 4 amperios.",
            fontsize=10,
        )
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


def test_mnist_equivalence_across_scratchpad_trainings_and_clear_session() -> None:
    """
    Obtiene predicciones y mapas de activación iniciales en MNIST, ejecuta entrenamientos reducidos
    en Scratchpad (con `tf.keras.backend.clear_session()`) y comprueba que las clases, probabilidades
    y mapas de activación permanecen idénticos.
    """
    from core.mnist.cache_providers import (
        _get_cached_feature_map_extractor,
        ensure_samples_available,
        get_cached_cnn_model,
        get_cached_mlp_model,
    )
    from core.mnist.inference import predict_number_from_image, predict_number_from_image_cnn
    from core.scratchpad.experiments import (
        run_cosine_experiment,
        run_linear_regression_experiment,
        run_time_series_single_model_experiment,
    )

    samples = ensure_samples_available()
    img = Image.open(samples["two_digits_47.png"])

    mlp1 = predict_number_from_image(img, model=get_cached_mlp_model())
    cnn1 = predict_number_from_image_cnn(img, cnn_model=get_cached_cnn_model())
    t_in = (cnn1.digit_predictions[0].segmented_digit.mnist_28x28.astype("float32") / 255.0)[
        np.newaxis, ..., np.newaxis
    ]
    fmap1 = np.asarray(_get_cached_feature_map_extractor("Convolucion_1")(t_in, training=False))

    # Ejecutar entrenamientos interactivos reducidos
    reg_res = run_linear_regression_experiment(epochs=5)
    cos_res = run_cosine_experiment(epochs=5)
    ts_res = run_time_series_single_model_experiment(experiment_id="exp3_celda31", architecture="DNN", epochs=3)
    assert reg_res.epochs == 5 and cos_res.epochs == 5 and ts_res.epochs_run == 3

    # Repetir inferencia y mapas de activación
    mlp2 = predict_number_from_image(img, model=get_cached_mlp_model())
    cnn2 = predict_number_from_image_cnn(img, cnn_model=get_cached_cnn_model())
    fmap2 = np.asarray(_get_cached_feature_map_extractor("Convolucion_1")(t_in, training=False))

    assert mlp1.recognized_number == mlp2.recognized_number == 47
    assert cnn1.recognized_number == cnn2.recognized_number == 47
    for dp_a, dp_b in zip(mlp1.digit_predictions, mlp2.digit_predictions):
        assert np.allclose(dp_a.probabilities, dp_b.probabilities, atol=1e-6)
    for dp_a, dp_b in zip(cnn1.digit_predictions, cnn2.digit_predictions):
        assert np.allclose(dp_a.probabilities, dp_b.probabilities, atol=1e-6)
    assert np.allclose(fmap1, fmap2, atol=1e-6)


def test_live_ollama_classification_rag_and_manual_ram_unload() -> None:
    """
    Si el servicio local de Ollama y los modelos están disponibles, verifica la clasificación temática,
    indexación/recuperación RAG en TAM_Lab/.rag_cache/ y la liberación manual de modelos de la memoria RAM.
    """
    from modules.circuitai_view import (
        check_circuitai_ollama_status,
        get_loaded_ollama_models,
        unload_ollama_model_from_ram,
    )

    status = check_circuitai_ollama_status()
    if not (status.circuits_ready and status.rag_ready):
        pytest.skip("Servicio Ollama o modelos requeridos no disponibles en este entorno de ejecución.")

    from core.circuitai import modelo as tam_modelo
    from core.circuitai import prompts as tam_prompts
    from core.circuitai import rag as tam_rag

    # 1. Clasificación válida e inválida
    cls_ok = tam_modelo.clasificador.invoke({"pregunta": "¿Qué establece la ley de Ohm?"}).strip().upper()
    assert cls_ok == "VALIDO"
    resp_reject = tam_modelo.responder("¿Cómo preparar una pizza napolitana?")
    assert resp_reject == tam_prompts.MENSAJE_RECHAZO

    # 2. Indexación y recuperación RAG
    pdf_bytes = _build_sample_pdf_bytes()
    doc_hash = hashlib.sha256(
        pdf_bytes + f"{tam_rag.EMBEDDING_MODEL}-{tam_rag.CHUNK_SIZE}-{tam_rag.CHUNK_OVERLAP}-v2".encode()
    ).hexdigest()
    db_path = tam_rag.CACHE_DIR / doc_hash
    try:
        pdf_file = _InMemoryPDF(pdf_bytes, "ohm_pytest.pdf")
        chroma_db, n_chunks = tam_rag.cargar_pdf_con_descripcion(pdf_file, "Notas de Ley de Ohm")
        assert n_chunks >= 1
        tool = tam_rag.crear_herramienta(chroma_db, "Notas de Ley de Ohm")
        ctx = tool.invoke("¿Qué corriente circula con 24 V y 6 ohmios?")
        assert "4 amperios" in ctx
    finally:
        if db_path.exists():
            shutil.rmtree(db_path)

    # 3. Liberación manual de memoria RAM de los modelos cargados durante la prueba
    for m_info in get_loaded_ollama_models():
        m_name = m_info["Modelo en RAM"]
        ok, _ = unload_ollama_model_from_ram(m_name, is_embedding=("nomic-embed-text" in m_name))
        assert ok
