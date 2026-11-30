"""
Pruebas rápidas y autónomas de TAM Lab (`tests/test_fast_suite.py`).

Estas pruebas:
- NO requieren acceso a los directorios originales (`Scratchpad`, `task_MNIST`, `CircuitAI`).
- NO requieren que el servicio local de Ollama esté activo ni realizan descargas de red.
- Verifican:
  1. Integridad criptográfica SHA-256 de los activos críticos internos (`CHECKSUMS.sha256` y `verify_internal_assets_sha256`).
  2. Lectura y extracción completa de `scratchpad_General.ipynb` (33 celdas, 5 secciones, imágenes PNG y salidas).
  3. Preprocesamiento morfológico, detección de polaridad, segmentación espacial y manejo de imágenes inválidas.
  4. Inferencia real con `mnist_mlp.keras` y `mnist_cnn.keras` (0 al 99), Feature Maps y filtros convolucionales.
  5. Navegación entre las 4 secciones de Streamlit (`st.segmented_control`) y persistencia independiente de estados.
  6. Simulación aislada de ausencia de Ollama y de ausencia de modelos requeridos.
  7. Independencia total respecto a los proyectos originales (cero referencias a rutas absolutas o carpetas externas).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def test_internal_assets_integrity_and_checksums_file() -> None:
    """Comprueba la existencia y verificación SHA-256 de todos los activos críticos internos."""
    from config.settings import get_lightweight_diagnostic, verify_internal_assets_sha256

    diag = get_lightweight_diagnostic()
    assert all(diag.assets_status.values()), f"Activos faltantes: {diag.assets_status}"

    sha_rows = verify_internal_assets_sha256()
    assert len(sha_rows) == 10
    for row in sha_rows:
        assert row["Verificación criptográfica"] == "SHA-256 verificado (Coincide)", f"Fallo SHA-256 en {row}"

    checksums_path = BASE_DIR / "CHECKSUMS.sha256"
    assert checksums_path.is_file(), "Debe existir CHECKSUMS.sha256 en la raíz de TAM_Lab"
    lines = [line.strip() for line in checksums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 12
    for line in lines:
        expected_hash, rel_path = line.split(None, 1)
        target = BASE_DIR / rel_path.strip()
        assert target.is_file(), f"Archivo listado en CHECKSUMS.sha256 no existe: {rel_path}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Hash discrepante para {rel_path}"


def test_scratchpad_notebook_loader() -> None:
    """Verifica la extracción sin ejecución de las 5 secciones y 33 celdas del notebook."""
    from core.scratchpad.notebook_loader import load_scratchpad_notebook

    sections = load_scratchpad_notebook()
    assert list(sections.keys()) == ["densa", "cnn", "regresion", "coseno", "series"]
    total_cells = sum(len(sec.cells) for sec in sections.values())
    assert total_cells == 33
    assert len(sections["densa"].all_png_images) == 1
    assert len(sections["series"].all_png_images) == 8


def test_mnist_preprocessing_segmentation_and_invalid_inputs() -> None:
    """Verifica el preprocesamiento, segmentación de 1 y 2 dígitos y rechazo de entradas inválidas."""
    from core.mnist.cache_providers import ensure_samples_available
    from core.mnist.preprocessing import ImageProcessingError, preprocess_full_image
    from core.mnist.segmentation import SegmentationError, segment_digits

    samples = ensure_samples_available()
    assert len(samples) >= 29

    # 1 dígito válido
    img_1 = Image.open(samples["single_digit_7.png"])
    prep_1 = preprocess_full_image(img_1)
    seg_1 = segment_digits(prep_1)
    assert len(seg_1.digits) == 1
    assert seg_1.digits[0].mnist_28x28.shape == (28, 28)

    # 2 dígitos válidos con polaridad invertida (fondo oscuro, trazo blanco)
    img_dark = Image.open(samples["bg_dark_white_ink_38.png"])
    prep_dark = preprocess_full_image(img_dark)
    seg_dark = segment_digits(prep_dark)
    assert len(seg_dark.digits) == 2

    # Imagen en blanco inválida -> debe lanzar ImageProcessingError
    img_blank = Image.open(samples["invalid_blank.png"])
    with pytest.raises((ImageProcessingError, SegmentationError)):
        p_blank = preprocess_full_image(img_blank)
        segment_digits(p_blank)

    # Imagen con 3 dígitos (fuera del rango 0-99) -> debe lanzar SegmentationError
    img_three = Image.open(samples["invalid_three_digits_123.png"])
    with pytest.raises(SegmentationError):
        p_three = preprocess_full_image(img_three)
        segment_digits(p_three)


def test_mnist_mlp_and_cnn_inference_and_feature_maps() -> None:
    """Verifica la inferencia con mnist_mlp.keras y mnist_cnn.keras y la extracción de Feature Maps."""
    import matplotlib.pyplot as plt
    from core.mnist.cache_providers import (
        ensure_samples_available,
        get_cached_cnn_model,
        get_cached_mlp_model,
        render_cnn_feature_maps_figures,
        render_cnn_filter_figure,
    )
    from core.mnist.inference import predict_number_from_image, predict_number_from_image_cnn

    samples = ensure_samples_available()
    mlp_model = get_cached_mlp_model()
    cnn_model = get_cached_cnn_model()

    for fname, expected_num in [("single_digit_3.png", 3), ("two_digits_47.png", 47), ("two_digits_90.png", 90)]:
        pil_img = Image.open(samples[fname])
        res_mlp = predict_number_from_image(pil_img, model=mlp_model)
        res_cnn = predict_number_from_image_cnn(pil_img, cnn_model=cnn_model)
        assert res_mlp.recognized_number == expected_num
        assert res_cnn.recognized_number == expected_num
        for dp in res_cnn.digit_predictions:
            assert np.isclose(sum(dp.probabilities), 1.0, atol=1e-4)

    # Feature Maps y Filtros
    sample_28 = (res_cnn.digit_predictions[0].segmented_digit.mnist_28x28.astype("float32") / 255.0)[
        np.newaxis, ..., np.newaxis
    ]
    fig_in, fig_maps, shape_c1 = render_cnn_feature_maps_figures(cnn_model, sample_28, "Convolucion_1")
    plt.close(fig_in)
    plt.close(fig_maps)
    assert shape_c1 == (1, 28, 28, 32)

    kernels = cnn_model.get_layer("Convolucion_1").get_weights()[0]
    fig_k, mat_k = render_cnn_filter_figure(kernels, 2)
    plt.close(fig_k)
    assert mat_k.shape == (3, 3)


def test_simulated_ollama_absence_and_missing_models() -> None:
    """Verifica con mocks aislados el diagnóstico de CircuitAI cuando Ollama o algún modelo no están disponibles."""
    from config.settings import SystemDiagnostic
    from modules.circuitai_view import check_circuitai_ollama_status

    diag_down = SystemDiagnostic(
        python_version="3.12.16",
        platform_info="Linux",
        cpu_cores=6,
        ram_total_gb=7.0,
        ram_available_gb=4.0,
        ollama_binary_found=True,
        ollama_service_active=False,
        ollama_models_available=[],
        assets_status={},
    )
    st_down = check_circuitai_ollama_status(override_diag=diag_down)
    assert not st_down.service_active
    assert not st_down.circuits_ready
    assert not st_down.rag_ready

    diag_partial = SystemDiagnostic(
        python_version="3.12.16",
        platform_info="Linux",
        cpu_cores=6,
        ram_total_gb=7.0,
        ram_available_gb=4.0,
        ollama_binary_found=True,
        ollama_service_active=True,
        ollama_models_available=["qwen2.5:1.5b", "nomic-embed-text:latest"],
        assets_status={},
    )
    st_partial = check_circuitai_ollama_status(override_diag=diag_partial)
    assert st_partial.service_active
    assert not st_partial.circuits_ready  # falta circuitai
    assert not st_partial.rag_ready       # falta llama-documental


def test_streamlit_navigation_and_state_persistence() -> None:
    """Comprueba la navegación por las 4 vistas en AppTest y la persistencia independiente de historiales."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Ir a CircuitAI y poblar historiales independientes
    at.session_state["active_section"] = "CircuitAI"
    at.run()
    assert not at.exception

    at.session_state["chat_circuitos"] = [{"role": "user", "content": "¿Qué es la ley de Ohm?"}]
    at.session_state["chat_documentos"] = [{"role": "user", "content": "Resumen del capítulo 1"}]
    at.run()
    assert not at.exception

    # Recorrer Scratchpad, MNIST e Inicio
    for sec in ("Scratchpad", "MNIST", "Inicio", "CircuitAI"):
        at.session_state["active_section"] = sec
        at.run()
        assert not at.exception, f"Excepción al navegar a {sec}: {at.exception}"

    assert len(at.session_state["chat_circuitos"]) == 1
    assert len(at.session_state["chat_documentos"]) == 1

    # Limpiar solo chat_circuitos
    at.button(key="limpiar_circuitos").click().run()
    assert not at.exception
    assert len(at.session_state["chat_circuitos"]) == 0
    assert len(at.session_state["chat_documentos"]) == 1


def test_independence_from_original_projects() -> None:
    """Garantiza que ningún archivo Python de la aplicación contenga rutas absolutas personales ni referencias a carpetas externas."""
    py_files = [
        p
        for p in BASE_DIR.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts and "tests" not in p.parts
    ]
    assert len(py_files) >= 14
    forbidden_tokens = ("/" + "home" + "/", "ORIG_SCRATCHPAD_DIR", "ORIG_MNIST_DIR", "ORIG_CIRCUITAI_DIR")
    for py_file in py_files:
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in content, f"Token no permitido ({token}) detectado en {py_file}"
