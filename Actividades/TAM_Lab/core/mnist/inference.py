"""
Módulo de inferencia por dígito y reconstrucción aritmética del número (0 al 99).

Integra el flujo completo de `task_MNIST/src/inference.py`:
1. Preprocesamiento global de la imagen (`preprocess_full_image`).
2. Segmentación espacial de 1 o 2 dígitos (`segment_digits`).
3. Inferencia independiente mediante los modelos Keras entrenados (`mnist_mlp.keras` y `mnist_cnn.keras`).
4. Reconstrucción posicional de izquierda a derecha (decenas y unidades).
5. Análisis de incertidumbre sobre la distribución Softmax.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Union

import numpy as np
from PIL import Image

from core.mnist.model_manager import load_trained_cnn_model, load_trained_model
from core.mnist.preprocessing import PreprocessedImage, preprocess_full_image
from core.mnist.segmentation import SegmentedDigit, SegmentationResult, segment_digits

if TYPE_CHECKING:
    import tensorflow as tf


@dataclass
class DigitPrediction:
    """Predicción individual para un dígito segmentado."""

    position_index: int  # 0 para primer dígito (izquierda), 1 para segundo dígito (derecha)
    role_label: str  # "Dígito único", "Decenas" o "Unidades"
    predicted_digit: int
    confidence: float  # Probabilidad máxima Softmax en [0, 1]
    probabilities: List[float]  # Distribución Softmax de las 10 clases (0..9)
    segmented_digit: SegmentedDigit


@dataclass
class NumberRecognitionResult:
    """Resultado integral del reconocimiento de un número manuscrito entre 0 y 99."""

    recognized_number: int
    formatted_string: str
    num_digits: int
    digit_predictions: List[DigitPrediction]
    joint_confidence: float
    preprocessed: PreprocessedImage
    segmentation: SegmentationResult
    warnings: List[str]


def predict_number_from_image(
    image_source: Union[np.ndarray, Image.Image, str],
    model: "tf.keras.Model | None" = None,
) -> NumberRecognitionResult:
    """
    Ejecuta el pipeline completo de extremo a extremo sobre una imagen con el MLP
    y devuelve el número reconocido entre 0 y 99 junto con los artefactos intermedios.
    """
    if model is None:
        model = load_trained_model()

    preprocessed = preprocess_full_image(image_source)
    segmentation = segment_digits(preprocessed)

    num_digits = len(segmentation.digits)
    batch_vectors = np.vstack([d.mnist_vector for d in segmentation.digits])  # (N, 784)

    # Inferencia en lote para los dígitos segmentados (N = 1 o 2)
    raw_probs = model.predict(batch_vectors, verbose=0)  # (N, 10)

    digit_predictions: List[DigitPrediction] = []
    warnings: List[str] = list(segmentation.warnings)

    for idx, seg_digit in enumerate(segmentation.digits):
        probs = [float(p) for p in raw_probs[idx]]
        pred_class = int(np.argmax(probs))
        conf = float(probs[pred_class])

        if num_digits == 1:
            role = "Dígito único (Unidades)"
        else:
            role = "Decenas (Izquierda)" if idx == 0 else "Unidades (Derecha)"

        if conf < 0.75:
            warnings.append(
                f"Confianza moderada/baja en {role}: {conf * 100:.1f}% para el dígito '{pred_class}'. "
                "Verifique las probabilidades secundarias."
            )

        digit_predictions.append(
            DigitPrediction(
                position_index=idx,
                role_label=role,
                predicted_digit=pred_class,
                confidence=conf,
                probabilities=probs,
                segmented_digit=seg_digit,
            )
        )

    # Reconstrucción posicional respetando el orden de lectura (izquierda a derecha)
    recognized_number = 0
    digits_str_parts: List[str] = []
    joint_conf = 1.0

    for dp in digit_predictions:
        recognized_number = recognized_number * 10 + dp.predicted_digit
        digits_str_parts.append(str(dp.predicted_digit))
        joint_conf *= dp.confidence

    return NumberRecognitionResult(
        recognized_number=recognized_number,
        formatted_string="".join(digits_str_parts),
        num_digits=num_digits,
        digit_predictions=digit_predictions,
        joint_confidence=float(joint_conf),
        preprocessed=preprocessed,
        segmentation=segmentation,
        warnings=warnings,
    )


def predict_number_from_image_cnn(
    image_source: Union[np.ndarray, Image.Image, str],
    cnn_model: "tf.keras.Model | None" = None,
) -> NumberRecognitionResult:
    """
    Ejecuta el pipeline completo de reconocimiento (0 a 99) utilizando la segmentación
    espacial existente y clasificando individualmente cada dígito detectado con la CNN
    (`assets/mnist/models/mnist_cnn.keras`), normalizando cada recorte 28x28 a [0, 1] con forma (28, 28, 1).
    """
    if cnn_model is None:
        cnn_model = load_trained_cnn_model()

    preprocessed = preprocess_full_image(image_source)
    segmentation = segment_digits(preprocessed)

    num_digits = len(segmentation.digits)
    # Normalizar cada dígito segmentado 28x28 a [0, 1] y forma (N, 28, 28, 1)
    batch_tensors = np.stack(
        [(d.mnist_28x28.astype("float32") / 255.0)[..., np.newaxis] for d in segmentation.digits],
        axis=0,
    )

    raw_probs = cnn_model.predict(batch_tensors, verbose=0)  # (N, 10)

    digit_predictions: List[DigitPrediction] = []
    warnings: List[str] = list(segmentation.warnings)

    for idx, seg_digit in enumerate(segmentation.digits):
        probs = [float(p) for p in raw_probs[idx]]
        pred_class = int(np.argmax(probs))
        conf = float(probs[pred_class])

        if num_digits == 1:
            role = "Dígito único (Unidades)"
        else:
            role = "Decenas (Izquierda)" if idx == 0 else "Unidades (Derecha)"

        if conf < 0.75:
            warnings.append(
                f"Confianza moderada/baja en {role}: {conf * 100:.1f}% para el dígito '{pred_class}'. "
                "Verifique las probabilidades secundarias."
            )

        digit_predictions.append(
            DigitPrediction(
                position_index=idx,
                role_label=role,
                predicted_digit=pred_class,
                confidence=conf,
                probabilities=probs,
                segmented_digit=seg_digit,
            )
        )

    recognized_number = 0
    digits_str_parts: List[str] = []
    joint_conf = 1.0

    for dp in digit_predictions:
        recognized_number = recognized_number * 10 + dp.predicted_digit
        digits_str_parts.append(str(dp.predicted_digit))
        joint_conf *= dp.confidence

    formatted_str = "".join(digits_str_parts)
    if num_digits == 2 and digit_predictions[0].predicted_digit == 0:
        warnings.append(
            f"Se reconocieron los dígitos '{formatted_str}' (con cero inicial); "
            f"su valor numérico entero es {recognized_number}."
        )

    return NumberRecognitionResult(
        recognized_number=recognized_number,
        formatted_string=formatted_str,
        num_digits=num_digits,
        digit_predictions=digit_predictions,
        joint_confidence=float(joint_conf),
        preprocessed=preprocessed,
        segmentation=segmentation,
        warnings=warnings,
    )
