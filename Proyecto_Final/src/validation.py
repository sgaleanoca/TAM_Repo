
from pathlib import Path
import json

import numpy as np

from src.model import CLASS_NAMES


def extract_foreground(image, threshold=0.1):
    """Extrae las coordenadas de los pixeles del trazo."""

    y, x = np.where(image >= threshold)

    return (
        x.astype(np.float64),
        y.astype(np.float64)
    )


def fit_line(independent, dependent, content_size=28):
    """Ajuste lineal por minimos cuadrados."""

    phi = np.column_stack([
        independent,
        np.ones(len(independent))
    ])

    parameters = np.linalg.lstsq(
        phi,
        dependent,
        rcond=None
    )[0]

    slope, intercept = parameters

    estimated = phi @ parameters

    residuals = dependent - estimated

    rmse = np.sqrt(
        np.mean(residuals ** 2)
    )

    return {
        "pendiente": float(slope),
        "intercepto": float(intercept),
        "rmse": float(rmse),
        "error_normalizado": float(
            rmse / content_size
        )
    }


def fit_piecewise(x, y, config):
    """Ajuste de dos segmentos con un vertice comun."""

    x_min = x.min()
    x_max = x.max()

    width = x_max - x_min

    if width < 2:
        return None

    search = config["vertex_search"]

    candidates = np.linspace(
        x_min + search["min_position"] * width,
        x_min + search["max_position"] * width,
        search["candidates"]
    )

    best_result = None

    for vertex in candidates:

        left = x < vertex
        right = x > vertex

        left_ratio = np.mean(left)
        right_ratio = np.mean(right)

        if (
            left_ratio < search["min_arm_ratio"]
            or right_ratio < search["min_arm_ratio"]
        ):
            continue

        dx = x - vertex

        phi = np.column_stack([
            np.minimum(dx, 0),
            np.maximum(dx, 0),
            np.ones(len(x))
        ])

        parameters = np.linalg.lstsq(
            phi,
            y,
            rcond=None
        )[0]

        slope_left, slope_right, height = parameters

        estimated = phi @ parameters

        residuals = y - estimated

        rmse = np.sqrt(
            np.mean(residuals ** 2)
        )

        result = {
            "vertice_x": float(vertex),
            "vertice_y": float(height),

            "pendiente_izquierda": float(slope_left),
            "pendiente_derecha": float(slope_right),

            "proporcion_izquierda": float(left_ratio),
            "proporcion_derecha": float(right_ratio),

            "rmse": float(rmse),

            "error_normalizado": float(
                rmse / config["content_size"]
            )
        }

        if (
            best_result is None
            or rmse < best_result["rmse"]
        ):
            best_result = result

    return best_result


def analyze_geometry(image, class_name, config):
    """Evalua la geometria de la clase predicha."""

    x, y = extract_foreground(
        image,
        threshold=config["foreground_threshold"]
    )

    if len(x) < 3:
        return None

    if class_name == "horizontal":

        if np.ptp(x) < 2:
            return None

        return fit_line(
            x,
            y,
            config["content_size"]
        )

    if class_name == "vertical":

        if np.ptp(y) < 2:
            return None

        return fit_line(
            y,
            x,
            config["content_size"]
        )

    if class_name in ("wedge", "vee"):

        return fit_piecewise(
            x,
            y,
            config
        )

    return None


class RuneValidator:
    """Validador geometrico y neuronal de runas."""

    def __init__(self, config_path):

        self.config_path = Path(config_path)

        with open(
            self.config_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        thresholds = self.config[
            "error_thresholds"
        ]

        if set(thresholds) != set(CLASS_NAMES):
            raise ValueError(
                "Configuracion de clases incompatible"
            )

    def validate(self, image, prediction):

        image = np.asarray(
            image,
            dtype=np.float32
        )

        if image.shape != (32, 32):

            raise ValueError(
                "Se requiere una imagen de 32 x 32"
            )

        if not np.isfinite(image).all():

            raise ValueError(
                "Imagen con intensidades no finitas"
            )

        if image.min() < 0 or image.max() > 1:

            raise ValueError(
                "Intensidades fuera del intervalo [0, 1]"
            )

        result = {
            "accepted": False,
            "reason": "",
            "class_name": None,
            "candidate_class": None,
            "geometry": None
        }

        if prediction is None:

            result["reason"] = "Trazo vacio"

            return result

        class_name = prediction["class_name"]

        confidence = prediction["confidence"]

        margin = prediction["margin"]

        result["candidate_class"] = class_name

        if class_name not in CLASS_NAMES:

            result["reason"] = "Clase desconocida"

            return result

        if not np.isfinite([confidence, margin]).all():

            result["reason"] = "Prediccion no finita"

            return result

        if confidence < self.config["min_confidence"]:

            result["reason"] = "Confianza insuficiente"

            return result

        if margin < self.config["min_margin"]:

            result["reason"] = "Margen insuficiente"

            return result

        geometry = analyze_geometry(
            image,
            class_name,
            self.config
        )

        result["geometry"] = geometry

        if geometry is None:

            result["reason"] = "Ajuste no disponible"

            return result

        error = geometry["error_normalizado"]

        max_error = self.config[
            "error_thresholds"
        ][class_name]

        if not np.isfinite(error):

            result["reason"] = "Ajuste no disponible"

            return result

        if error > max_error:

            result["reason"] = (
                "Error geometrico elevado"
            )

            return result

        if class_name in ("horizontal", "vertical"):

            slope = geometry["pendiente"]

            max_slope = self.config[
                "max_line_slope"
            ]

            if (
                not np.isfinite(slope)
                or abs(slope) > max_slope
            ):

                result["reason"] = (
                    "Orientacion incorrecta"
                )

                return result

        else:

            left = geometry["pendiente_izquierda"]

            right = geometry["pendiente_derecha"]

            min_slope = self.config[
                "min_arm_slope"
            ]

            if not np.isfinite([left, right]).all():

                result["reason"] = (
                    "Pendientes no disponibles"
                )

                return result

            if class_name == "wedge":

                valid_shape = (
                    left <= -min_slope
                    and right >= min_slope
                )

            else:

                valid_shape = (
                    left >= min_slope
                    and right <= -min_slope
                )

            if not valid_shape:

                result["reason"] = (
                    "Geometria angular incorrecta"
                )

                return result

        result["accepted"] = True

        result["reason"] = "Aceptada"

        result["class_name"] = class_name

        return result
