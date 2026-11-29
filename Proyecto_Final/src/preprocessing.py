
import numpy as np

from PIL import Image


def to_grayscale(image):
    """Convierte una imagen RGB a escala de grises."""

    image = np.asarray(image)

    if image.ndim == 2:
        return image.astype(np.uint8)

    rgb = image[:, :, :3].astype(np.float32)

    gray = (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    )

    return np.rint(gray).astype(np.uint8)


def binarize(image, threshold=128):
    """Separa los pixeles del trazo y del fondo."""

    binary = np.where(
        image >= threshold,
        255,
        0
    )

    return binary.astype(np.uint8)


def crop_roi(image):
    """Extrae la region de interes del trazo."""

    rows, cols = np.where(image > 0)

    if len(rows) == 0:
        return None

    y_min = rows.min()
    y_max = rows.max()

    x_min = cols.min()
    x_max = cols.max()

    return image[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]


def resize_and_center(
    image,
    output_size=32,
    content_size=28
):
    """Escala y centra conservando las proporciones."""

    height, width = image.shape

    scale = content_size / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    pil_image = Image.fromarray(image)

    resized = pil_image.resize(
        (new_width, new_height),
        Image.Resampling.BOX
    )

    resized = np.asarray(resized)

    canvas = np.zeros(
        (output_size, output_size),
        dtype=np.uint8
    )

    x_offset = (output_size - new_width) // 2
    y_offset = (output_size - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


def normalize(image):
    """Normaliza las intensidades entre 0 y 1."""

    return image.astype(np.float32) / 255.0


def preprocess(image, source="pygame"):
    """Ejecuta el flujo completo de procesamiento."""

    if source not in ("pygame", "hasy"):
        raise ValueError("Fuente de imagen no valida")

    gray = to_grayscale(image)

    # HASYv2 tiene fondo blanco y trazo negro.
    # Pygame tiene fondo negro y trazo blanco.
    if source == "hasy":
        gray = 255 - gray

    binary = binarize(gray)

    cropped = crop_roi(binary)

    if cropped is None:
        return None

    centered = resize_and_center(cropped)

    normalized = normalize(centered)

    return {
        "grayscale": gray,
        "binary": binary,
        "cropped": cropped,
        "centered": centered,
        "normalized": normalized
    }
