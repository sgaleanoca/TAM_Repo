
from pathlib import Path
import time

import pygame
import numpy as np
import torch

from src.capture import StrokeCapture
from src.preprocessing import preprocess
from src.model import CLASS_NAMES
from src.inference import RuneRecognizer
from src.validation import RuneValidator


# ==================================================
# 1. CONFIGURACION
# ==================================================

pygame.init()

ROOT = Path(__file__).resolve().parent

WIDTH = 1100
HEIGHT = 780
FPS = 60

torch.set_num_threads(6)

screen = pygame.display.set_mode((WIDTH, HEIGHT))

pygame.display.set_caption(
    "Sigil Guard - Rune Laboratory v0.3"
)

clock = pygame.time.Clock()

font = pygame.font.SysFont("monospace", 15)
small_font = pygame.font.SysFont("monospace", 13)

title_font = pygame.font.SysFont(
    "monospace", 24, bold=True
)


# ==================================================
# 2. COLORES
# ==================================================

BACKGROUND = (20, 23, 30)
PANEL = (34, 40, 52)
WHITE = (240, 240, 240)
GRAY = (160, 170, 185)
GREEN = (0, 228, 54)
BLUE = (41, 173, 255)
RED = (255, 0, 77)
YELLOW = (255, 236, 39)
BLACK = (0, 0, 0)

RUNE_COLORS = {
    "horizontal": RED,
    "vertical": BLUE,
    "wedge": GREEN,
    "vee": YELLOW
}


# ==================================================
# 3. MOTOR DE RECONOCIMIENTO
# ==================================================

validator = RuneValidator(
    ROOT / "configs" / "validation_config.json"
)

recognizer = RuneRecognizer(
    ROOT / "models" / validator.config["model"]
)

assert (
    recognizer.best_epoch
    == validator.config["checkpoint_epoch"]
)

print("Modelo:", recognizer.experiment)
print("Checkpoint:", recognizer.best_epoch)
print("Validador:", validator.config["version"])


# ==================================================
# 4. CAPTURA
# ==================================================

canvas = pygame.Rect(30, 100, 400, 400)

capture = StrokeCapture(
    width=400,
    height=400,
    brush_size=8
)


# ==================================================
# 5. RECURSOS GRAFICOS
# ==================================================

rune_sprites = {}
canonical_sprites = {}

for name in CLASS_NAMES:

    path = ROOT / "assets" / "runes" / f"{name}.png"

    sprite = pygame.image.load(
        str(path)
    ).convert_alpha()

    rune_sprites[name] = pygame.transform.scale(
        sprite,
        (48, 48)
    )

    canonical_sprites[name] = pygame.transform.scale(
        sprite,
        (224, 224)
    )


# ==================================================
# 6. ESTADO DEL LABORATORIO
# ==================================================

status = "Esperando trazo"

processed = None
prediction = None
decision = None

elapsed_ms = None

preview_surfaces = {}

show_canonical = True

running = True


# ==================================================
# 7. FUNCIONES AUXILIARES
# ==================================================

def draw_text(
    text,
    position,
    color=WHITE,
    use_font=font
):

    rendered = use_font.render(
        text,
        True,
        color
    )

    screen.blit(rendered, position)


def local_position(position):

    return (
        position[0] - canvas.x,
        position[1] - canvas.y
    )


def bounded_position(position):

    x, y = local_position(position)

    return (
        max(0, min(x, canvas.width - 1)),
        max(0, min(y, canvas.height - 1))
    )


def matrix_to_surface(image):

    if np.issubdtype(image.dtype, np.floating):

        image = np.clip(
            image * 255,
            0,
            255
        ).astype(np.uint8)

    rgb = np.stack(
        [image, image, image],
        axis=-1
    )

    rgb = np.transpose(rgb, (1, 0, 2))

    return pygame.surfarray.make_surface(rgb)


def draw_preview(key, title, x, y):

    preview = pygame.Rect(
        x, y + 23, 270, 150
    )

    draw_text(title, (x, y), GRAY)

    pygame.draw.rect(screen, BLACK, preview)

    if key in preview_surfaces:

        surface = preview_surfaces[key]

        w, h = surface.get_size()

        scale = min(
            preview.width / w,
            preview.height / h
        )

        new_size = (
            max(1, round(w * scale)),
            max(1, round(h * scale))
        )

        scaled = pygame.transform.scale(
            surface,
            new_size
        )

        rect = scaled.get_rect(
            center=preview.center
        )

        screen.blit(scaled, rect)

    pygame.draw.rect(
        screen,
        GRAY,
        preview,
        1
    )


def reset_results():

    global processed
    global prediction
    global decision
    global elapsed_ms

    processed = None
    prediction = None
    decision = None
    elapsed_ms = None

    preview_surfaces.clear()


# ==================================================
# 8. PROCESAMIENTO Y RECONOCIMIENTO
# ==================================================

def recognize_stroke(image):

    global processed
    global prediction
    global decision
    global elapsed_ms
    global status
    global preview_surfaces

    start_time = time.perf_counter()

    # Procesamiento PDI
    processed = preprocess(
        image,
        source="pygame"
    )

    if processed is None:

        prediction = None
        decision = None

        status = "Trazo vacio"

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return

    normalized = processed["normalized"]

    # Clasificacion CNN
    prediction = recognizer.predict(
        normalized
    )

    # Validacion CNN + OLS
    decision = validator.validate(
        normalized,
        prediction
    )

    # Latencia del procesamiento
    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # Visualizaciones PDI
    preview_surfaces = {
        key: matrix_to_surface(value)
        for key, value in processed.items()
    }

    if decision["accepted"]:

        status = (
            "ACEPTADA: "
            + decision["class_name"].upper()
        )

    else:

        status = (
            "RECHAZADA: "
            + decision["reason"]
        )

    # Registro en terminal
    print("\n" + "=" * 45)
    print(status)

    if prediction is not None:

        print(
            "Candidata:",
            prediction["class_name"]
        )

        print(
            "Confianza:",
            f"{prediction['confidence']:.6f}"
        )

        print(
            "Margen:",
            f"{prediction['margin']:.6f}"
        )

    geometry = decision["geometry"]

    if geometry is not None:

        print(
            "Error geometrico:",
            f"{geometry['error_normalizado']:.6f}"
        )

    print("Clase final:", decision["class_name"])
    print(f"Latencia: {elapsed_ms:.3f} ms")


# ==================================================
# 9. VISUALIZACION DE PROBABILIDADES
# ==================================================

def draw_probabilities():

    draw_text(
        "PROBABILIDADES CNN",
        (480, 515),
        GRAY
    )

    if prediction is None:

        draw_text(
            "Sin prediccion",
            (480, 550),
            GRAY
        )

        return

    probabilities = prediction["probabilities"]

    for i, name in enumerate(CLASS_NAMES):

        y = 545 + i * 27

        probability = float(probabilities[i])

        draw_text(
            name,
            (480, y),
            RUNE_COLORS[name],
            small_font
        )

        bar = pygame.Rect(
            580, y + 2, 180, 13
        )

        pygame.draw.rect(
            screen,
            BLACK,
            bar,
            border_radius=3
        )

        fill_width = round(
            bar.width * probability
        )

        if fill_width > 0:

            pygame.draw.rect(
                screen,
                RUNE_COLORS[name],
                (
                    bar.x,
                    bar.y,
                    fill_width,
                    bar.height
                ),
                border_radius=3
            )

        draw_text(
            f"{probability:.2%}",
            (770, y),
            WHITE,
            small_font
        )


# ==================================================
# 10. PANEL DE VALIDACION
# ==================================================

def draw_validation():

    draw_text(
        "VALIDACION OLS",
        (865, 515),
        GRAY
    )

    if prediction is None:

        draw_text(
            "Sin resultados",
            (865, 545),
            GRAY
        )

        return

    draw_text(
        f"C: {prediction['confidence']:.4f}",
        (865, 545),
        WHITE,
        small_font
    )

    draw_text(
        f"M: {prediction['margin']:.4f}",
        (865, 570),
        WHITE,
        small_font
    )

    geometry = (
        decision["geometry"]
        if decision is not None
        else None
    )

    if geometry is not None:

        error = geometry["error_normalizado"]

        threshold = validator.config[
            "error_thresholds"
        ][prediction["class_name"]]

        color = (
            GREEN
            if error <= threshold
            else RED
        )

        draw_text(
            f"E: {error:.4f}",
            (865, 595),
            color,
            small_font
        )

        draw_text(
            f"Limite: {threshold:.4f}",
            (865, 620),
            GRAY,
            small_font
        )

    else:

        draw_text(
            "E: No disponible",
            (865, 595),
            GRAY,
            small_font
        )

    if elapsed_ms is not None:

        draw_text(
            f"Tiempo: {elapsed_ms:.2f} ms",
            (865, 645),
            GRAY,
            small_font
        )


# ==================================================
# 11. BUCLE PRINCIPAL
# ==================================================

while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:

            running = False

        elif event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:

                running = False

            elif event.key == pygame.K_c:

                capture.clear()

                reset_results()

                status = "Lienzo limpio"

            elif event.key == pygame.K_TAB:

                show_canonical = not show_canonical

        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:

                if canvas.collidepoint(event.pos):

                    reset_results()

                    capture.start(
                        local_position(event.pos)
                    )

                    status = "Capturando trazo"

        elif event.type == pygame.MOUSEMOTION:

            if capture.drawing:

                capture.update(
                    bounded_position(event.pos)
                )

        elif event.type == pygame.MOUSEBUTTONUP:

            if event.button == 1 and capture.drawing:

                capture.update(
                    bounded_position(event.pos)
                )

                image = capture.finish()

                recognize_stroke(image)


    # ==============================================
    # 12. RENDERIZACION
    # ==============================================

    screen.fill(BACKGROUND)

    draw_text(
        "SIGIL GUARD | Rune Laboratory v0.3",
        (30, 20),
        use_font=title_font
    )

    draw_text(
        "03 - Reconocimiento CNN + validacion OLS",
        (30, 55),
        GRAY
    )

    accepted = (
        decision is not None
        and decision["accepted"]
    )

    corrected_view = (
        accepted
        and show_canonical
        and not capture.drawing
    )

    # Lienzo principal
    draw_text(
        "RUNA CORREGIDA"
        if corrected_view
        else "TRAZO ORIGINAL",
        (30, 80)
    )

    if corrected_view:

        pygame.draw.rect(
            screen,
            BLACK,
            canvas
        )

        sprite = canonical_sprites[
            decision["class_name"]
        ]

        screen.blit(
            sprite,
            sprite.get_rect(
                center=canvas.center
            )
        )

    else:

        screen.blit(
            capture.surface,
            canvas.topleft
        )

    # Color del borde
    border_color = GRAY

    if capture.drawing:

        border_color = BLUE

    elif decision is not None:

        border_color = (
            GREEN if accepted else RED
        )

    pygame.draw.rect(
        screen,
        border_color,
        canvas,
        2
    )

    # Panel PDI
    pygame.draw.rect(
        screen,
        PANEL,
        (460, 75, 610, 425),
        border_radius=8
    )

    draw_preview(
        "grayscale",
        "1. Escala de grises",
        480, 90
    )

    draw_preview(
        "binary",
        "2. Binarizacion",
        780, 90
    )

    draw_preview(
        "cropped",
        "3. Region de interes",
        480, 290
    )

    draw_preview(
        "centered",
        "4. Imagen final 32x32",
        780, 290
    )

    # Runas disponibles
    draw_text(
        "RUNAS DISPONIBLES",
        (30, 520),
        GRAY
    )

    for i, name in enumerate(CLASS_NAMES):

        x = 30 + i * 100

        screen.blit(
            rune_sprites[name],
            (x, 545)
        )

        draw_text(
            name,
            (x, 598),
            RUNE_COLORS[name],
            small_font
        )

    # Paneles de reconocimiento
    draw_probabilities()
    draw_validation()

    # Estado del sistema
    pygame.draw.rect(
        screen,
        PANEL,
        (30, 680, 1040, 45),
        border_radius=6
    )

    status_color = BLUE

    if decision is not None:

        status_color = (
            GREEN if accepted else RED
        )

    draw_text(
        status,
        (45, 695),
        status_color
    )

    draw_text(
        "[C] Limpiar | [TAB] Original/Corregida | [ESC] Salir",
        (30, 745),
        GRAY
    )

    pygame.display.flip()

    clock.tick(FPS)


pygame.quit()
