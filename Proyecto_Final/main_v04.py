
from pathlib import Path

import argparse
import time

import pygame
import torch

from src.capture import StrokeCapture
from src.preprocessing import preprocess
from src.inference import RuneRecognizer
from src.validation import RuneValidator
from src.collection import HumanDataCollector


# ==================================================
# 1. CONFIGURACION
# ==================================================

ROOT = Path(__file__).resolve().parent

WIDTH = 1100
HEIGHT = 780
FPS = 60

torch.set_num_threads(6)

LABEL_NAMES = {
    "horizontal": "HORIZONTAL",
    "vertical": "VERTICAL",
    "wedge": "WEDGE",
    "vee": "VEE",
    "circle": "CIRCULO",
    "square": "CUADRADO",
    "triangle": "TRIANGULO",
    "diagonal": "DIAGONAL",
    "scribble": "GARABATO"
}


# ==================================================
# 2. ARGUMENTOS DE EJECUCION
# ==================================================

parser = argparse.ArgumentParser(
    description="Sigil Guard - Human Data Collection"
)

parser.add_argument(
    "--participant",
    required=True,
    help="Identificador anonimo. Ejemplo: P001"
)

parser.add_argument(
    "--resume",
    action="store_true",
    help="Recuperar una sesion existente"
)

parser.add_argument(
    "--test",
    action="store_true",
    help="Utilizar un experimento de prueba"
)

args = parser.parse_args()

experiment_name = (
    "experiment_test"
    if args.test
    else "experiment_v01"
)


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

collector = HumanDataCollector(
    project_root=ROOT,
    experiment_name=experiment_name
)

if args.resume:

    progress = collector.resume_session(
        args.participant
    )

else:

    progress = collector.start_session(
        args.participant
    )

print("Experimento:", experiment_name)
print("Participante:", progress["participant_id"])
print("Modelo:", recognizer.experiment)
print("Checkpoint:", recognizer.best_epoch)
print("Validador:", validator.config["version"])


# ==================================================
# 4. INICIALIZACION DE PYGAME
# ==================================================

pygame.init()

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT)
)

pygame.display.set_caption(
    "Sigil Guard - Rune Laboratory v0.4"
)

clock = pygame.time.Clock()

font = pygame.font.SysFont(
    "monospace", 18
)

small_font = pygame.font.SysFont(
    "monospace", 14
)

title_font = pygame.font.SysFont(
    "monospace", 26, bold=True
)


# ==================================================
# 5. COLORES Y LIENZO
# ==================================================

BACKGROUND = (20, 23, 30)
PANEL = (34, 40, 52)

WHITE = (240, 240, 240)
GRAY = (160, 170, 185)
BLUE = (41, 173, 255)
BLACK = (0, 0, 0)

canvas = pygame.Rect(
    30, 240, 400, 400
)

capture = StrokeCapture(
    width=400,
    height=400,
    brush_size=8
)

reference_rect = pygame.Rect(
    690, 270, 200, 200
)


# ==================================================
# 6. ESTADO DE LA APLICACION
# ==================================================

running = True

status = "Esperando dibujo"

drawing_start = None

session_finished = progress["finished"]

if session_finished:

    status = "Sesion completada"


# ==================================================
# 7. FUNCIONES DE VISUALIZACION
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

    screen.blit(
        rendered,
        position
    )


def draw_centered_text(
    text,
    center,
    color=WHITE,
    use_font=font
):

    rendered = use_font.render(
        text,
        True,
        color
    )

    rect = rendered.get_rect(
        center=center
    )

    screen.blit(rendered, rect)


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


# ==================================================
# 8. FIGURAS DE REFERENCIA
# ==================================================

def draw_reference(label, rect):

    pygame.draw.rect(
        screen,
        BACKGROUND,
        rect,
        border_radius=6
    )

    x = rect.x
    y = rect.y

    color = WHITE
    thickness = 7

    def point(px, py):

        return (
            x + px,
            y + py
        )

    if label == "horizontal":

        pygame.draw.line(
            screen,
            color,
            point(35, 100),
            point(165, 100),
            thickness
        )

    elif label == "vertical":

        pygame.draw.line(
            screen,
            color,
            point(100, 35),
            point(100, 165),
            thickness
        )

    elif label == "wedge":

        pygame.draw.lines(
            screen,
            color,
            False,
            [
                point(35, 155),
                point(100, 45),
                point(165, 155)
            ],
            thickness
        )

    elif label == "vee":

        pygame.draw.lines(
            screen,
            color,
            False,
            [
                point(35, 45),
                point(100, 155),
                point(165, 45)
            ],
            thickness
        )

    elif label == "circle":

        pygame.draw.circle(
            screen,
            color,
            point(100, 100),
            65,
            thickness
        )

    elif label == "square":

        pygame.draw.rect(
            screen,
            color,
            (
                x + 40,
                y + 40,
                120,
                120
            ),
            thickness
        )

    elif label == "triangle":

        pygame.draw.polygon(
            screen,
            color,
            [
                point(100, 30),
                point(170, 160),
                point(30, 160)
            ],
            thickness
        )

    elif label == "diagonal":

        pygame.draw.line(
            screen,
            color,
            point(40, 160),
            point(160, 40),
            thickness
        )

    elif label == "scribble":

        pygame.draw.lines(
            screen,
            color,
            False,
            [
                point(25, 65),
                point(150, 35),
                point(90, 165),
                point(45, 100),
                point(175, 110),
                point(110, 55),
                point(135, 175)
            ],
            thickness
        )


# ==================================================
# 9. RECONOCIMIENTO Y ALMACENAMIENTO
# ==================================================

def register_stroke(
    raw_image,
    drawing_time_ms,
    points
):

    global status
    global progress
    global session_finished

    start_time = time.perf_counter()

    # Procesamiento PDI

    processed = preprocess(
        raw_image,
        source="pygame"
    )

    normalized = None
    prediction = None
    decision = None

    if processed is not None:

        normalized = processed["normalized"]

        # Clasificacion CNN

        prediction = recognizer.predict(
            normalized
        )

        # Validacion geometrica

        decision = validator.validate(
            normalized,
            prediction
        )

    # Latencia del reconocimiento.
    # No incluye almacenamiento ni renderizado.

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # Guardar independientemente del resultado.

    collector.save_sample(
        raw_image=raw_image,
        normalized_image=normalized,
        prediction=prediction,
        decision=decision,
        latency_ms=latency_ms,
        drawing_time_ms=drawing_time_ms,
        points=points
    )

    progress = collector.get_progress()

    session_finished = progress["finished"]

    capture.clear()

    print(
        f"Muestra registrada: "
        f"{progress['completed']}"
        f"/{progress['total']}"
    )

    if session_finished:

        collector.finish_session()

        status = "Sesion completada"

        print("Sesion completada correctamente")

    else:

        status = "Muestra registrada"


# ==================================================
# 10. PANEL DE PROGRESO
# ==================================================

def draw_progress():

    pygame.draw.rect(
        screen,
        PANEL,
        (30, 90, 1040, 50),
        border_radius=6
    )

    participant = progress["participant_id"]

    completed = progress["completed"]
    total = progress["total"]

    current = min(
        completed + 1,
        total
    )

    draw_text(
        f"Participante: {participant}",
        (45, 105)
    )

    draw_text(
        f"Muestra: {current}/{total}",
        (830, 105)
    )

    bar = pygame.Rect(
        30, 155, 1040, 14
    )

    pygame.draw.rect(
        screen,
        PANEL,
        bar,
        border_radius=6
    )

    fraction = (
        completed / total
        if total > 0
        else 0
    )

    fill_width = round(
        bar.width * fraction
    )

    if fill_width > 0:

        pygame.draw.rect(
            screen,
            BLUE,
            (
                bar.x,
                bar.y,
                fill_width,
                bar.height
            ),
            border_radius=6
        )

    draw_text(
        f"Registradas: {completed}/{total}",
        (30, 180),
        GRAY,
        small_font
    )


# ==================================================
# 11. PANEL DE FIGURA SOLICITADA
# ==================================================

def draw_target_panel():

    pygame.draw.rect(
        screen,
        PANEL,
        (480, 210, 590, 430),
        border_radius=8
    )

    draw_text(
        "FIGURA SOLICITADA",
        (500, 230),
        GRAY
    )

    target = collector.current_target()

    if target is None:
        return

    draw_reference(
        target,
        reference_rect
    )

    draw_centered_text(
        LABEL_NAMES[target],
        (790, 500),
        WHITE,
        title_font
    )

    if target == "scribble":

        instructions = [
            "Realice un garabato libre.",
            "No es necesario copiar la referencia."
        ]

    else:

        instructions = [
            "Dibuje la figura solicitada.",
            "Utilice un solo trazo continuo."
        ]

    for i, text in enumerate(instructions):

        draw_centered_text(
            text,
            (775, 550 + i * 25),
            GRAY,
            small_font
        )

    draw_centered_text(
        "Suelte el raton para registrar.",
        (775, 610),
        WHITE,
        small_font
    )


# ==================================================
# 12. PANTALLA FINAL
# ==================================================

def draw_finished():

    pygame.draw.rect(
        screen,
        PANEL,
        (150, 240, 800, 360),
        border_radius=12
    )

    draw_centered_text(
        "SESION COMPLETADA",
        (550, 310),
        WHITE,
        title_font
    )

    draw_centered_text(
        "Las 40 muestras fueron registradas.",
        (550, 380)
    )

    draw_centered_text(
        "Gracias por participar.",
        (550, 430),
        GRAY
    )

    draw_centered_text(
        "Presione ESC para salir.",
        (550, 520),
        GRAY,
        small_font
    )


# ==================================================
# 13. BUCLE PRINCIPAL
# ==================================================

try:

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False
                break

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    running = False
                    break

            if session_finished:
                continue

            # Inicio de dibujo

            if event.type == pygame.MOUSEBUTTONDOWN:

                if (
                    event.button == 1
                    and canvas.collidepoint(event.pos)
                    and not capture.drawing
                ):

                    capture.start(
                        local_position(event.pos)
                    )

                    drawing_start = (
                        time.perf_counter()
                    )

                    status = "Capturando dibujo"

            # Movimiento del raton

            elif event.type == pygame.MOUSEMOTION:

                if capture.drawing:

                    capture.update(
                        bounded_position(event.pos)
                    )

            # Finalizacion de dibujo

            elif event.type == pygame.MOUSEBUTTONUP:

                if (
                    event.button == 1
                    and capture.drawing
                ):

                    drawing_time_ms = (
                        time.perf_counter()
                        - drawing_start
                    ) * 1000

                    capture.update(
                        bounded_position(event.pos)
                    )

                    raw_image = capture.finish()

                    points = capture.get_points()

                    register_stroke(
                        raw_image,
                        drawing_time_ms,
                        points
                    )

                    drawing_start = None


        # ==========================================
        # 14. RENDERIZACION
        # ==========================================

        screen.fill(BACKGROUND)

        draw_text(
            "SIGIL GUARD | Rune Laboratory v0.4",
            (30, 20),
            WHITE,
            title_font
        )

        subtitle = (
            "08 - Human Data Collection"
        )

        if args.test:

            subtitle += " | TEST"

        draw_text(
            subtitle,
            (30, 55),
            GRAY,
            small_font
        )

        draw_progress()

        if session_finished:

            draw_finished()

        else:

            draw_text(
                "LIENZO DE DIBUJO",
                (30, 210),
                GRAY
            )

            screen.blit(
                capture.surface,
                canvas.topleft
            )

            pygame.draw.rect(
                screen,
                GRAY,
                canvas,
                2
            )

            draw_target_panel()

            pygame.draw.rect(
                screen,
                PANEL,
                (30, 670, 1040, 45),
                border_radius=6
            )

            draw_text(
                status,
                (45, 682),
                WHITE
            )

        draw_text(
            "[ESC] Guardar y salir",
            (30, 745),
            GRAY,
            small_font
        )

        pygame.display.flip()

        clock.tick(FPS)

finally:

    pygame.quit()

    print(
        "Muestras confirmadas:",
        collector.get_progress()["completed"]
    )
