
from pathlib import Path

import pygame
import numpy as np

from src.capture import StrokeCapture
from src.preprocessing import preprocess


pygame.init()

ROOT = Path(__file__).resolve().parent

WIDTH = 1100
HEIGHT = 650
FPS = 60

screen = pygame.display.set_mode((WIDTH, HEIGHT))

pygame.display.set_caption(
    "Sigil Guard - Rune Laboratory v0.2"
)

clock = pygame.time.Clock()

font = pygame.font.SysFont("monospace", 15)

title_font = pygame.font.SysFont(
    "monospace", 24, bold=True
)


# Colores
BACKGROUND = (20, 23, 30)
PANEL = (34, 40, 52)
WHITE = (240, 240, 240)
GRAY = (160, 170, 185)
GREEN = (0, 228, 54)
BLUE = (41, 173, 255)
RED = (255, 0, 77)
BLACK = (0, 0, 0)


# Captura
canvas = pygame.Rect(30, 100, 400, 400)

capture = StrokeCapture(
    width=400,
    height=400,
    brush_size=8
)


# Recursos graficos
rune_names = [
    "horizontal",
    "vertical",
    "wedge",
    "vee"
]

rune_sprites = {}

for name in rune_names:

    path = ROOT / "assets" / "runes" / f"{name}.png"

    sprite = pygame.image.load(
        str(path)
    ).convert_alpha()

    rune_sprites[name] = pygame.transform.scale(
        sprite,
        (48, 48)
    )


# Estado
status = "Esperando trazo"

last_image = None
processed = None
preview_surfaces = {}

running = True


def draw_text(
    text,
    position,
    color=WHITE,
    use_font=font
):

    rendered = use_font.render(
        text, True, color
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
            image * 255, 0, 255
        ).astype(np.uint8)

    rgb = np.stack(
        [image, image, image],
        axis=-1
    )

    rgb = np.transpose(rgb, (1, 0, 2))

    return pygame.surfarray.make_surface(rgb)


def draw_preview(key, title, x, y):

    preview = pygame.Rect(x, y + 23, 270, 150)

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
        screen, GRAY, preview, 1
    )


# Bucle principal
while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:

            running = False

        elif event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:

                running = False

            elif event.key == pygame.K_c:

                capture.clear()

                last_image = None
                processed = None

                preview_surfaces.clear()

                status = "Lienzo limpio"

        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:

                if canvas.collidepoint(event.pos):

                    capture.start(
                        local_position(event.pos)
                    )

                    last_image = None
                    processed = None

                    preview_surfaces.clear()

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

                last_image = capture.finish()

                processed = preprocess(
                    last_image,
                    source="pygame"
                )

                if processed is not None:

                    preview_surfaces = {
                        key: matrix_to_surface(value)
                        for key, value in processed.items()
                    }

                    status = "Procesamiento completo"

                    print("\n--- PROCESAMIENTO PDI ---")

                    for key, matrix in processed.items():

                        print(
                            f"{key}: "
                            f"{matrix.shape} | "
                            f"{matrix.dtype} | "
                            f"[{matrix.min():.2f}, "
                            f"{matrix.max():.2f}]"
                        )

                else:

                    status = "Trazo vacio"


    # Fondo
    screen.fill(BACKGROUND)

    draw_text(
        "SIGIL GUARD | Rune Laboratory v0.2",
        (30, 20),
        use_font=title_font
    )

    draw_text(
        "02 - Procesamiento digital de imagenes",
        (30, 55),
        GRAY
    )


    # Lienzo principal
    draw_text(
        "TRAZO ORIGINAL",
        (30, 80)
    )

    screen.blit(
        capture.surface,
        canvas.topleft
    )

    pygame.draw.rect(
        screen,
        BLUE if capture.drawing else GRAY,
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

    for i, name in enumerate(rune_names):

        x = 30 + i * 100

        screen.blit(
            rune_sprites[name],
            (x, 545)
        )

        draw_text(
            name,
            (x, 598),
            GRAY
        )


    # Estado
    draw_text(
        "ESTADO DEL SISTEMA",
        (480, 520),
        GRAY
    )

    draw_text(
        status,
        (480, 545),
        GREEN if processed is not None else BLUE
    )

    if processed is not None:

        matrix = processed["normalized"]

        draw_text(
            f"Entrada CNN: {matrix.shape}",
            (480, 570)
        )

        draw_text(
            f"Tipo: {matrix.dtype} | Rango: "
            f"{matrix.min():.2f} - {matrix.max():.2f}",
            (480, 595),
            GRAY
        )

    draw_text(
        "[C] Limpiar | [ESC] Salir",
        (30, 628),
        GRAY
    )

    pygame.display.flip()

    clock.tick(FPS)


pygame.quit()

