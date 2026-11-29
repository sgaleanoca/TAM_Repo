
from pathlib import Path

import pygame

from src.capture import StrokeCapture


# Inicialización
pygame.init()

ROOT = Path(__file__).resolve().parent

WIDTH = 850
HEIGHT = 540
FPS = 60

screen = pygame.display.set_mode((WIDTH, HEIGHT))

pygame.display.set_caption(
    "Sigil Guard - Rune Laboratory v0.1"
)

clock = pygame.time.Clock()

font = pygame.font.SysFont("monospace", 16)
title_font = pygame.font.SysFont("monospace", 24, bold=True)


# Colores
BACKGROUND = (20, 23, 30)
PANEL = (34, 40, 52)
WHITE = (240, 240, 240)
GRAY = (160, 170, 185)
GREEN = (0, 228, 54)
BLUE = (41, 173, 255)


# Lienzo
canvas = pygame.Rect(30, 80, 400, 400)

capture = StrokeCapture(
    width=400,
    height=400,
    brush_size=8
)


# Cargar sprites
rune_names = [
    "horizontal",
    "vertical",
    "wedge",
    "vee"
]

rune_sprites = {}

for name in rune_names:

    path = ROOT / "assets" / "runes" / f"{name}.png"

    sprite = pygame.image.load(str(path)).convert_alpha()

    rune_sprites[name] = pygame.transform.scale(
        sprite,
        (64, 64)
    )


# Estado inicial
status = "Esperando trazo"
last_image = None
running = True


def draw_text(text, position, color=WHITE, use_font=font):

    rendered = use_font.render(text, True, color)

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
                status = "Lienzo limpio"

        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:

                if canvas.collidepoint(event.pos):

                    last_image = None
                    capture.start(local_position(event.pos))

                    status = "Capturando trazo"

        elif event.type == pygame.MOUSEMOTION:

            if capture.drawing:

                capture.update(bounded_position(event.pos))

        elif event.type == pygame.MOUSEBUTTONUP:

            if event.button == 1 and capture.drawing:

                capture.update(bounded_position(event.pos))

                last_image = capture.finish()

                status = "Trazo capturado"

                print("\n--- TRAZO CAPTURADO ---")
                print("Puntos:", len(capture.points))
                print("Dimensiones:", last_image.shape)
                print("Tipo:", last_image.dtype)

    # Dibujar interfaz
    screen.fill(BACKGROUND)

    draw_text(
        "SIGIL GUARD | Rune Laboratory",
        (30, 20),
        use_font=title_font
    )

    draw_text("01 - Captura del trazo", (30, 55), GRAY)

    # Dibujar lienzo
    screen.blit(capture.surface, canvas.topleft)

    pygame.draw.rect(
        screen,
        BLUE if capture.drawing else GRAY,
        canvas,
        2
    )

    # Panel lateral
    pygame.draw.rect(
        screen,
        PANEL,
        (460, 80, 360, 400),
        border_radius=8
    )

    draw_text("RUNAS DISPONIBLES", (480, 100))

    for i, name in enumerate(rune_names):

        x = 490 + (i % 2) * 155
        y = 135 + (i // 2) * 100

        screen.blit(rune_sprites[name], (x, y))

        draw_text(name, (x, y + 65), GRAY)

    draw_text("ESTADO DEL SISTEMA", (480, 350))

    draw_text(
        status,
        (480, 380),
        GREEN if last_image is not None else BLUE
    )

    draw_text(
        f"Puntos registrados: {len(capture.points)}",
        (480, 415)
    )

    draw_text(
        "[C] Limpiar | [ESC] Salir",
        (30, 505),
        GRAY
    )

    pygame.display.flip()

    clock.tick(FPS)


pygame.quit()
