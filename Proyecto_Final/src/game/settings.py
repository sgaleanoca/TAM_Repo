from pathlib import Path

from . import palette as pal


# ==================================================
# 1. RUTAS DEL PROYECTO
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

ASSETS_DIR = ROOT / "assets"
SPRITES_DIR = ASSETS_DIR / "sprites"
RUNES_DIR = ASSETS_DIR / "runes"


# ==================================================
# 2. CONFIGURACION DE VENTANA
# ==================================================

TITLE = "Sigil Guard"

WIDTH = 960
HEIGHT = 720

FPS = 60


# ==================================================
# 3. DISTRIBUCION DE INTERFAZ
# ==================================================

MARGIN = 0
HUD_HEIGHT = 76

PLAY_LEFT = MARGIN
PLAY_TOP = MARGIN + HUD_HEIGHT
PLAY_WIDTH = WIDTH - 2 * MARGIN
PLAY_HEIGHT = HEIGHT - 2 * MARGIN - HUD_HEIGHT

FLOOR_Y = int(HEIGHT * 0.72)

PLAYER_X = WIDTH // 2
PLAYER_Y = FLOOR_Y - 18

# Panel flotante sobre el suelo, segun el diseno aprobado.
ASSISTANT_WIDTH = int(WIDTH * 0.515625)
ASSISTANT_HEIGHT = int(HEIGHT * 0.083333)
ASSISTANT_X = (WIDTH - ASSISTANT_WIDTH) // 2
ASSISTANT_Y = int(HEIGHT * 0.828125)

# Coordenada de la linea base aproximada de los controles.
CONTROLS_Y = int(HEIGHT * 0.952381)


# ==================================================
# 4. PALETA DE COLORES - PICO-8
# ==================================================

BACKGROUND = pal.DARK_BLUE
HUD_BACKGROUND = pal.BLACK
WALL = pal.DARK_BLUE
WALL_DARK = pal.BLACK
WALL_LINE = pal.DARK_GRAY
FLOOR = pal.DARK_GRAY
FLOOR_LINE = pal.BLACK
BORDER = pal.LAVENDER
PANEL = pal.BLACK
WHITE = pal.WHITE
CREAM = pal.WHITE
GRAY = pal.LIGHT_GRAY
RED = pal.RED
BLUE = pal.BLUE
GREEN = pal.GREEN
YELLOW = pal.YELLOW


# ==================================================
# 5. RUNAS
# ==================================================

RUNE_COLORS = pal.RUNE_COLORS.copy()


# ==================================================
# 6. PARAMETROS GRAFICOS
# ==================================================

SPRITE_SCALE = 4

RUNE_SCALE = 3

HEART_SCALE = 3

# Contraste visual exclusivo de la partida (paleta PICO-8).
# Orden importante: los colores destino no se vuelven a sustituir.
PLAY_BACKGROUND_REMAP = (
    (pal.LAVENDER, pal.DARK_GRAY),
    (pal.WHITE, pal.LAVENDER),
    (pal.ORANGE, pal.BROWN),
    (pal.YELLOW, pal.ORANGE),
    (pal.PEACH, pal.DARK_GRAY),
)
PLAYER_OUTLINE_COLOR = pal.LIGHT_GRAY
PLAYER_OUTLINE_WIDTH = 2


# ==================================================
# 7. ESTADO INICIAL DEL JUEGO
# ==================================================

INITIAL_LIVES = 5

INITIAL_SCORE = 0

INITIAL_LEVEL = 1

ASSISTANCE_ENABLED = True

# ==================================================
# 8. CRISTAL ARCANO (SOLO DECORACION)
# ==================================================

CORE_X = PLAYER_X
CORE_Y = PLAYER_Y - 88
CORE_FLOAT_AMPLITUDE = 5
CORE_FLOAT_PERIOD = 2.8  # segundos
CORE_GLOW_OFFSET = 24
CORE_SCALE = 3
CORE_GLOW_RADIUS = 165
CORE_GLOW_COLOR = pal.YELLOW

# Duraciones originales PICO-8, convertidas desde 30 actualizaciones/s.
IDLE_FRAME_DURATIONS = (15 / 30, 5 / 30, 15 / 30, 5 / 30)

# Sistema arcano: parámetros piloto
CORE_HIT_ENERGY = 8
CORE_KILL_ENERGY = 4
CORE_PULSE_DURATION = 5.0
CORE_SLOW_FACTOR = 0.5
CORE_AUTO_SHIELD = True

CORE_SHIELD_NOTICE_DURATION = 1.2

# None: nueva semilla por partida; entero: repetir secuencia aleatoria.
MATCH_SEED = None
