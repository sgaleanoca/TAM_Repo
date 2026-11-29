from pathlib import Path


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
HEIGHT = 640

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

FLOOR_Y = int(HEIGHT * 0.65)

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
# 4. PALETA DE COLORES
# ==================================================

BACKGROUND = (10, 10, 26)

HUD_BACKGROUND = (14, 14, 30)

WALL = (34, 34, 64)
WALL_DARK = (16, 16, 40)
WALL_LINE = (27, 27, 54)

FLOOR = (88, 82, 112)
FLOOR_LINE = (60, 54, 82)

BORDER = (94, 92, 124)

PANEL = (20, 20, 46)

WHITE = (240, 240, 240)
CREAM = (255, 241, 199)
GRAY = (176, 170, 198)

RED = (255, 0, 77)
BLUE = (41, 173, 255)
GREEN = (0, 228, 54)
YELLOW = (255, 236, 39)


# ==================================================
# 5. RUNAS
# ==================================================

RUNE_COLORS = {
    "horizontal": RED,
    "vertical": BLUE,
    "wedge": GREEN,
    "vee": YELLOW
}


# ==================================================
# 6. PARAMETROS GRAFICOS
# ==================================================

SPRITE_SCALE = 4

RUNE_SCALE = 3

HEART_SCALE = 3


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
CORE_GLOW_COLOR = (236, 175, 86)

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
