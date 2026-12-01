"""Official PICO-8 base palette for Sigil Guard."""
from typing import Final

PICO8: Final = (
    (0, 0, 0),  # 0: BLACK
    (29, 43, 83),  # 1: DARK_BLUE
    (126, 37, 83),  # 2: DARK_PURPLE
    (0, 135, 81),  # 3: DARK_GREEN
    (171, 82, 54),  # 4: BROWN
    (95, 87, 79),  # 5: DARK_GRAY
    (194, 195, 199),  # 6: LIGHT_GRAY
    (255, 241, 232),  # 7: WHITE
    (255, 0, 77),  # 8: RED
    (255, 163, 0),  # 9: ORANGE
    (255, 236, 39),  # 10: YELLOW
    (0, 228, 54),  # 11: GREEN
    (41, 173, 255),  # 12: BLUE
    (131, 118, 156),  # 13: LAVENDER
    (255, 119, 168),  # 14: PINK
    (255, 204, 170),  # 15: PEACH
)

(BLACK, DARK_BLUE, DARK_PURPLE, DARK_GREEN, BROWN, DARK_GRAY, LIGHT_GRAY, WHITE, RED, ORANGE, YELLOW, GREEN, BLUE, LAVENDER, PINK, PEACH) = PICO8

BACKGROUND = DARK_BLUE
PANEL = BLACK
BORDER = LAVENDER
TEXT = WHITE
TEXT_SECONDARY = LIGHT_GRAY
BUTTON_NORMAL = DARK_BLUE
BUTTON_HOVER = DARK_PURPLE
BUTTON_SELECTED = YELLOW
BUTTON_DISABLED = DARK_GRAY
HEALTH = RED
ENERGY = BLUE
SUCCESS = GREEN
WARNING = ORANGE
ERROR = RED
CRYSTAL = BLUE
CRYSTAL_CHARGED = YELLOW
RUNE_COLORS = {"horizontal": RED, "vertical": BLUE, "wedge": GREEN, "vee": YELLOW}


def is_palette_color(color):
    """Check whether an RGB color belongs to PICO-8."""
    return tuple(color) in PICO8


def nearest_color(color):
    """Return the closest PICO-8 color in RGB space."""
    r, g, b = color[:3]
    return min(PICO8, key=lambda c: (r-c[0])**2 + (g-c[1])**2 + (b-c[2])**2)
