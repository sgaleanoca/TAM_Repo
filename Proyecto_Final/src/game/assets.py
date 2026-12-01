import pygame
from . import palette as pal

from src.model import CLASS_NAMES

from .settings import (
    SPRITES_DIR,
    RUNES_DIR,
    SPRITE_SCALE,
    RUNE_SCALE,
    HEART_SCALE
)


class AssetManager:
    """Gestion centralizada de recursos graficos."""

    def __init__(self):

        self.animations = {}
        self.runes = {}
        self.hud = {}

    # ==============================================
    # CARGAR IMAGEN
    # ==============================================

    def load_image(self, path, scale=1):

        image = pygame.image.load(
            str(path)
        ).convert_alpha()

        # Quantize only the in-memory display asset, never the source PNG.
        cache = {}
        for y in range(image.get_height()):
            for x in range(image.get_width()):
                c = image.get_at((x,y))
                if c.a < 128:
                    image.set_at((x,y),(0,0,0,0))
                else:
                    rgb = (c.r,c.g,c.b)
                    if rgb not in cache:
                        cache[rgb] = pal.nearest_color(rgb)
                    image.set_at((x,y),(*cache[rgb],255))

        if scale != 1:

            width, height = image.get_size()

            image = pygame.transform.scale(
                image,
                (width * scale, height * scale)
            )

        return image

    # ==============================================
    # CARGAR ANIMACION
    # ==============================================

    def load_animation(self, name):

        folder = SPRITES_DIR / name

        files = sorted(
            folder.glob("*.png")
        )

        if not files:

            raise FileNotFoundError(
                f"No hay sprites en: {folder}"
            )

        frames = [
            self.load_image(path, SPRITE_SCALE)
            for path in files
        ]

        self.animations[name] = frames

    # ==============================================
    # CARGAR RUNAS
    # ==============================================

    def load_runes(self):

        for name in CLASS_NAMES:

            path = RUNES_DIR / f"{name}.png"

            self.runes[name] = self.load_image(
                path,
                RUNE_SCALE
            )

    # ==============================================
    # CARGAR HUD
    # ==============================================

    def load_hud(self):

        folder = SPRITES_DIR / "hud"

        self.hud["heart_full"] = self.load_image(
            folder / "00_sprite_65.png",
            HEART_SCALE
        )

        self.hud["heart_empty"] = self.load_image(
            folder / "01_sprite_80.png",
            HEART_SCALE
        )

    # ==============================================
    # CARGAR TODOS LOS RECURSOS
    # ==============================================

    def load_all(self):

        animation_names = (
            "cat_idle",
            "cat_attack",
            "cat_gesture_a",
            "cat_gesture_b",
            "cat_gesture_c",
            "cat_gesture_d",
            "cat_hurt",
            "cursor",
            "ghost",
            "ghost_vanish"
        )

        for name in animation_names:

            self.load_animation(name)

        self.load_runes()
        self.load_hud()
