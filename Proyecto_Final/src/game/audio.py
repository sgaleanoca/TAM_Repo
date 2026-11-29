"""Efectos de hechizo; audio opcional, independiente del asistente."""
import pygame
from . import settings as cfg

class GameAudio:
    def __init__(self):
        self.sounds = {}
        self.enabled = True
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            for rune in cfg.RUNE_COLORS:
                sound = pygame.mixer.Sound(str(cfg.ASSETS_DIR / 'audio' / f'{rune}.wav'))
                sound.set_volume(0.65)
                self.sounds[rune] = sound
        except (pygame.error, OSError) as exc:
            self.sounds.clear()
            print(f'Audio no disponible: {exc}')

    def cast(self, rune):
        if self.enabled and rune in self.sounds:
            self.sounds[rune].play()

    def stop(self):
        for sound in self.sounds.values():
            sound.stop()

    def toggle(self):
        self.enabled = not self.enabled
        if not self.enabled:
            self.stop()
        print(f'Audio: {"ON" if self.enabled else "OFF"}')
