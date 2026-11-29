"""Efectos de hechizo; audio opcional, independiente del asistente."""
import pygame
from . import settings as cfg

class GameAudio:
    def __init__(self):
        self.sounds = {}
        self.enabled = True
        self.music_enabled = True
        self.music_available = False
        self.music_state = "stopped"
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

        try:
            pygame.mixer.music.load(str(cfg.ASSETS_DIR / 'audio' / 'background.wav'))
            pygame.mixer.music.set_volume(0.25)
            self.music_available = True
        except (pygame.error, OSError) as exc:
            print(f'Musica no disponible: {exc}')

    def sync_music(self, active, paused=False):
        if not self.music_available:
            return
        music = pygame.mixer.music
        if not active:
            if self.music_state != 'stopped':
                music.stop()
                self.music_state = 'stopped'
        elif paused or not self.music_enabled:
            if self.music_state == 'playing':
                music.pause()
                self.music_state = 'paused'
        elif self.music_state == 'stopped':
            music.play(-1)
            self.music_state = 'playing'
        elif self.music_state == 'paused':
            music.unpause()
            self.music_state = 'playing'

    def toggle_music(self):
        self.music_enabled = not self.music_enabled
        print(f'Musica: {"ON" if self.music_enabled else "OFF"}')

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
