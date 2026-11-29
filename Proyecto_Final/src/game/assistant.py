"""Asistente contextual determinista, sin modificar el combate."""
from dataclasses import dataclass
import math

NAMES = {'horizontal': 'horizontal', 'vertical': 'vertical', 'wedge': '∧', 'vee': 'V'}

@dataclass(frozen=True)
class Advice:
    message: str
    rune: str | None = None

class ContextAssistant:
    def __init__(self):
        self.rejections = 0
        self.reason = ''
        self.feedback_until = 0.0
        self.feedback = ''

    def observe(self, authorized, reason, rune, hits, now):
        self.rejections = 0 if authorized else self.rejections + 1
        self.reason = reason
        self.feedback = (f'{NAMES[rune]}: {hits} impacto(s)' if hits else
                         f'{NAMES[rune]}: sin objetivos') if authorized else reason
        self.feedback_until = now + 0.9

    def advise(self, ghosts, lives, target, now, width, top, bottom):
        active = [g for g in ghosts if g.state == 'active' and g.runes
                  and 0 <= g.position[0] < width and top <= g.position[1] < bottom]
        if now < self.feedback_until:
            if self.rejections >= 2:
                return Advice('Traza despacio y sin cerrar la figura')
            return Advice(self.feedback)
        if not active:
            return Advice('Dibuja una runa cuando aparezca un fantasma')
        nearest = min(active, key=lambda g: math.dist(g.position, target))
        if lives <= 2 or math.dist(nearest.position, target) < 130:
            rune = nearest.runes[0]
            return Advice(f'Prioridad: {NAMES[rune]} (peligro cercano)', rune)
        # Maximizar impactos; desempatar por distancia del objetivo mas cercano.
        groups = {r: [g for g in active if g.runes[0] == r] for r in NAMES}
        rune = max((r for r in groups if groups[r]), key=lambda r: (
            len(groups[r]), -min(math.dist(g.position, target) for g in groups[r])))
        return Advice(f'Sugerencia: {NAMES[rune]} ({len(groups[rune])} objetivos)', rune)
