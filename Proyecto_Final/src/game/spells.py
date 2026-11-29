"""Reglas deterministas: una decision aceptada autoriza un hechizo."""
from dataclasses import dataclass
import math


# Umbral provisional de juego; no pertenece al validador congelado.
CLOSURE_THRESHOLD = 0.12


GESTURES = {
    'horizontal': 'cat_gesture_a',
    'vertical': 'cat_gesture_b',
    'wedge': 'cat_gesture_c',
    'vee': 'cat_gesture_d',
}


@dataclass(frozen=True)
class Spell:
    rune: str
    animation: str


@dataclass(frozen=True)
class SpellAuthorization:
    spell: Spell | None
    reason: str
    closure_ratio: float | None


def closure_ratio(points):
    """Distancia entre extremos normalizada por la diagonal del trazo."""
    if len(points) < 2:
        return None
    xs, ys = zip(*points)
    diagonal = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    if diagonal == 0:
        return None
    return math.dist(points[0], points[-1]) / diagonal


def authorize_spell(decision, points):
    """Autoriza sin alterar la decision original de CNN + OLS."""
    ratio = closure_ratio(points)
    rune = decision.get('class_name')
    if not decision.get('accepted') or rune not in GESTURES:
        return SpellAuthorization(None, decision.get('reason', 'Runa no valida'), ratio)
    if ratio is None:
        return SpellAuthorization(None, 'Trazo sin recorrido', ratio)
    if ratio <= CLOSURE_THRESHOLD:
        return SpellAuthorization(None, 'Trazo cerrado: dibuja una runa abierta', ratio)
    return SpellAuthorization(Spell(rune, GESTURES[rune]), 'Hechizo autorizado', ratio)
