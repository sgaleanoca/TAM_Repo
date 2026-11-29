"""Fantasmas y combate básico, independientes del reconocimiento y de Pygame."""
from dataclasses import dataclass
import math
import random

RUNES = ('horizontal', 'vertical', 'wedge', 'vee')
MAX_GHOSTS = 8
BASE_SPEED = 0.15
SCORE_SPEED_GAIN = 0.001
MAX_SPEED = 0.25
HIT_FLASH_DURATION = 0.28
FRAME_TIME = 5 / 30


def symbol_weights(score):
    t = max(0.0, min(1.0, (score - 20) / 80))
    return tuple(a + t * (b-a) for a, b in zip(
        (0.70, 0.20, 0.05, 0.05), (0.40, 0.30, 0.20, 0.10)))


@dataclass
class Ghost:
    start: tuple
    target: tuple
    runes: list
    flip: bool = False
    progress: float = 0.0
    age: float = 0.0
    vanish_age: float = 0.0
    state: str = 'active'
    hit_age: float = math.inf
    hit_rune: str | None = None
    hit_count: int = 0

    @property
    def position(self):
        x = self.start[0] + (self.target[0]-self.start[0])*self.progress
        y = self.start[1] + (self.target[1]-self.start[1])*self.progress
        y += 18 * math.sin(math.tau * 0.75 * self.age) * (1-self.progress)
        return x, y

    def consecutive_hits(self, rune):
        if self.state != 'active':
            return 0
        count = 0
        for pending in self.runes:
            if pending != rune:
                break
            count += 1
        return count

    def hit(self, rune):
        count = self.consecutive_hits(rune)
        if not count:
            return 0
        del self.runes[:count]
        self.hit_age = 0.0
        self.hit_rune = rune
        self.hit_count = count
        if not self.runes:
            self.state = 'defeated'
        return count

    def update(self, dt, score, speed_factor=1.0):
        self.hit_age += dt
        if self.state == 'active':
            self.age += dt * speed_factor
            # Adaptación a pantalla de 960 px; velocidad limitada para jugabilidad.
            self.progress = min(1.0, self.progress + min(MAX_SPEED, BASE_SPEED + SCORE_SPEED_GAIN*score)*dt*speed_factor)
            if math.dist(self.position, self.target) <= 38 or self.progress >= 1:
                self.state = 'collision'
                return True
        else:
            self.vanish_age += dt
        return False

    @property
    def expired(self):
        return self.state != 'active' and self.vanish_age >= FRAME_TIME * (3 if self.state == 'defeated' else 5)

    @property
    def vanish_index(self):
        start = 2 if self.state == 'defeated' else 0
        return min(4, start + int(self.vanish_age / FRAME_TIME))


class EnemySystem:
    def __init__(self, width, top, floor, target, rng=None):
        self.width, self.top, self.floor = width, top, floor
        self.target = target
        self.rng = rng if rng is not None else random.Random()
        self.ghosts = []
        self.spawn_timer = 2.0
        self.removed = 0

    def spawn(self, score):
        left = self.rng.choice((True, False))
        x = -40 if left else self.width + 40
        y = self.rng.randint(self.top + 65, self.floor - 10)
        count = self.rng.choices((1,2,3,4), weights=symbol_weights(score))[0]
        ghost = Ghost((x,y), self.target, self.rng.choices(RUNES,k=count), left)
        self.ghosts.append(ghost)
        return ghost

    def cast(self, rune):
        hits = defeated = 0
        self.last_targets = 0
        for ghost in self.ghosts:
            count = ghost.hit(rune)
            if count:
                hits += count
                self.last_targets += 1
                defeated += ghost.state == 'defeated'
        # Bono simultáneo del PICO-8, aplicado una vez por hechizo.
        return hits, defeated, defeated * (2 if defeated > 1 else 1)

    def update(self, dt, score, speed_factor=1.0):
        collisions = sum(g.update(dt, score, speed_factor) for g in self.ghosts)
        old = len(self.ghosts)
        self.ghosts = [g for g in self.ghosts if not g.expired]
        self.removed += old - len(self.ghosts)
        self.spawn_timer -= dt
        if self.spawn_timer <= 0 and len(self.ghosts) < MAX_GHOSTS:
            self.spawn(score)
            self.spawn_timer = max(0.9, 2.0 - self.removed * 0.10)
        return collisions
