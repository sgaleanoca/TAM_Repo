"""Reserva arcana compartida; lógica independiente de Pygame."""
import math
from . import settings as cfg

class ArcaneCore:
    def __init__(self):
        self.energy = 0
        self.auto_shield = cfg.CORE_AUTO_SHIELD
        self.pulse_until = 0.0
        self.charge_at = self.shield_at = self.pulse_at = self.damage_at = -math.inf

    @property
    def ready(self):
        return self.energy >= 100

    def charge(self, hits, defeated, now):
        before = self.energy
        self.energy = min(100, self.energy + cfg.CORE_HIT_ENERGY*hits + cfg.CORE_KILL_ENERGY*defeated)
        if self.energy > before:
            self.charge_at = now

    def pulse_active(self, now):
        return now < self.pulse_until

    def activate_pulse(self, now):
        if not self.ready or self.pulse_active(now):
            return False
        self.energy = 0
        self.pulse_at = now
        self.pulse_until = now + cfg.CORE_PULSE_DURATION
        return True

    def absorb(self, now):
        if not self.auto_shield or not self.ready:
            return False
        self.energy = 0
        self.shield_at = now
        return True

    def speed_factor(self, now):
        return cfg.CORE_SLOW_FACTOR if self.pulse_active(now) else 1.0


def draw_arcane_core(screen, sprite, glow, core, lives, now, defeat_age=0):
    import pygame
    x = cfg.CORE_X
    y = cfg.CORE_Y + round(cfg.CORE_FLOAT_AMPLITUDE * math.sin(math.tau*now/cfg.CORE_FLOAT_PERIOD))
    if lives == 0:
        if defeat_age < 1.2:
            for i in range(12):
                a = i*math.tau/12
                r = 15+defeat_age*65
                color = tuple(round(v*max(0,1-defeat_age/1.2)) for v in (255,205,105))
                pygame.draw.rect(screen, color, (round(x+r*math.cos(a)),round(y+r*math.sin(a)+35*defeat_age**2),5,5))
        return
    damage_age = now-core.damage_at
    if damage_age < .35:
        x += round(4*math.sin(damage_age*90)*(1-damage_age/.35))
    brightness = .38+.62*lives/cfg.INITIAL_LIVES
    if lives == 1:
        brightness *= .9+.1*math.sin(now*5)
    light = glow.copy()
    light.set_alpha(round(255*brightness))
    screen.blit(light, light.get_rect(center=(x,y+cfg.CORE_GLOW_OFFSET)))
    crystal = sprite.copy()
    crystal.fill((round(255*brightness),)*3+(255,), special_flags=pygame.BLEND_RGBA_MULT)
    # Grietas dentro de las facetas del sprite original, en coordenadas 20x30.
    cracks = [[(5,9),(9,13),(7,17),(11,21)],[(15,9),(11,13),(14,17),(11,21)],[(10,3),(9,8),(11,13)],[(11,21),(9,24),(10,27)]]
    for crack in cracks[:cfg.INITIAL_LIVES-lives]:
        pygame.draw.lines(crystal,(64,40,37),False,[(a*cfg.CORE_SCALE,b*cfg.CORE_SCALE) for a,b in crack],2)
    if now-core.charge_at < .25:
        crystal.fill((25,18,6,0),special_flags=pygame.BLEND_RGBA_ADD)
    screen.blit(crystal,crystal.get_rect(center=(x,y)))
    # Anillo delgado: energía, no salud. El cuerpo conserva su silueta original.
    radius = max(sprite.get_size())//2+5
    rect = pygame.Rect(x-radius,y-radius,2*radius,2*radius)
    pygame.draw.circle(screen,(83,73,65),(x,y),radius,2)
    if core.energy:
        color = (255,235,155) if core.ready else (219,175,85)
        if core.ready:
            pygame.draw.circle(screen,color,(x,y),radius,3)
        else:
            pygame.draw.arc(screen,color,rect,math.pi/2-core.energy/100*math.tau,math.pi/2,3)
    if core.ready:
        for i in range(6):
            a=now*.8+i*math.tau/6
            pygame.draw.rect(screen,(255,224,139),(round(x+(radius+7)*math.cos(a)),round(y+(radius+7)*math.sin(a)),3,3))
    # Ondas detrás de enemigos y trazos; sin modificar sus colisiones.
    for event_at,duration,color,origin in [(core.shield_at,.6,(125,200,255),(cfg.PLAYER_X,cfg.PLAYER_Y)),(core.pulse_at,.8,(255,211,115),(x,y))]:
        age=now-event_at
        if 0 <= age < duration:
            overlay=pygame.Surface(screen.get_size(),pygame.SRCALPHA)
            alpha=round(180*(1-age/duration))
            r=round(55+age/duration*(20 if duration==.6 else 490))
            pygame.draw.circle(overlay,(*color,alpha),origin,r,3)
            screen.blit(overlay,(0,0))
