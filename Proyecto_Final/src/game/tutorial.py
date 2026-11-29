"""Práctica aislada: mismo reconocedor y autorización, sin métricas de partida."""
import pygame
from . import settings as cfg
from .spells import authorize_spell
from .enemies import Ghost

RUNES = ('horizontal', 'vertical', 'wedge', 'vee')
LABELS = dict(zip(RUNES, ('Horizontal', 'Vertical', 'Cuña (∧)', 'V (∨)')))


class TutorialProgress:
    def __init__(self):
        self.index = 0
        self.ghost = Ghost((480, 220), (480, 220), ['horizontal', 'horizontal', 'vertical', 'vee'])

    @property
    def expected(self):
        if self.index < len(RUNES):
            return RUNES[self.index]
        return self.ghost.runes[0] if self.ghost.runes else None

    def accept(self, rune):
        if rune is None or rune != self.expected:
            return 0
        if self.index < len(RUNES):
            self.index += 1
            return 1
        return self.ghost.hit(rune)


class Tutorial:
    def __init__(self, game):
        self.game = game
        self.progress = TutorialProgress()
        self.area = pygame.Rect(195, 275, 570, 225)
        self.back = pygame.Rect(195, 535, 270, 42)
        self.next = pygame.Rect(495, 535, 270, 42)
        self.points = []
        self.drawing = False
        self.feedback = None
        self.message = 'Dibuja la runa indicada en el recuadro.'
        self.feedback_age = 0.0

    def cancel(self):
        self.drawing = False
        self.points = []

    def update(self, dt):
        self.feedback_age += dt
        if self.progress.ghost.state == 'defeated':
            self.progress.ghost.update(dt, 0)

    def submit(self, points):
        result = self.game.recognition.recognize(points)
        auth = authorize_spell(result['decision'], points)
        rune = auth.spell.rune if auth.spell else None
        self.feedback = (rune, points)
        self.feedback_age = 0.0
        if rune is None:
            self.message = 'Trazo no válido. Inténtalo de nuevo.'
            return
        hits = self.progress.accept(rune)
        if not hits:
            self.message = 'Runa válida, pero distinta de la solicitada.'
            return
        self.game.audio.cast(rune)
        if self.progress.expected is None:
            self.message = '¡Tutorial completado! Ya puedes jugar.'
        elif self.progress.index == 4:
            self.message = '¡Correcto! Elimina las runas del fantasma en orden.'
        else:
            self.message = '¡Correcto! Continúa con la siguiente runa.'

    def event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return 'help'
            if event.key == pygame.K_c:
                self.cancel(); self.feedback = None
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.progress.expected is None:
                return 'play'
        if event.type == pygame.WINDOWFOCUSLOST:
            self.cancel()
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.progress.expected is not None and self.area.collidepoint(event.pos):
                self.points = [event.pos]; self.drawing = True; self.feedback = None
        elif event.type == pygame.MOUSEMOTION and self.drawing:
            if not self.area.collidepoint(event.pos):
                self.cancel()
            elif event.pos != self.points[-1]:
                self.points.append(event.pos)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.drawing:
                points = self.points.copy(); self.cancel()
                if self.area.collidepoint(event.pos):
                    if event.pos != points[-1]: points.append(event.pos)
                    self.submit(points)
            elif self.back.collidepoint(event.pos):
                return 'help'
            elif self.next.collidepoint(event.pos):
                return 'play' if self.progress.expected is None else 'tutorial'
        return None

    def draw(self):
        g = self.game; s = g.screen; m = g.menus
        overlay = pygame.Surface(s.get_size(), pygame.SRCALPHA)
        overlay.fill((8, 8, 23, 125)); s.blit(overlay, (0, 0))
        panel = pygame.Rect(165, 45, 630, 550)
        pygame.draw.rect(s, (20,20,40), panel, border_radius=8)
        pygame.draw.rect(s, cfg.BORDER, panel, 2, border_radius=8)
        m.text('TUTORIAL', 82, m.title)
        p = self.progress; expected = p.expected
        m.text(f'RUNAS  {min(p.index+1,4)}/4' if p.index < 4 else ('COMBATE DE PRÁCTICA' if expected else 'PRÁCTICA COMPLETADA'), 125, color=cfg.GRAY)
        if p.index < 4:
            icon = g.assets.runes[expected]
            icon = pygame.transform.scale(icon, (icon.get_width()*2, icon.get_height()*2))
            s.blit(icon, icon.get_rect(center=(480,185)))
            m.text(LABELS[expected], 245, color=cfg.RUNE_COLORS[expected])
        else:
            ghost = p.ghost
            if not ghost.expired:
                sprite = g.assets.animations['ghost'][0] if ghost.state == 'active' else g.assets.animations['ghost_vanish'][ghost.vanish_index]
                s.blit(sprite, sprite.get_rect(center=(480,220)))
            icons = [g.assets.runes[r] for r in ghost.runes]
            total = sum(i.get_width() for i in icons) + 6*max(0,len(icons)-1)
            x = 480-total//2
            for i, icon in enumerate(icons):
                s.blit(icon, (x,151))
                if i == 0: pygame.draw.line(s,cfg.CREAM,(x,151+icon.get_height()),(x+icon.get_width(),151+icon.get_height()),2)
                x += icon.get_width()+6
            if expected: m.text('Dibuja el primer símbolo pendiente.', 258, color=cfg.GRAY)
        pygame.draw.rect(s, (12,12,28), self.area, border_radius=5)
        pygame.draw.rect(s, cfg.BORDER, self.area, 1, border_radius=5)
        old_clip=s.get_clip(); s.set_clip(self.area)
        if self.drawing:
            g.draw_trace(self.points,cfg.WHITE)
        elif self.feedback and self.feedback_age < 0.8:
            rune,points=self.feedback
            if rune:
                xs,ys=zip(*points); center=((min(xs)+max(xs))//2,(min(ys)+max(ys))//2)
                icon=g.assets.runes[rune]; factor=max(2,min(5,round(max(max(xs)-min(xs),max(ys)-min(ys))/max(icon.get_size()))))
                icon=pygame.transform.scale(icon,(icon.get_width()*factor,icon.get_height()*factor)); s.blit(icon,icon.get_rect(center=center))
            else: g.draw_trace(points,cfg.RED)
        elif expected is None:
            m.text('¡Bien hecho!', 385, m.button_font)
        s.set_clip(old_clip)
        m.text(self.message, 517, g.small_font, cfg.CREAM)
        for rect,label in ((self.back,'VOLVER'),(self.next,'JUGAR' if expected is None else 'REINICIAR TUTORIAL')):
            hover=rect.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(s,(75,62,87) if hover else (32,32,57),rect,border_radius=4)
            pygame.draw.rect(s,cfg.CREAM if hover else cfg.BORDER,rect,1,border_radius=4)
            m.text(label,rect.centery,m.button_font,x=rect.centerx)
