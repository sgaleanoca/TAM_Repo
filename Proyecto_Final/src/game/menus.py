"""Pantallas de navegación, independientes del combate y del reconocedor."""
import pygame
from . import settings as cfg


class Menus:
    def __init__(self, game):
        self.game = game
        self.title = pygame.font.SysFont('monospace', 42, bold=True)
        self.body = pygame.font.SysFont('monospace', 17)
        self.button_font = pygame.font.SysFont('monospace', 20, bold=True)

    def state(self):
        g = self.game
        if g.scene != 'play':
            return g.scene
        return 'defeat' if g.lives == 0 else 'pause'

    def buttons(self, state):
        g = self.game
        on = lambda x: 'ON' if x else 'OFF'
        entries = {
            'menu': [('play','JUGAR'), ('help','CÓMO JUGAR'), ('assist',f'ASISTENTE: {on(g.assistance)}'), ('options','OPCIONES'), ('credits','CRÉDITOS'), ('exit','SALIR')],
            'pause': [('resume','CONTINUAR'), ('menu','VOLVER AL MENÚ'), ('exit','SALIR DEL JUEGO')],
            'defeat': [('play','VOLVER A JUGAR'), ('menu','MENÚ PRINCIPAL')],
            'help': [('tutorial','PRACTICAR RUNAS'), ('menu','VOLVER')],
            'options': [('sfx',f'EFECTOS: {on(g.audio.enabled)}'), ('music',f'MÚSICA: {on(g.audio.music_enabled)}'), ('menu','VOLVER')],
            'credits': [('menu','VOLVER')],
        }[state]
        top = {'menu':238,'pause':285,'defeat':425,'help':490,'options':265,'credits':510}[state]
        return [(action,label,pygame.Rect(cfg.WIDTH//2-155,top+i*48,310,40)) for i,(action,label) in enumerate(entries)]

    def event(self,event):
        state=self.state()
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            for action,_,rect in self.buttons(state):
                if rect.collidepoint(event.pos):
                    return action
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return 'resume' if state == 'pause' else ('exit' if state == 'menu' else 'menu')
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return {'menu':'play','pause':'resume','defeat':'play'}.get(state)
            if event.key == pygame.K_r and state == 'defeat':
                return 'play'
        return None

    def text(self, text, y, font=None, color=None, x=None):
        surface=(font or self.body).render(text,True,color or cfg.CREAM)
        self.game.screen.blit(surface,surface.get_rect(center=(cfg.WIDTH//2 if x is None else x,y)))

    def draw(self,state):
        g=self.game; screen=g.screen
        overlay=pygame.Surface(screen.get_size(),pygame.SRCALPHA)
        overlay.fill((8,8,23,190 if state in ('pause','defeat') else 125))
        screen.blit(overlay,(0,0))
        panel=pygame.Rect(cfg.WIDTH//2-315,45,630,550)
        pygame.draw.rect(screen,(20,20,40),panel,border_radius=8)
        pygame.draw.rect(screen,cfg.BORDER,panel,2,border_radius=8)
        headings={'menu':'SIGIL GUARD','pause':'PAUSA','defeat':'FIN DE PARTIDA','help':'CÓMO JUGAR','options':'OPCIONES','credits':'CRÉDITOS'}
        self.text(headings[state],99,self.title)
        if state=='menu':
            # Recursos originales; el menú no crea una partida ni mueve enemigos.
            sprite=g.core_sprite
            screen.blit(sprite,sprite.get_rect(center=(cfg.WIDTH//2-67,174)))
            cat=g.idle_frames[0]
            screen.blit(cat,cat.get_rect(center=(cfg.WIDTH//2+57,174)))
            self.text('Defiende el castillo dibujando runas',221,color=cfg.GRAY)
        elif state=='pause':
            self.text('La partida está detenida',184,color=cfg.GRAY)
            self.text('Volver al menú finaliza la partida actual.',225,color=cfg.GRAY)
        elif state=='defeat':
            seconds=int(g.metrics.duration)
            self.text(f'PUNTUACIÓN  {g.score:04d}',170,self.button_font)
            self.text(f'Nivel alcanzado: {g.level}',222)
            self.text(f'Fantasmas eliminados: {g.metrics.counts["defeated"]}',260)
            self.text(f'Supervivencia: {seconds//60:02d}:{seconds%60:02d}',298)
            self.text('El castillo ha caído',355,color=cfg.GRAY)
        elif state=='help':
            for i,(rune,label) in enumerate(zip(('horizontal','vertical','wedge','vee'),('Horizontal','Vertical','Cuña','V'))):
                x=cfg.WIDTH//2-210+i*140
                icon=g.assets.runes[rune]
                screen.blit(icon,icon.get_rect(center=(x,172)))
                self.text(label,206,x=x)
            for i,line in enumerate(('Dibuja con el botón izquierdo del ratón.', 'Elimina las runas en orden, de izquierda a derecha.', 'Las runas iguales consecutivas caen juntas.', 'ESPACIO: pulso cuando el cristal esté cargado.', 'El escudo bloquea un daño con carga completa.', 'A: asistente   C: limpiar   ESC: pausa', 'M: efectos sonoros   N: música')):
                self.text(line,252+i*31,color=cfg.GRAY)
        elif state=='options':
            self.text('Configura el audio antes de jugar.',180,color=cfg.GRAY)
        elif state=='credits':
            for i,line in enumerate(('Proyecto académico TAM / PDI','Ingeniería Electrónica','Universidad Nacional de Colombia','Adaptación del cartucho magic_pico_cat.p8','Cartucho original cedido por su autor','Inspirado en Magic Cat Academy')):
                self.text(line,175+i*43,color=cfg.GRAY)
        mouse=pygame.mouse.get_pos()
        for action,label,rect in self.buttons(state):
            hover=rect.collidepoint(mouse)
            pygame.draw.rect(screen,(75,62,87) if hover else (32,32,57),rect,border_radius=4)
            pygame.draw.rect(screen,cfg.CREAM if hover else cfg.BORDER,rect,1,border_radius=4)
            self.text(label,rect.centery,self.button_font)
