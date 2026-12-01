"""Pantallas de navegación, independientes del combate y del reconocedor."""
import pygame
from . import settings as cfg
from . import palette as pal
from .art import PixelFont, frame


class Menus:
    def __init__(self, game):
        self.game = game
        self.title = PixelFont(54, True)
        self.body = PixelFont(18)
        self.button_font = PixelFont(24, True)

    def state(self):
        g = self.game
        if g.scene != 'play':
            return g.scene
        return 'defeat' if g.lives == 0 else 'pause'

    def buttons(self, state):
        g = self.game
        on = lambda x: 'ON' if x else 'OFF'
        entries = {
            'menu': [('play','JUGAR'), ('options','OPCIONES'), ('credits','CRÉDITOS'), ('help','CÓMO JUGAR')],
            'pause': [('resume','CONTINUAR'), ('menu','VOLVER AL MENÚ'), ('exit','SALIR DEL JUEGO')],
            'defeat': [('play','VOLVER A JUGAR'), ('menu','MENÚ PRINCIPAL')],
            'help': [('tutorial','PRACTICAR RUNAS'), ('menu','VOLVER')],
            'options': [('sfx',f'EFECTOS: {on(g.audio.enabled)}'), ('music',f'MÚSICA: {on(g.audio.music_enabled)}'), ('assist',f'ASISTENTE: {on(g.assistance)}'), ('menu','VOLVER')],
            'credits': [('menu','VOLVER')],
        }[state]
        if state == 'menu':
            return [(a,l,pygame.Rect(320,320+i*72,320,56) if i<3 else pygame.Rect(365,620,230,36)) for i,(a,l) in enumerate(entries)]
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
        surface=(font or self.body).render(text,False,color or cfg.CREAM)
        self.game.screen.blit(surface,surface.get_rect(center=(cfg.WIDTH//2 if x is None else x,y)))

    def draw(self,state):
        g=self.game; screen=g.screen
        if state=='menu':
            cx=cfg.WIDTH//2
            pygame.draw.circle(screen,pal.DARK_PURPLE,(cx,166),120,8)
            for x in (cx-132,cx+132):
                pygame.draw.polygon(screen,pal.DARK_PURPLE,[(x,154),(x+12,166),(x,178),(x-12,166)],4)
            pygame.draw.rect(screen,pal.YELLOW,(cx-4,38,8,28))
            pygame.draw.rect(screen,pal.YELLOW,(cx-12,48,24,8))
            self.text('SIGIL',124,self.title)
            self.text('GUARD',194,self.title)
            self.text('EL ÚLTIMO GUARDIÁN DEL CRISTAL',684,g.small_font,pal.LIGHT_GRAY)
            cat=g.idle_frames[0]
            screen.blit(cat,cat.get_rect(midbottom=(135,600)))
        else:
            panel=pygame.Rect(cfg.WIDTH//2-315,48,630,620)
            frame(screen,panel,pal.LAVENDER,pal.BLACK)
            headings={'pause':'PAUSA','defeat':'FIN DE PARTIDA','help':'CÓMO JUGAR','options':'OPCIONES','credits':'CRÉDITOS'}
            self.text(headings[state],99,PixelFont(36,True))
        if state=='menu':
            pass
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
            self.text('Configura el audio y la asistencia.',180,color=cfg.GRAY)
        elif state=='credits':
            for i,line in enumerate(('Proyecto académico TAM / PDI','Ingeniería Electrónica','Universidad Nacional de Colombia','Adaptación del cartucho magic_pico_cat.p8','Cartucho original cedido por Daniel Guarín','Inspirado en Magic Cat Academy')):
                self.text(line,175+i*43,color=cfg.GRAY)
        mouse=pygame.mouse.get_pos()
        for action,label,rect in self.buttons(state):
            hover=rect.collidepoint(mouse)
            edge = pal.YELLOW if hover or (state=='menu' and action=='play') else pal.LAVENDER
            frame(screen,rect,edge,pal.DARK_PURPLE if hover else pal.DARK_BLUE,4)
            self.text(label,rect.centery,g.small_font if state=='menu' and action=='help' else self.button_font)
