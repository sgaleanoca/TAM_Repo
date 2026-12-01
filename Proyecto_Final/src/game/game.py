
import math
import random

import pygame

from . import settings as cfg
from . import palette as pal
from .assets import AssetManager
from .recognition import GameRecognition
from .spells import authorize_spell
from .enemies import EnemySystem, HIT_FLASH_DURATION
from .assistant import ContextAssistant, Advice
from .audio import GameAudio
from .metrics import MatchMetrics
from .core import ArcaneCore, draw_arcane_core
from .menus import Menus
from .tutorial import Tutorial
from .art import PixelFont, scenery, flames, frame


class Game:

    def __init__(self):

        pygame.init()

        self.screen = pygame.display.set_mode(
            (cfg.WIDTH, cfg.HEIGHT)
        )

        pygame.display.set_caption(cfg.TITLE)

        self.clock = pygame.time.Clock()

        self.running = True
        self.paused = False
        self.visual_time = 0.0

        self.lives = cfg.INITIAL_LIVES
        self.score = cfg.INITIAL_SCORE
        self.level = cfg.INITIAL_LEVEL

        self.assistance = cfg.ASSISTANCE_ENABLED

        # Recursos graficos
        self.assets = AssetManager()
        self.assets.load_all()
        self.audio = GameAudio()

        # Recursos visuales procedurales, preparados una sola vez.
        self.core_sprite = self.create_core_sprite()
        self.core_glow = self.create_core_glow()
        self.idle_frames = self.assets.animations["cat_idle"]
        if len(self.idle_frames) != len(cfg.IDLE_FRAME_DURATIONS):
            raise ValueError("Se esperaban cuatro fotogramas de reposo")

        # Captura en coordenadas de pantalla, separada de los sprites.
        self.recognition = GameRecognition()
        self.points = []
        self.drawing = False
        self.draw_started = 0.0
        self.spell = None
        self.spell_started = 0.0
        self.feedback = None
        self.feedback_started = 0.0
        self.assistant_message = "Dibuja una runa"
        self.last_result = None
        self.match_seed = None
        self.reset_enemies()
        self.metrics = None
        self.scene = "menu"

        # Tipografia
        self.font = PixelFont(22, bold=True)

        self.small_font = PixelFont(16)

        self.assistant_font = PixelFont(18)

        self.play_background = self.create_play_background()
        self.player_outlines = {}
        self.menu_background = scenery(True)
        self.menus = Menus(self)
        self.tutorial = None

    # ==============================================
    # 1. EVENTOS
    # ==============================================

    def reset_enemies(self):
        self.core = ArcaneCore()
        self.enemies = EnemySystem(cfg.WIDTH, cfg.PLAY_TOP, cfg.FLOOR_Y,
                                   (cfg.PLAYER_X, cfg.PLAYER_Y),
                                   rng=random.Random(self.match_seed))
        self.hurt_until = 0.0
        self.defeat_age = 0.0
        self.coach = ContextAssistant()
        self.advice = Advice("")

    def restart(self):
        self.finish_match("restart")
        self.scene = "play"
        self.visual_time = 0.0
        self.audio.stop()
        self.lives = cfg.INITIAL_LIVES
        self.score = cfg.INITIAL_SCORE
        self.level = cfg.INITIAL_LEVEL
        self.paused = False
        self.cancel_stroke()
        self.feedback = self.spell = self.last_result = None
        self.assistant_message = "Dibuja una runa"
        self.match_seed = (random.SystemRandom().getrandbits(32)
                           if cfg.MATCH_SEED is None else int(cfg.MATCH_SEED))
        self.reset_enemies()
        self.metrics = MatchMetrics(cfg.ROOT / "datasets" / "matches", self.assistance,
                                    seed=self.match_seed)

    def finish_match(self, reason):
        if self.metrics is not None:
            self.metrics.finish(reason, self.score, self.level, self.lives)

    def return_menu(self):
        self.finish_match("abandoned")
        self.metrics = None
        self.scene = "menu"
        self.paused = False
        self.cancel_stroke()
        self.audio.stop()

    def menu_action(self, action):
        if action == "play":
            self.restart()
        elif action == "menu":
            self.return_menu()
        elif action == "resume":
            self.paused = False
        elif action == "assist":
            self.assistance = not self.assistance
        elif action == "sfx":
            self.audio.toggle()
        elif action == "music":
            self.audio.toggle_music()
        elif action == "exit":
            self.running = False
        elif action == "tutorial":
            self.tutorial = Tutorial(self)
            self.scene = "tutorial"
        elif action in ("help", "options", "credits"):
            self.scene = action

    def cancel_stroke(self):
        self.drawing = False
        self.points.clear()

    def can_draw(self, pos):
        area = pygame.Rect(cfg.PLAY_LEFT, cfg.PLAY_TOP,
                           cfg.PLAY_WIDTH, cfg.PLAY_HEIGHT)
        panel = pygame.Rect(cfg.ASSISTANT_X, cfg.ASSISTANT_Y,
                            cfg.ASSISTANT_WIDTH, cfg.ASSISTANT_HEIGHT)
        return area.collidepoint(pos) and pos[1] < cfg.CONTROLS_Y - 18 and not (
            panel.collidepoint(pos))

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                break
            # Audio global: también funciona en menú, tutorial y pausa.
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_m, pygame.K_n):
                if event.key == pygame.K_m:
                    self.audio.toggle()
                else:
                    self.audio.toggle_music()
                continue
            if self.scene == "tutorial":
                action = self.tutorial.event(event)
                if action:
                    self.menu_action(action)
                continue
            if self.scene != "play" or self.paused or self.lives == 0:
                if self.scene == "play" and self.lives == 0 and self.defeat_age < 1.2:
                    continue
                action = self.menus.event(event)
                if action:
                    self.menu_action(action)
                continue
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.paused = not self.paused
                    if self.paused:
                        self.audio.stop()
                    self.cancel_stroke()
                elif event.key == pygame.K_r and self.lives == 0:
                    self.restart()
                elif event.key == pygame.K_a:
                    self.assistance = not self.assistance
                    self.metrics.toggle(self.assistance)
                elif event.key == pygame.K_SPACE and not self.paused and self.lives > 0:
                    if self.core.activate_pulse(self.visual_time):
                        self.metrics.core_event('pulse', self.core.energy, self.advice.action == 'pulse')
                elif event.key == pygame.K_c:
                    self.cancel_stroke()
                    self.feedback = None
                continue
            if event.type == pygame.WINDOWFOCUSLOST:
                self.cancel_stroke()
            if self.paused or self.lives == 0:
                continue
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.can_draw(event.pos):
                    self.points = [event.pos]
                    self.drawing = True
                    self.draw_started = self.visual_time
                    self.feedback = None
            elif event.type == pygame.MOUSEMOTION and self.drawing:
                if not self.can_draw(event.pos):
                    self.cancel_stroke()
                elif event.pos != self.points[-1]:
                    self.points.append(event.pos)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.drawing:
                if not self.can_draw(event.pos):
                    self.cancel_stroke()
                    continue
                if event.pos != self.points[-1]:
                    self.points.append(event.pos)
                points = self.points.copy()
                self.cancel_stroke()
                self.finish_stroke(points)

    def finish_stroke(self, points):
        # CNN + OLS decide; las reglas del juego autorizan el hechizo.
        result = self.recognition.recognize(points)
        self.last_result = result
        decision = result['decision']
        authorization = authorize_spell(decision, points)
        spell = authorization.spell
        result['spell_authorization'] = {
            'authorized': spell is not None,
            'reason': authorization.reason,
            'closure_ratio': authorization.closure_ratio,
            'rune': spell.rune if spell else None,
        }
        self.feedback_started = self.visual_time
        self.feedback = (spell, points)
        if spell is not None:
            self.spell = spell
            self.spell_started = self.visual_time
            # Registrar las secuencias antes de aplicar el hechizo.
            pending = [tuple(g.runes) for g in self.enemies.ghosts
                       if g.state == 'active' and g.runes]
            hits, defeated, points_awarded = self.enemies.cast(spell.rune)
            self.core.charge(hits, defeated, self.visual_time)
            self.audio.cast(spell.rune)
            self.assistant_message = (
                f"{spell.rune}: {hits} runa(s) eliminada(s)"
                if hits else f"{spell.rune}: sin objetivos compatibles"
            )
            result['pending_before_cast'] = pending
            print(f"Runas pendientes antes del ataque: {pending}")
            self.score += points_awarded
            self.level = 1 + self.score // 20
            result['combat'] = {'hits': hits, 'targets': self.enemies.last_targets, 'defeated': defeated, 'score_delta': points_awarded, 'core_energy': self.core.energy}
            print(f"Combate: {hits} runas eliminadas | {self.enemies.last_targets} afectados | {defeated} eliminados | +{points_awarded} puntos")
        else:
            # Un rechazo nuevo no cancela el efecto visual de un hechizo previo.
            self.assistant_message = authorization.reason
        self.coach.observe(spell is not None, authorization.reason,
                           spell.rune if spell else None, hits if spell else 0,
                           self.visual_time)
        self.metrics.stroke(result, self.advice.rune)
        prediction = result['prediction'] or {}
        closure = authorization.closure_ratio
        closure_text = f'{closure:.4f}' if closure is not None else 'N/A' 
        print(f"Candidata: {prediction.get('class_name')} | "
              f"CNN+OLS aceptada: {decision['accepted']} | {decision['reason']} | "
              f"Cierre: {closure_text} | Regla: {authorization.reason} | "
              f"Hechizo: {spell.rune if spell else None} | "
              f"Latencia: {result['latency_ms']:.2f} ms | "
              f"Escala: {result['capture_scale']:.3f}")

    def draw_stroke(self):
        if self.drawing:
            self.draw_trace(self.points, cfg.WHITE)
            return
        if self.feedback is None:
            return
        spell, points = self.feedback
        elapsed = self.visual_time - self.feedback_started
        if elapsed >= 0.45:
            self.feedback = None
            return
        if spell is None:
            self.draw_trace(points, cfg.RED)
            return
        # Mostrar el PNG original centrado donde se dibujo, no en el gato.
        xs, ys = zip(*points)
        center = ((min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2)
        sprite = self.assets.runes[spell.rune]
        # Escalado entero, con tamaño acotado para no tapar la escena.
        extent = max(max(xs) - min(xs), max(ys) - min(ys))
        factor = max(2, min(7, round(extent / max(sprite.get_size()))))
        sprite = pygame.transform.scale(sprite, (sprite.get_width() * factor,
                                                 sprite.get_height() * factor))
        # Binary visibility avoids off-palette alpha blending.
        self.screen.blit(sprite, sprite.get_rect(center=center))

    def draw_trace(self, points, color):
        for a, b in zip(points, points[1:]):
            pygame.draw.line(self.screen, color, a, b, 8)
        for point in points:
            pygame.draw.circle(self.screen, color, point, 4)

    # ==============================================
    # 2. ESCENARIO
    # ==============================================

    @staticmethod
    def create_play_background():
        """Reduce los acentos del escenario sin alterar el menu ni sus assets."""
        background = scenery(False).convert()
        with pygame.PixelArray(background) as pixels:
            for source, target in cfg.PLAY_BACKGROUND_REMAP:
                pixels.replace(source, target)
        return background

    def player_outline(self, sprite):
        """Silueta opaca derivada del canal alfa; cache por fotograma."""
        key = id(sprite)
        if key not in self.player_outlines:
            mask = pygame.mask.from_surface(sprite)
            silhouette = pygame.Surface(sprite.get_size(), pygame.SRCALPHA)
            mask.to_surface(surface=silhouette,
                            setcolor=(*cfg.PLAYER_OUTLINE_COLOR, 255),
                            unsetcolor=(0, 0, 0, 0))
            self.player_outlines[key] = silhouette
        return self.player_outlines[key]

    def draw_background(self):
        menu = self.scene != "play"
        self.screen.blit(self.menu_background if menu else self.play_background, (0, 0))
        flames(self.screen, menu, pygame.time.get_ticks()/1000 if menu else self.visual_time)

    # ==============================================
    # 4. PERSONAJE
    # ==============================================

    @staticmethod
    def create_core_sprite():
        """Cristal facetado en una superficie pixel art de 20 x 30."""
        image = pygame.Surface((20, 30), pygame.SRCALPHA)
        shape = [(10, 0), (19, 9), (17, 20), (10, 29), (3, 20), (1, 9)]
        pygame.draw.polygon(image, pal.BROWN, shape)
        pygame.draw.polygon(image, pal.PEACH, [(10, 2), (3, 10), (10, 13), (14, 9)])
        pygame.draw.polygon(image, pal.ORANGE, [(10, 2), (17, 10), (14, 9)])
        pygame.draw.polygon(image, pal.YELLOW, [(3, 10), (10, 13), (10, 26), (5, 19)])
        pygame.draw.polygon(image, pal.BROWN, [(10, 13), (17, 10), (15, 19), (10, 26)])
        pygame.draw.polygon(image, pal.WHITE, [(10, 2), (8, 10), (10, 13), (12, 9)])
        pygame.draw.line(image, pal.PEACH, (10, 13), (10, 25))
        return pygame.transform.scale(image, (20 * cfg.CORE_SCALE, 30 * cfg.CORE_SCALE))

    @staticmethod
    def create_core_glow():
        """Resplandor suave, calculado una vez y reutilizado por fotograma."""
        radius = cfg.CORE_GLOW_RADIUS
        glow = pygame.Surface((2 * radius + 1, 2 * radius + 1), pygame.SRCALPHA)
        # Kept for API compatibility; no translucent glow.
        return glow

    def draw_core(self):
        draw_arcane_core(self.screen, self.core_sprite, self.core_glow,
                         self.core, self.lives, self.visual_time, self.defeat_age)

    def draw_player(self):

        # Seleccionar fotograma segun el tiempo de juego acumulado.
        phase = self.visual_time % sum(cfg.IDLE_FRAME_DURATIONS)
        index = len(self.idle_frames) - 1
        for i, duration in enumerate(cfg.IDLE_FRAME_DURATIONS):
            if phase < duration:
                index = i
                break
            phase -= duration

        sprite = self.idle_frames[index]
        # El hechizo ya se aplico en finish_stroke. Su animacion es visual
        # y tiene prioridad para no ocultar la confirmacion del lanzamiento.
        if self.spell is not None:
            elapsed = self.visual_time - self.spell_started
            if elapsed >= 20 / 30:
                self.spell = None

        if self.spell is not None:
            elapsed = max(0.0, self.visual_time - self.spell_started)
            frames = self.assets.animations[self.spell.animation]
            sprite = frames[min(len(frames) - 1, int(elapsed * 3))]
        elif self.visual_time < self.hurt_until:
            sprite = self.assets.animations["cat_hurt"][0]
        elif self.drawing:
            frames = self.assets.animations["cat_attack"]
            sprite = frames[int((self.visual_time - self.draw_started) * 3) % len(frames)]

        shadow = pygame.Rect(
            0, 0, 76, 15
        )

        shadow.center = (
            cfg.PLAYER_X,
            cfg.PLAYER_Y + 38
        )

        pygame.draw.ellipse(
            self.screen,
            pal.BLACK,
            shadow
        )

        rect = sprite.get_rect(
            center=(
                cfg.PLAYER_X,
                cfg.PLAYER_Y
            )
        )

        # Contorno exterior pixelado; se aplica a todos los fotogramas.
        outline = self.player_outline(sprite)
        width = cfg.PLAYER_OUTLINE_WIDTH
        for dx, dy in ((-width, 0), (width, 0), (0, -width), (0, width)):
            self.screen.blit(outline, rect.move(dx, dy))
        self.screen.blit(sprite, rect)

    # ==============================================
    # 5. HUD SUPERIOR
    # ==============================================

    def draw_hud(self):

        pygame.draw.rect(
            self.screen,
            cfg.HUD_BACKGROUND,
            (
                cfg.MARGIN,
                cfg.MARGIN,
                cfg.PLAY_WIDTH,
                cfg.HUD_HEIGHT
            )
        )

        music = ("ON" if self.audio.music_enabled else "OFF") if self.audio.music_available else "N/D"
        sfx = ("ON" if self.audio.enabled else "OFF") if self.audio.sounds else "N/D"
        audio_text = self.small_font.render(f"[M] SFX: {sfx}   [N] MUSICA: {music}", False, cfg.GRAY)
        self.screen.blit(audio_text, audio_text.get_rect(center=(cfg.WIDTH // 2, cfg.HUD_HEIGHT // 2)))

        full = self.assets.hud["heart_full"]
        empty = self.assets.hud["heart_empty"]

        spacing = full.get_width() + 16

        for i in range(cfg.INITIAL_LIVES):

            sprite = (
                full
                if i < self.lives
                else empty
            )

            self.screen.blit(
                sprite,
                (
                    cfg.MARGIN + 22 + i * spacing,
                    cfg.MARGIN + 20
                )
            )

        score_text = self.font.render(
            f"SCORE {self.score:04d}",
            False,
            cfg.CREAM
        )

        score_rect = score_text.get_rect(
            topright=(
                cfg.WIDTH - cfg.MARGIN - 24,
                cfg.MARGIN + 10
            )
        )

        self.screen.blit(
            score_text,
            score_rect
        )

        level_text = self.small_font.render(
            f"NIVEL {self.level:02d}",
            False,
            cfg.GRAY
        )

        level_rect = level_text.get_rect(
            topright=(
                cfg.WIDTH - cfg.MARGIN - 24,
                cfg.MARGIN + 42
            )
        )

        self.screen.blit(
            level_text,
            level_rect
        )

    # ==============================================
    # 6. PANEL FLOTANTE DEL ASISTENTE
    # ==============================================

    def draw_assistant(self):

        if not self.assistance:
            return

        rect = pygame.Rect(
            cfg.ASSISTANT_X,
            cfg.ASSISTANT_Y,
            cfg.ASSISTANT_WIDTH,
            cfg.ASSISTANT_HEIGHT
        )

        pygame.draw.rect(
            self.screen,
            cfg.PANEL,
            rect,
            border_radius=0
        )

        pygame.draw.rect(
            self.screen,
            cfg.BORDER,
            rect,
            width=1,
            border_radius=0
        )

        # Mensaje provisional
        text = self.assistant_font.render(
            self.advice.message,
            False,
            cfg.CREAM
        )

        self.screen.blit(
            text,
            text.get_rect(center=rect.center)
        )

    # ==============================================
    # 7. CONTROLES INFERIORES
    # ==============================================

    def draw_controls(self):

        state = (
            "ON"
            if self.assistance
            else "OFF"
        )

        left = self.small_font.render(
            f"[A] ASISTENCIA: {state}",
            False,
            cfg.GRAY
        )

        right = self.small_font.render(
            "[ESC] PAUSA",
            False,
            cfg.GRAY
        )

        self.screen.blit(
            left,
            left.get_rect(
                bottomleft=(
                    cfg.MARGIN + 20,
                    cfg.CONTROLS_Y
                )
            )
        )

        self.screen.blit(
            right,
            right.get_rect(
                bottomright=(
                    cfg.WIDTH - cfg.MARGIN - 20,
                    cfg.CONTROLS_Y
                )
            )
        )

    # ==============================================
    # 8. PAUSA
    # ==============================================

    def draw_pause(self):
        self.menus.draw("pause")

    # ==============================================
    # 9. RENDERIZACION
    # ==============================================

    def update_enemies(self, dt):
        collisions = self.enemies.update(dt, self.score, self.core.speed_factor(self.visual_time))
        if collisions and self.visual_time >= self.hurt_until:
            self.hurt_until = self.visual_time + 0.75
            if self.core.absorb(self.visual_time):
                self.metrics.core_event('shield', self.core.energy)
                return
            self.lives = max(0, self.lives - 1)
            self.core.damage_at = self.visual_time
            self.metrics.damage(self.lives)
            if self.lives == 0:
                self.metrics.finish("game_over", self.score, self.level, self.lives)
                self.cancel_stroke()
                self.feedback = self.spell = None

    def draw_enemies(self):
        for ghost in self.enemies.ghosts:
            if ghost.state == 'active':
                sprite = self.assets.animations['ghost'][0]
            else:
                sprite = self.assets.animations['ghost_vanish'][ghost.vanish_index]
            if ghost.flip:
                sprite = pygame.transform.flip(sprite, True, False)
            rect = sprite.get_rect(center=tuple(round(v) for v in ghost.position))
            self.screen.blit(sprite, rect)
            if ghost.hit_age < HIT_FLASH_DURATION and ghost.hit_rune:
                t = ghost.hit_age / HIT_FLASH_DURATION
                color = cfg.RUNE_COLORS[ghost.hit_rune]
                radius = round(max(rect.width, rect.height) * (0.5 + 0.28*t))
                pygame.draw.circle(self.screen, color, rect.center, radius, max(1, round(3*(1-t))))
                if ghost.hit_count > 1:
                    label = self.small_font.render(f"x{ghost.hit_count}", False, color)
                    self.screen.blit(label, label.get_rect(midtop=(rect.centerx, rect.bottom + 3)))
            if ghost.state == 'active' and ghost.runes and rect.right > 0 and rect.left < cfg.WIDTH:
                if self.assistance and self.advice.rune == ghost.runes[0] and 0 <= ghost.position[0] < cfg.WIDTH and cfg.PLAY_TOP <= ghost.position[1] < cfg.HEIGHT:
                    pygame.draw.circle(self.screen, cfg.RUNE_COLORS[self.advice.rune], rect.center, max(rect.width, rect.height)//2 + 6, 2)
                icons = [self.assets.runes[r] for r in ghost.runes]
                total = sum(i.get_width() for i in icons) + 4*(len(icons)-1)
                x = max(6, min(cfg.WIDTH - total - 6, rect.centerx - total//2))
                height = max(icon.get_height() for icon in icons)
                y = max(cfg.PLAY_TOP + 6, rect.top - height - 6)
                panel = pygame.Rect(x-4, y-3, total+8, height+7)
                pygame.draw.rect(self.screen, cfg.PANEL, panel, border_radius=0)
                pygame.draw.rect(self.screen, cfg.BORDER, panel, 1, border_radius=0)
                for i, icon in enumerate(icons):
                    self.screen.blit(icon, (x, y))
                    if i == 0 and self.assistance:
                        # Subrayado discreto: este es el siguiente simbolo.
                        pygame.draw.line(self.screen, cfg.CREAM,
                                         (x, y + icon.get_height()),
                                         (x + icon.get_width() - 1, y + icon.get_height()), 2)
                    x += icon.get_width() + 4

    def draw_core_notice(self):
        """Confirmacion de combate independiente del asistente contextual."""
        age = self.visual_time - self.core.shield_at
        duration = cfg.CORE_SHIELD_NOTICE_DURATION
        if not self.lives or not 0 <= age < duration:
            return
        alpha = round(255 * min(1.0, (duration - age) / 0.35))
        text = self.assistant_font.render("DAÑO BLOQUEADO", False, pal.BLUE)
        shadow = self.assistant_font.render("DAÑO BLOQUEADO", False, pal.BLACK)
        if alpha < 80:
            return
        rect = text.get_rect(center=(cfg.PLAYER_X, cfg.FLOOR_Y + 32 - round(8 * age / duration)))
        self.screen.blit(shadow, rect.move(1, 2))
        self.screen.blit(text, rect)

    def draw_game_over(self):
        self.menus.draw("defeat")

    def render(self):
        if self.scene != "play":
            self.draw_background()
            if self.scene == "tutorial":
                self.tutorial.draw()
            else:
                self.menus.draw(self.scene)
            pygame.display.flip()
            return

        self.advice = self.coach.advise(
            self.enemies.ghosts, self.lives, (cfg.PLAYER_X, cfg.PLAYER_Y),
            self.visual_time, cfg.WIDTH, cfg.PLAY_TOP, cfg.HEIGHT, self.core
        ) if self.assistance else Advice("")
        self.draw_background()
        self.draw_core()
        self.draw_player()
        self.draw_enemies()
        self.draw_core_notice()
        self.draw_stroke()
        self.draw_hud()
        self.draw_assistant()
        self.draw_controls()
        if self.lives > 0:
            hint = self.small_font.render("[ESPACIO] PULSO" + (" LISTO" if self.core.ready else ""), False,
                                          cfg.CREAM if self.core.ready else cfg.GRAY)
            self.screen.blit(hint, hint.get_rect(midbottom=(cfg.WIDTH//2, cfg.CONTROLS_Y)))

        if self.lives == 0 and self.defeat_age >= 1.2:
            self.draw_game_over()
        elif self.paused:
            self.draw_pause()

        pygame.display.flip()

    # ==============================================
    # 10. BUCLE PRINCIPAL
    # ==============================================

    def run(self):

        try:

            while self.running:

                dt = self.clock.tick(cfg.FPS) / 1000.0
                was_active = self.scene == "play" and not self.paused and self.lives > 0
                previous_match = self.metrics
                if was_active:
                    self.visual_time += dt
                if self.scene == "play" and self.lives == 0:
                    self.defeat_age += dt
                self.handle_events()
                if not self.running:
                    break
                active = self.scene == "play" and self.lives > 0
                if was_active and active and not self.paused and self.metrics is previous_match:
                    self.metrics.tick(dt)
                    self.update_enemies(dt)
                if self.scene == "tutorial":
                    self.tutorial.update(dt)
                self.audio.sync_scene(self.scene, self.lives, self.paused)
                self.render()

        finally:

            self.finish_match("exit")
            self.audio.sync_music(False)
            pygame.quit()
