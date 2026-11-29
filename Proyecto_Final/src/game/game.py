
import math

import pygame

from . import settings as cfg
from .assets import AssetManager
from .recognition import GameRecognition
from .spells import authorize_spell
from .enemies import EnemySystem
from .assistant import ContextAssistant, Advice
from .audio import GameAudio
from .metrics import MatchMetrics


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
        self.reset_enemies()
        self.metrics = MatchMetrics(cfg.ROOT / "datasets" / "matches", self.assistance)

        # Tipografia
        self.font = pygame.font.SysFont(
            "monospace", 22, bold=True
        )

        self.small_font = pygame.font.SysFont(
            "monospace", 14
        )

        self.assistant_font = pygame.font.SysFont(
            "monospace", 17
        )

    # ==============================================
    # 1. EVENTOS
    # ==============================================

    def reset_enemies(self):
        self.enemies = EnemySystem(cfg.WIDTH, cfg.PLAY_TOP, cfg.FLOOR_Y,
                                   (cfg.PLAYER_X, cfg.PLAYER_Y))
        self.hurt_until = 0.0
        self.coach = ContextAssistant()
        self.advice = Advice("")

    def restart(self):
        self.audio.stop()
        self.audio.sync_music(False)
        self.lives = cfg.INITIAL_LIVES
        self.score = cfg.INITIAL_SCORE
        self.level = cfg.INITIAL_LEVEL
        self.paused = False
        self.cancel_stroke()
        self.feedback = self.spell = self.last_result = None
        self.assistant_message = "Dibuja una runa"
        self.reset_enemies()
        self.metrics = MatchMetrics(cfg.ROOT / "datasets" / "matches", self.assistance)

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
                elif event.key == pygame.K_m:
                    self.audio.toggle()
                elif event.key == pygame.K_n:
                    self.audio.toggle_music()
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
            self.audio.cast(spell.rune)
            self.assistant_message = (
                f"{spell.rune}: {hits} fantasma(s) afectado(s)"
                if hits else f"{spell.rune}: sin objetivos compatibles"
            )
            result['pending_before_cast'] = pending
            print(f"Runas pendientes antes del ataque: {pending}")
            self.score += points_awarded
            self.level = 1 + self.score // 20
            result['combat'] = {'hits': hits, 'defeated': defeated, 'score_delta': points_awarded}
            print(f"Combate: {hits} afectados | {defeated} eliminados | +{points_awarded} puntos")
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
        if elapsed > 0.30:
            sprite.set_alpha(round(255 * (0.45 - elapsed) / 0.15))
        self.screen.blit(sprite, sprite.get_rect(center=center))

    def draw_trace(self, points, color):
        for a, b in zip(points, points[1:]):
            pygame.draw.line(self.screen, color, a, b, 8)
        for point in points:
            pygame.draw.circle(self.screen, color, point, 4)

    # ==============================================
    # 2. ESCENARIO
    # ==============================================

    def draw_background(self):

        self.screen.fill(cfg.BACKGROUND)

        wall_rect = pygame.Rect(
            cfg.PLAY_LEFT,
            cfg.PLAY_TOP,
            cfg.PLAY_WIDTH,
            cfg.FLOOR_Y - cfg.PLAY_TOP
        )

        pygame.draw.rect(
            self.screen,
            cfg.WALL,
            wall_rect
        )

        # Columnas y ventanas
        columns = 10

        for i in range(columns):

            x0 = (
                cfg.PLAY_LEFT
                + i * cfg.PLAY_WIDTH // columns
            )

            x1 = (
                cfg.PLAY_LEFT
                + (i + 1) * cfg.PLAY_WIDTH // columns
            )

            column_width = x1 - x0

            pygame.draw.line(
                self.screen,
                cfg.WALL_LINE,
                (x0, cfg.PLAY_TOP),
                (x0, cfg.FLOOR_Y)
            )

            window_width = int(column_width * 0.48)

            window_height = int(cfg.HEIGHT * 0.17)

            window_x = (
                x0
                + (column_width - window_width) // 2
            )

            window_y = (
                cfg.PLAY_TOP
                + int(cfg.HEIGHT * 0.06)
            )

            pygame.draw.rect(
                self.screen,
                cfg.WALL_DARK,
                (
                    window_x,
                    window_y,
                    window_width,
                    window_height
                )
            )

            # Parte superior de la ventana
            pygame.draw.rect(
                self.screen,
                cfg.WALL_DARK,
                (
                    window_x + window_width // 2 - 4,
                    window_y - 18,
                    8,
                    18
                )
            )

            # Division horizontal
            pygame.draw.rect(
                self.screen,
                cfg.FLOOR,
                (
                    window_x,
                    window_y + window_height // 2,
                    window_width,
                    3
                )
            )

        self.draw_floor()

    # ==============================================
    # 3. SUELO
    # ==============================================

    def draw_floor(self):

        bottom = cfg.HEIGHT - cfg.MARGIN

        floor_height = bottom - cfg.FLOOR_Y

        floor_rect = pygame.Rect(
            cfg.MARGIN,
            cfg.FLOOR_Y,
            cfg.PLAY_WIDTH,
            floor_height
        )

        pygame.draw.rect(
            self.screen,
            cfg.FLOOR,
            floor_rect
        )

        tile_width = 120
        tile_height = 22

        previous_clip = self.screen.get_clip()

        self.screen.set_clip(floor_rect)

        for row, y in enumerate(
            range(
                cfg.FLOOR_Y,
                bottom,
                tile_height
            )
        ):

            pygame.draw.line(
                self.screen,
                cfg.FLOOR_LINE,
                (cfg.MARGIN, y),
                (cfg.WIDTH - cfg.MARGIN, y),
                2
            )

            offset = (
                tile_width // 2
                if row % 2
                else 0
            )

            for x in range(
                cfg.MARGIN - offset,
                cfg.WIDTH,
                tile_width
            ):

                pygame.draw.line(
                    self.screen,
                    cfg.FLOOR_LINE,
                    (x, y),
                    (x, y + tile_height),
                    2
                )

        self.screen.set_clip(previous_clip)

    # ==============================================
    # 4. PERSONAJE
    # ==============================================

    @staticmethod
    def create_core_sprite():
        """Cristal facetado en una superficie pixel art de 20 x 30."""
        image = pygame.Surface((20, 30), pygame.SRCALPHA)
        shape = [(10, 0), (19, 9), (17, 20), (10, 29), (3, 20), (1, 9)]
        pygame.draw.polygon(image, (117, 72, 44), shape)
        pygame.draw.polygon(image, (255, 220, 142), [(10, 2), (3, 10), (10, 13), (14, 9)])
        pygame.draw.polygon(image, (241, 169, 70), [(10, 2), (17, 10), (14, 9)])
        pygame.draw.polygon(image, (255, 193, 92), [(3, 10), (10, 13), (10, 26), (5, 19)])
        pygame.draw.polygon(image, (177, 105, 49), [(10, 13), (17, 10), (15, 19), (10, 26)])
        pygame.draw.polygon(image, (255, 243, 196), [(10, 2), (8, 10), (10, 13), (12, 9)])
        pygame.draw.line(image, (255, 228, 158), (10, 13), (10, 25))
        return pygame.transform.scale(image, (20 * cfg.CORE_SCALE, 30 * cfg.CORE_SCALE))

    @staticmethod
    def create_core_glow():
        """Resplandor suave, calculado una vez y reutilizado por fotograma."""
        radius = cfg.CORE_GLOW_RADIUS
        glow = pygame.Surface((2 * radius + 1, 2 * radius + 1), pygame.SRCALPHA)
        for r in range(radius, 0, -1):
            alpha = round(85 * (1 - r / radius) ** 2)
            pygame.draw.circle(glow, (*cfg.CORE_GLOW_COLOR, alpha), (radius, radius), r)
        return glow

    def draw_core(self):
        # Oscilacion suave en pixeles, independiente de los FPS.
        phase = math.tau * self.visual_time / cfg.CORE_FLOAT_PERIOD
        offset = round(cfg.CORE_FLOAT_AMPLITUDE * math.sin(phase))
        y = cfg.CORE_Y + offset

        # La luz acompana al cristal e ilumina tambien al gato.
        glow_rect = self.core_glow.get_rect(
            center=(cfg.CORE_X, y + cfg.CORE_GLOW_OFFSET)
        )
        self.screen.blit(self.core_glow, glow_rect)
        crystal_rect = self.core_sprite.get_rect(center=(cfg.CORE_X, y))
        self.screen.blit(self.core_sprite, crystal_rect)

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
            cfg.WALL_LINE,
            shadow
        )

        rect = sprite.get_rect(
            center=(
                cfg.PLAYER_X,
                cfg.PLAYER_Y
            )
        )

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
            True,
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
            True,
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
            border_radius=4
        )

        pygame.draw.rect(
            self.screen,
            cfg.BORDER,
            rect,
            width=1,
            border_radius=4
        )

        # Mensaje provisional
        text = self.assistant_font.render(
            self.advice.message,
            True,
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
            True,
            cfg.GRAY
        )

        right = self.small_font.render(
            "[ESC] PAUSA",
            True,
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

        overlay = pygame.Surface(
            (cfg.WIDTH, cfg.HEIGHT),
            pygame.SRCALPHA
        )

        overlay.fill((0, 0, 0, 150))

        self.screen.blit(overlay, (0, 0))

        text = self.font.render(
            "PAUSA",
            True,
            cfg.CREAM
        )

        self.screen.blit(
            text,
            text.get_rect(
                center=(
                    cfg.WIDTH // 2,
                    cfg.HEIGHT // 2
                )
            )
        )

    # ==============================================
    # 9. RENDERIZACION
    # ==============================================

    def update_enemies(self, dt):
        collisions = self.enemies.update(dt, self.score)
        if collisions and self.visual_time >= self.hurt_until:
            self.lives = max(0, self.lives - 1)
            self.hurt_until = self.visual_time + 0.75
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
            if ghost.state == 'active' and ghost.runes:
                if self.assistance and self.advice.rune == ghost.runes[0] and 0 <= ghost.position[0] < cfg.WIDTH and cfg.PLAY_TOP <= ghost.position[1] < cfg.HEIGHT:
                    pygame.draw.circle(self.screen, cfg.RUNE_COLORS[self.advice.rune], rect.center, max(rect.width, rect.height)//2 + 6, 2)
                icons = [self.assets.runes[r] for r in ghost.runes]
                total = sum(i.get_width() for i in icons) + 4*(len(icons)-1)
                x = rect.centerx - total//2
                for i, icon in enumerate(icons):
                    y = rect.top - icon.get_height() - 3
                    self.screen.blit(icon, (x, y))
                    if i == 0 and self.assistance:
                        # Subrayado discreto: este es el siguiente simbolo.
                        pygame.draw.line(self.screen, cfg.CREAM,
                                         (x, y + icon.get_height()),
                                         (x + icon.get_width() - 1, y + icon.get_height()), 2)
                    x += icon.get_width() + 4

    def draw_game_over(self):
        overlay = pygame.Surface((cfg.WIDTH, cfg.HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 175))
        self.screen.blit(overlay, (0, 0))
        for text, y in (("FIN DE PARTIDA", cfg.HEIGHT//2-20),
                        ("[R] Reiniciar", cfg.HEIGHT//2+20)):
            surface = self.font.render(text, True, cfg.CREAM)
            self.screen.blit(surface, surface.get_rect(center=(cfg.WIDTH//2,y)))

    def render(self):

        self.advice = self.coach.advise(
            self.enemies.ghosts, self.lives, (cfg.PLAYER_X, cfg.PLAYER_Y),
            self.visual_time, cfg.WIDTH, cfg.PLAY_TOP, cfg.HEIGHT
        ) if self.assistance else Advice("")
        self.draw_background()
        self.draw_core()
        self.draw_player()
        self.draw_enemies()
        self.draw_stroke()
        self.draw_hud()
        self.draw_assistant()
        self.draw_controls()

        if self.lives == 0:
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
                was_paused = self.paused
                if not was_paused and self.lives > 0:
                    self.visual_time += dt
                self.handle_events()
                if not self.running:
                    break
                if not was_paused and not self.paused and self.lives > 0:
                    self.metrics.tick(dt)
                    self.update_enemies(dt)
                self.audio.sync_music(self.lives > 0, self.paused)
                self.render()

        finally:

            self.metrics.finish("exit", self.score, self.level, self.lives)
            self.audio.sync_music(False)
            pygame.quit()
