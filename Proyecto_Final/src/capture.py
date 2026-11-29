
import pygame
import numpy as np


class StrokeCapture:

    def __init__(self, width=400, height=400, brush_size=8):

        self.width = width
        self.height = height
        self.brush_size = brush_size

        self.surface = pygame.Surface((width, height))
        self.surface.fill((0, 0, 0))

        self.points = []
        self.drawing = False

    def start(self, position):
        """Inicia la captura de un nuevo trazo."""

        self.clear()

        self.drawing = True
        self.points.append(position)

        pygame.draw.circle(
            self.surface,
            (255, 255, 255),
            position,
            self.brush_size // 2
        )

    def update(self, position):
        """Registra y conecta puntos consecutivos."""

        if not self.drawing:
            return

        previous = self.points[-1]

        if position == previous:
            return

        self.points.append(position)

        pygame.draw.line(
            self.surface,
            (255, 255, 255),
            previous,
            position,
            self.brush_size
        )

        pygame.draw.circle(
            self.surface,
            (255, 255, 255),
            position,
            self.brush_size // 2
        )

    def finish(self):
        """Finaliza la captura y devuelve la imagen."""

        self.drawing = False

        return self.get_image()

    def get_image(self):
        """Convierte la superficie en una matriz NumPy."""

        image = pygame.surfarray.array3d(self.surface)

        image = np.transpose(image, (1, 0, 2))

        return image.copy()

    def get_points(self):
        """Devuelve las coordenadas del trazo."""

        return np.array(self.points, dtype=np.int32).reshape(-1, 2)

    def clear(self):
        """Restablece el lienzo y las coordenadas."""

        self.surface.fill((0, 0, 0))
        self.points = []
        self.drawing = False
