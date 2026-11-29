"""Adaptador de coordenadas y del reconocimiento congelado."""
import time
import numpy as np
import torch
from src.capture import StrokeCapture
from src.inference import RuneRecognizer
from src.validation import RuneValidator
from . import settings as cfg


class GameRecognition:
    def __init__(self):
        torch.set_num_threads(6)
        self.validator = RuneValidator(cfg.ROOT / 'configs' / 'validation_config.json')
        self.recognizer = RuneRecognizer(cfg.ROOT / 'models' / self.validator.config['model'])
        if self.recognizer.best_epoch != self.validator.config['checkpoint_epoch']:
            raise ValueError('Checkpoint incompatible con la configuracion')
        self.capture = StrokeCapture(width=400, height=400, brush_size=8)

    @staticmethod
    def map_points(points):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if not len(p):
            raise ValueError('Trazo vacio')
        low, high = p.min(axis=0), p.max(axis=0)
        extent = float((high - low).max())
        scale = min(1.0, 389.0 / max(extent, 1.0))
        mapped = np.rint((p - (low + high) / 2) * scale + 199.5).astype(int)
        return [tuple(map(int, xy)) for xy in mapped], scale

    def recognize(self, points):
        mapped, scale = self.map_points(points)
        self.capture.start(mapped[0])
        for point in mapped[1:]:
            self.capture.update(point)
        raw = self.capture.finish()
        start = time.perf_counter()
        result = self.recognizer.predict_raw(raw, source='pygame')
        if result is None:
            decision = {'accepted': False, 'class_name': None, 'reason': 'Trazo vacio'}
            prediction = None
        else:
            prediction = result['prediction']
            decision = self.validator.validate(result['processed']['normalized'], prediction)
        latency = (time.perf_counter() - start) * 1000
        return {'decision': decision, 'prediction': prediction, 'latency_ms': latency,
                'capture_scale': scale}
