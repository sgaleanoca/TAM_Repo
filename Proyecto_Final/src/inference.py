
from pathlib import Path

import numpy as np
import torch

from src.model import SigilCNN, CLASS_NAMES
from src.preprocessing import preprocess


class RuneRecognizer:
    """Motor de reconocimiento de runas."""

    def __init__(self, model_path):

        self.device = torch.device("cpu")

        self.model_path = Path(model_path)

        # Recuperar checkpoint
        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True
        )

        # Verificar arquitectura
        if checkpoint["architecture"] != "SigilCNN_v1":
            raise ValueError("Arquitectura incompatible")

        # Verificar etiquetas
        if tuple(checkpoint["class_names"]) != CLASS_NAMES:
            raise ValueError("Correspondencia de clases invalida")

        self.class_names = CLASS_NAMES

        # Construir modelo
        self.model = SigilCNN().to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.experiment = checkpoint["experiment"]

        self.best_epoch = checkpoint["best_epoch"]

    def predict(self, image):
        """Clasifica una imagen normalizada de 32 x 32."""

        image = np.asarray(
            image,
            dtype=np.float32
        )

        # Validar entrada
        if image.shape != (32, 32):
            raise ValueError(
                "La imagen debe tener dimensiones (32, 32)"
            )

        if not np.isfinite(image).all():
            raise ValueError("Intensidades no finitas")

        if image.min() < 0 or image.max() > 1:
            raise ValueError(
                "Las intensidades deben estar entre 0 y 1"
            )

        if not np.any(image > 0):
            return None

        # HW -> NCHW
        tensor = torch.from_numpy(
            np.ascontiguousarray(image)
        )

        tensor = tensor.unsqueeze(0).unsqueeze(0)

        tensor = tensor.to(self.device)

        # Inferencia
        with torch.inference_mode():

            logits = self.model(tensor)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            # Dos clases con mayor probabilidad
            values, indices = torch.topk(
                probabilities,
                k=2
            )

        class_id = indices[0].item()

        second_class_id = indices[1].item()

        confidence = values[0].item()

        second_confidence = values[1].item()

        margin = confidence - second_confidence

        return {

            "class_id": class_id,

            "class_name": self.class_names[class_id],

            "confidence": confidence,

            "second_class_id": second_class_id,

            "second_class_name":
                self.class_names[second_class_id],

            "second_confidence": second_confidence,

            "margin": margin,

            "logits": logits[0].cpu().numpy(),

            "probabilities":
                probabilities.cpu().numpy()
        }

    def predict_raw(self, image, source="pygame"):
        """Procesa y clasifica una imagen sin normalizar."""

        processed = preprocess(
            image,
            source=source
        )

        if processed is None:
            return None

        prediction = self.predict(
            processed["normalized"]
        )

        if prediction is None:
            return None

        return {
            "processed": processed,
            "prediction": prediction
        }
