
from pathlib import Path
from datetime import datetime, timezone

import csv
import hashlib
import json
import random
import re

import numpy as np
from PIL import Image

from src.model import CLASS_NAMES


# ==================================================
# 1. CONFIGURACION EXPERIMENTAL
# ==================================================

PROTOCOL_COUNTS = {
    "horizontal": 5,
    "vertical": 5,
    "wedge": 5,
    "vee": 5,
    "circle": 4,
    "square": 4,
    "triangle": 4,
    "diagonal": 4,
    "scribble": 4
}

CSV_FIELDS = [
    "sample_id",
    "participant_id",
    "trial_index",
    "expected_class",
    "expected_valid",
    "raw_path",
    "processed_path",
    "predicted_class_id",
    "predicted_class",
    "prob_horizontal",
    "prob_vertical",
    "prob_wedge",
    "prob_vee",
    "confidence",
    "margin",
    "geometry_error",
    "geometry_threshold",
    "accepted",
    "final_class",
    "reason",
    "latency_ms",
    "drawing_time_ms",
    "status"
]


# ==================================================
# 2. FUNCIONES AUXILIARES
# ==================================================

def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def to_serializable(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            key: to_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_serializable(item)
            for item in value
        ]

    return value


def save_json(path, data):

    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            to_serializable(data),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    temporary.replace(path)


def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==================================================
# 3. RECOLECTOR DE DATOS HUMANOS
# ==================================================

class HumanDataCollector:

    def __init__(
        self,
        project_root,
        experiment_name="experiment_v01"
    ):

        self.root = Path(project_root).resolve()

        self.experiment_path = (
            self.root
            / "datasets"
            / "human"
            / experiment_name
        )

        self.config_path = (
            self.root
            / "configs"
            / "validation_config.json"
        )

        self.config = load_json(
            self.config_path
        )

        self.model_path = (
            self.root
            / "models"
            / self.config["model"]
        )

        self.experiment_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.participant_id = None
        self.session_path = None
        self.session = None
        self.protocol = []
        self.records = []

        self.initialize_experiment()


    # ==============================================
    # 4. CONFIGURACION CONGELADA
    # ==============================================

    def initialize_experiment(self):

        path = (
            self.experiment_path
            / "experiment.json"
        )

        module_names = [
            "capture.py",
            "preprocessing.py",
            "model.py",
            "inference.py",
            "validation.py",
            "collection.py"
        ]

        module_hashes = {
            name: sha256_file(
                self.root / "src" / name
            )
            for name in module_names
        }

        configuration = {
            "experiment_version": "1.0",
            "class_names": list(CLASS_NAMES),
            "protocol_counts": PROTOCOL_COUNTS,
            "samples_per_participant": sum(
                PROTOCOL_COUNTS.values()
            ),
            "canvas_width": 400,
            "canvas_height": 400,
            "brush_size": 8,
            "single_stroke": True,
            "feedback_enabled": False,
            "model": self.config["model"],
            "checkpoint_epoch":
                self.config["checkpoint_epoch"],
            "model_sha256": sha256_file(
                self.model_path
            ),
            "config_sha256": sha256_file(
                self.config_path
            ),
            "module_hashes": module_hashes,
            "application_sha256": sha256_file(
                self.root / "main_v04.py"
            ),
            "validation_config": self.config
        }

        if path.exists():

            existing = load_json(path)

            if existing["configuration"] != configuration:

                raise RuntimeError(
                    "La configuracion experimental "
                    "ha cambiado. No se pueden mezclar "
                    "resultados de sistemas diferentes."
                )

        else:

            save_json(
                path,
                {
                    "created_at": timestamp(),
                    "configuration": configuration
                }
            )


    # ==============================================
    # 5. GENERACION DEL PROTOCOLO
    # ==============================================

    @staticmethod
    def generate_protocol(seed):

        protocol = []

        for label, count in PROTOCOL_COUNTS.items():

            protocol.extend(
                [label] * count
            )

        generator = random.Random(seed)

        generator.shuffle(protocol)

        return protocol


    # ==============================================
    # 6. INICIO DE SESION
    # ==============================================

    def start_session(
        self,
        participant_id,
        seed=None
    ):

        participant_id = str(
            participant_id
        ).upper()

        if not re.fullmatch(
            r"P[0-9]{3,}",
            participant_id
        ):

            raise ValueError(
                "Identificador invalido. "
                "Ejemplo: P001"
            )

        path = (
            self.experiment_path
            / participant_id
        )

        if path.exists():

            raise FileExistsError(
                "El participante ya tiene una sesion. "
                "Utilice resume_session()."
            )

        if seed is None:

            seed = 42 + int(
                participant_id[1:]
            )

        seed = int(seed)

        self.participant_id = participant_id
        self.session_path = path

        for directory in (
            "raw",
            "processed",
            "metadata"
        ):

            (
                path / directory
            ).mkdir(
                parents=True,
                exist_ok=True
            )

        self.protocol = self.generate_protocol(
            seed
        )

        self.records = []

        self.session = {
            "participant_id": participant_id,
            "seed": seed,
            "created_at": timestamp(),
            "status": "active",
            "completed_samples": 0,
            "total_samples": len(self.protocol)
        }

        save_json(
            path / "protocol.json",
            self.protocol
        )

        save_json(
            path / "session.json",
            self.session
        )

        self.rebuild_csv()

        return self.get_progress()


    # ==============================================
    # 7. PROGRESO EXPERIMENTAL
    # ==============================================

    def current_target(self):

        index = len(self.records)

        if index >= len(self.protocol):
            return None

        return self.protocol[index]


    def get_progress(self):

        completed = len(self.records)
        total = len(self.protocol)

        return {
            "participant_id": self.participant_id,
            "completed": completed,
            "total": total,
            "remaining": total - completed,
            "current_target": self.current_target(),
            "finished": (
                total > 0
                and completed == total
            )
        }


    # ==============================================
    # 8. ALMACENAMIENTO DE MUESTRAS
    # ==============================================

    def save_sample(
        self,
        raw_image,
        normalized_image,
        prediction,
        decision,
        latency_ms,
        drawing_time_ms,
        points=None
    ):

        if self.session_path is None:

            raise RuntimeError(
                "No existe una sesion activa."
            )

        expected = self.current_target()

        if expected is None:

            raise RuntimeError(
                "El protocolo ya finalizo."
            )

        index = len(self.records) + 1

        sample_id = f"{index:04d}"

        raw_image = np.asarray(raw_image)

        if raw_image.shape != (400, 400, 3):

            raise ValueError(
                "Imagen original incompatible."
            )

        if raw_image.dtype != np.uint8:

            raise ValueError(
                "La imagen original debe ser uint8."
            )

        if normalized_image is not None:

            normalized_image = np.asarray(
                normalized_image,
                dtype=np.float32
            )

            if normalized_image.shape != (32, 32):

                raise ValueError(
                    "Imagen procesada incompatible."
                )

            if (
                not np.isfinite(normalized_image).all()
                or normalized_image.min() < 0
                or normalized_image.max() > 1
            ):

                raise ValueError(
                    "Intensidades procesadas invalidas."
                )

        raw_relative = f"raw/{sample_id}.png"

        processed_relative = None

        if normalized_image is not None:

            processed_relative = (
                f"processed/{sample_id}.npy"
            )

        metadata_path = (
            self.session_path
            / "metadata"
            / f"{sample_id}.json"
        )

        if metadata_path.exists():

            raise FileExistsError(
                "La muestra ya fue registrada."
            )

        candidate = None
        candidate_id = None
        confidence = None
        margin = None
        probabilities = [None] * len(CLASS_NAMES)

        if prediction is not None:

            candidate = prediction["class_name"]
            candidate_id = prediction["class_id"]

            confidence = prediction["confidence"]
            margin = prediction["margin"]

            probabilities = prediction[
                "probabilities"
            ]

        geometry = None
        accepted = False
        final_class = None
        reason = "Trazo vacio o sin prediccion"

        if decision is not None:

            geometry = decision["geometry"]
            accepted = bool(decision["accepted"])
            final_class = decision["class_name"]
            reason = decision["reason"]

        geometry_error = (
            geometry["error_normalizado"]
            if geometry is not None
            else None
        )

        geometry_threshold = (
            self.config["error_thresholds"].get(
                candidate
            )
        )

        record = {
            "sample_id": sample_id,
            "participant_id": self.participant_id,
            "trial_index": index,
            "expected_class": expected,
            "expected_valid": expected in CLASS_NAMES,
            "raw_path": raw_relative,
            "processed_path": processed_relative,
            "predicted_class_id": candidate_id,
            "predicted_class": candidate,
            "confidence": confidence,
            "margin": margin,
            "geometry_error": geometry_error,
            "geometry_threshold": geometry_threshold,
            "accepted": accepted,
            "final_class": final_class,
            "reason": reason,
            "latency_ms": float(latency_ms),
            "drawing_time_ms": float(drawing_time_ms),
            "status": (
                "ok"
                if prediction is not None
                else "no_prediction"
            )
        }

        for i, name in enumerate(CLASS_NAMES):

            record[f"prob_{name}"] = (
                probabilities[i]
            )

        metadata = {
            "record": record,
            "timestamp": timestamp(),
            "prediction": prediction,
            "decision": decision,
            "points": points
        }

        # Guardar imagen original
        raw_path = (
            self.session_path / raw_relative
        )

        raw_temporary = raw_path.with_suffix(
            ".png.tmp"
        )

        Image.fromarray(raw_image).save(
            raw_temporary,
            format="PNG"
        )

        raw_temporary.replace(raw_path)

        # Guardar matriz normalizada
        if normalized_image is not None:

            processed_path = (
                self.session_path
                / processed_relative
            )

            processed_temporary = (
                processed_path.with_suffix(
                    ".npy.tmp"
                )
            )

            with open(
                processed_temporary,
                "wb"
            ) as file:

                np.save(
                    file,
                    normalized_image,
                    allow_pickle=False
                )

            processed_temporary.replace(
                processed_path
            )

        # El JSON confirma el registro de la muestra
        save_json(
            metadata_path,
            metadata
        )

        self.records.append(
            to_serializable(record)
        )

        self.update_session()
        self.rebuild_csv()

        return record


    # ==============================================
    # 9. GENERACION DEL CSV
    # ==============================================

    def rebuild_csv(self):

        path = (
            self.session_path
            / "samples.csv"
        )

        temporary = path.with_suffix(
            ".csv.tmp"
        )

        with open(
            temporary,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDS
            )

            writer.writeheader()

            writer.writerows(
                self.records
            )

        temporary.replace(path)


    # ==============================================
    # 10. ACTUALIZACION DE LA SESION
    # ==============================================

    def update_session(self):

        completed = len(self.records)

        self.session["completed_samples"] = (
            completed
        )

        self.session["updated_at"] = timestamp()

        if completed == len(self.protocol):

            self.session["status"] = "completed"

            self.session.setdefault(
                "finished_at",
                timestamp()
            )

        save_json(
            self.session_path / "session.json",
            self.session
        )


    # ==============================================
    # 11. RECUPERACION DE SESIONES
    # ==============================================

    def resume_session(self, participant_id):

        participant_id = str(
            participant_id
        ).upper()

        if not re.fullmatch(
            r"P[0-9]{3,}",
            participant_id
        ):

            raise ValueError(
                "Identificador invalido."
            )

        path = (
            self.experiment_path
            / participant_id
        )

        if not path.exists():

            raise FileNotFoundError(
                "La sesion no existe."
            )

        self.participant_id = participant_id
        self.session_path = path

        self.session = load_json(
            path / "session.json"
        )

        self.protocol = load_json(
            path / "protocol.json"
        )

        expected_protocol = (
            self.generate_protocol(
                self.session["seed"]
            )
        )

        if self.protocol != expected_protocol:

            raise RuntimeError(
                "El protocolo fue modificado."
            )

        self.records = []

        metadata_files = sorted(
            (path / "metadata").glob("*.json")
        )

        for index, metadata_path in enumerate(
            metadata_files,
            start=1
        ):

            metadata = load_json(
                metadata_path
            )

            record = metadata["record"]

            if (
                index > len(self.protocol)
                or record["trial_index"] != index
                or record["sample_id"] != f"{index:04d}"
                or record["participant_id"] != participant_id
                or record["expected_class"]
                != self.protocol[index - 1]
            ):

                raise RuntimeError(
                    "Registro experimental inconsistente."
                )

            raw_path = path / record["raw_path"]

            if not raw_path.is_file():

                raise RuntimeError(
                    "Falta una imagen original."
                )

            processed_relative = record[
                "processed_path"
            ]

            if processed_relative is not None:

                if not (
                    path / processed_relative
                ).is_file():

                    raise RuntimeError(
                        "Falta una imagen procesada."
                    )

            self.records.append(record)

        self.update_session()
        self.rebuild_csv()

        return self.get_progress()


    # ==============================================
    # 12. FINALIZACION
    # ==============================================

    def finish_session(self):

        if self.session_path is None:

            raise RuntimeError(
                "No existe una sesion activa."
            )

        if len(self.records) != len(self.protocol):

            raise RuntimeError(
                "Todavia existen muestras pendientes."
            )

        self.update_session()
        self.rebuild_csv()

        return self.get_progress()
