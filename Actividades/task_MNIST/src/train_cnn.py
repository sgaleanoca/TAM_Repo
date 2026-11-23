"""
Script independiente de entrenamiento para la Red Neuronal Convolucional (CNN)
definida en `scratchpad_General.ipynb` (celdas 6 a 9).

Uso:
    # Configuración académica de referencia (30 épocas):
    .venv/bin/python -m src.train_cnn --epochs 30

    # Prueba rápida con menos épocas:
    .venv/bin/python -m src.train_cnn --epochs 3
"""

from __future__ import annotations

import argparse
import json

from src.model_manager import DEFAULT_CNN_METRICS_PATH, DEFAULT_CNN_MODEL_PATH, train_and_save_cnn_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena y guarda la CNN de scratchpad_General.ipynb sobre MNIST."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Número de épocas de entrenamiento (por defecto: 30, configuración académica).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Tamaño de lote (por defecto: 32).",
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.2,
        help="Fracción de validación (por defecto: 0.2, como en la celda 9).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"Iniciando entrenamiento CNN (epochs={args.epochs}, "
        f"batch_size={args.batch_size}, validation_split={args.validation_split})..."
    )
    summary = train_and_save_cnn_model(
        model_path=DEFAULT_CNN_MODEL_PATH,
        metrics_path=DEFAULT_CNN_METRICS_PATH,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
    )
    print("\nEntrenamiento CNN finalizado y modelo guardado exitosamente:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
