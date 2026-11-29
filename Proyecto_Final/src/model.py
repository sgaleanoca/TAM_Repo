
import torch
import torch.nn as nn


# Correspondencia fija de las clases
CLASS_NAMES = (
    "horizontal",
    "vertical",
    "wedge",
    "vee"
)


class SigilCNN(nn.Module):
    """CNN para el reconocimiento de cuatro runas."""

    def __init__(self):
        super().__init__()

        # Primera capa convolucional
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Segunda capa convolucional
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Activacion no lineal
        self.relu = nn.ReLU()

        # Reduccion espacial
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Vectorizacion
        self.flatten = nn.Flatten()

        # Capa densa oculta
        self.fc1 = nn.Linear(
            in_features=32 * 8 * 8,
            out_features=32
        )

        # Capa de clasificacion
        self.fc2 = nn.Linear(
            in_features=32,
            out_features=len(CLASS_NAMES)
        )

    def forward(self, x):

        # Bloque convolucional 1
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Bloque convolucional 2
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Vectorizacion
        x = self.flatten(x)

        # Clasificacion
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        # Retorna logits, no probabilidades
        return x
