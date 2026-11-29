
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score
)


def loss_denominator(criterion, labels):
    """Denominador de Cross-Entropy con reduction='mean'."""

    if criterion.weight is None:
        return labels.numel()

    return criterion.weight[labels].sum().item()


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):
    """Entrena el modelo durante una epoca."""

    model.train()

    loss_sum = 0.0
    denominator_sum = 0.0

    targets = []
    predictions = []

    for images, labels in loader:

        # Transferir datos al dispositivo
        images = images.to(device)
        labels = labels.to(device)

        # 1. Reiniciar gradientes
        optimizer.zero_grad()

        # 2. Propagacion hacia adelante
        logits = model(images)

        # 3. Calcular la perdida
        loss = criterion(logits, labels)

        # 4. Retropropagacion
        loss.backward()

        # 5. Actualizar parametros
        optimizer.step()

        # Acumular correctamente la perdida
        denominator = loss_denominator(
            criterion,
            labels
        )

        loss_sum += loss.item() * denominator
        denominator_sum += denominator

        # Obtener predicciones
        predicted = logits.detach().argmax(dim=1)

        targets.extend(
            labels.cpu().tolist()
        )

        predictions.extend(
            predicted.cpu().tolist()
        )

    # Metricas de la epoca
    return {
        "loss": loss_sum / denominator_sum,

        "accuracy": accuracy_score(
            targets,
            predictions
        ),

        "macro_f1": f1_score(
            targets,
            predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )
    }


def evaluate(
    model,
    loader,
    criterion,
    device
):
    """Evalua el modelo sin actualizar parametros."""

    model.eval()

    loss_sum = 0.0
    denominator_sum = 0.0

    targets = []
    predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            # Propagacion hacia adelante
            logits = model(images)

            # Calcular perdida
            loss = criterion(logits, labels)

            # Acumular perdida
            denominator = loss_denominator(
                criterion,
                labels
            )

            loss_sum += loss.item() * denominator
            denominator_sum += denominator

            # Obtener predicciones
            predicted = logits.argmax(dim=1)

            targets.extend(
                labels.cpu().tolist()
            )

            predictions.extend(
                predicted.cpu().tolist()
            )

    return {
        "loss": loss_sum / denominator_sum,

        "accuracy": accuracy_score(
            targets,
            predictions
        ),

        "macro_f1": f1_score(
            targets,
            predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )
    }
