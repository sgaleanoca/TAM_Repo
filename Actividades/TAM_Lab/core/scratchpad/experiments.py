"""
Módulo de experimentos interactivos bajo demanda para `Scratchpad`.

Cumple estrictamente las restricciones de recursos de la máquina virtual
(7 GB RAM, 6 núcleos CPU, sin GPU):
- NO importa TensorFlow en el nivel superior del módulo (`top-level`).
  TensorFlow y Keras se importan únicamente dentro de la función de experimento
  cuando el usuario pulsa explícitamente un botón de entrenamiento.
- Libera la sesión de Keras (`tf.keras.backend.clear_session()`) y recolecta
  memoria (`gc.collect()`) al terminar cada experimento, devolviendo arreglos
  NumPy ligeros para su almacenamiento en `st.session_state` y evitando
  acumular objetos `tf.keras.Model` en RAM.
- Cierra todas las figuras de Matplotlib tras renderizarlas.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# 1. ESTRUCTURAS DE RESULTADOS PUROS (SIN REFERENCIAS A MODELOS DE KERAS EN RAM)
# =============================================================================

@dataclass
class LinearRegressionResult:
    """Resultado de un experimento interactivo de regresión lineal (Celdas 14-18)."""

    m_true: float
    b_true: float
    m_learned: float
    b_learned: float
    epochs: int
    batch_size: int
    n_train: int
    n_test: int
    final_train_mse: float
    final_train_mae: float
    test_mse: float
    test_mae: float
    loss_history: List[float]
    mae_history: List[float]
    x_full: np.ndarray
    y_full: np.ndarray
    x_test_sorted: np.ndarray
    y_test_sorted: np.ndarray
    y_pred_sorted: np.ndarray
    elapsed_sec: float


@dataclass
class CosineExperimentResult:
    """Resultado de un experimento interactivo de aproximación de coseno (Celdas 19-24)."""

    freq_hz: float
    fs_hz: int
    epochs: int
    batch_size: int
    hidden_units: int
    total_params: int
    n_train: int
    n_test: int
    final_train_mse: float
    final_train_mae: float
    test_mse: float
    test_mae: float
    loss_history: List[float]
    mae_history: List[float]
    x_full: np.ndarray
    y_full: np.ndarray
    x_train_sorted: np.ndarray
    y_train_sorted: np.ndarray
    x_test_sorted: np.ndarray
    y_test_sorted: np.ndarray
    y_pred_sorted: np.ndarray
    elapsed_sec: float


@dataclass
class TimeSeriesExperimentResult:
    """Resultado de un experimento interactivo de series temporales (Celdas 26-32)."""

    experiment_id: str
    architecture: str  # 'DNN', 'RNN', 'LSTM', 'GRU'
    total_params: int
    w: int
    p: int
    epochs_requested: int
    epochs_run: int
    batch_size: int
    units: int
    train_windows: Tuple[int, int]
    val_windows: Tuple[int, int]
    train_loss_history: List[float]
    val_loss_history: List[float]
    best_val_mse: float
    direct_mse: float
    direct_mae: float
    autoreg_steps: int
    autoreg_mse: Optional[float]
    autoreg_mae: Optional[float]
    t_initial: np.ndarray
    y_initial: np.ndarray
    t_direct: np.ndarray
    y_true_direct: np.ndarray
    y_pred_direct: np.ndarray
    t_autoreg: Optional[np.ndarray]
    y_true_autoreg: Optional[np.ndarray]
    y_pred_autoreg: Optional[np.ndarray]
    elapsed_sec: float


# =============================================================================
# 2. EXPERIMENTO INTERACTIVO: REGRESIÓN LINEAL (CELDAS 14–18)
# =============================================================================

def run_linear_regression_experiment(
    m: float = 3.0,
    b: float = 1.0,
    epochs: int = 100,
    batch_size: int = 32,
    step: float = 0.01,
    test_size: float = 0.20,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> LinearRegressionResult:
    """
    Replica la metodología exacta de las celdas 15 a 18 de `scratchpad_General.ipynb`:
    - x = np.arange(-10, 10, step).reshape(-1, 1)
    - y = m * x + b
    - train_test_split(x, y, test_size=0.20, random_state=42)
    - Input(shape=(1,)) -> Dense(1)
    - compile(optimizer='adam', loss='mse', metrics=['mae'])
    """
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    t0 = time.perf_counter()
    tf.keras.utils.set_random_seed(seed)

    x = np.arange(-10.0, 10.0, step, dtype=np.float32).reshape(-1, 1)
    y = (m * x + b).astype(np.float32)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed
    )

    inp = tf.keras.layers.Input(shape=(1,))
    out = tf.keras.layers.Dense(1)(inp)
    model = tf.keras.Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    callbacks = []
    if progress_callback is not None:
        class _ProgressCB(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                if (epoch + 1) % max(1, epochs // 20) == 0 or (epoch + 1) == epochs:
                    progress_callback(epoch + 1, epochs, float(logs.get("loss", 0.0)))

        callbacks.append(_ProgressCB())

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=callbacks,
    )

    weights = model.layers[-1].get_weights()
    m_learned = float(weights[0][0, 0])
    b_learned = float(weights[1][0])

    y_pred_test = np.asarray(model(x_test, training=False)).flatten()
    y_test_flat = y_test.flatten()

    test_mse = float(np.mean((y_test_flat - y_pred_test) ** 2))
    test_mae = float(np.mean(np.abs(y_test_flat - y_pred_test)))

    sort_idx = np.argsort(x_test.flatten())
    x_test_sorted = x_test.flatten()[sort_idx]
    y_test_sorted = y_test_flat[sort_idx]
    y_pred_sorted = y_pred_test[sort_idx]

    loss_hist = [float(v) for v in history.history.get("loss", [])]
    mae_hist = [float(v) for v in history.history.get("mae", [])]

    del model
    tf.keras.backend.clear_session()
    gc.collect()

    return LinearRegressionResult(
        m_true=float(m),
        b_true=float(b),
        m_learned=m_learned,
        b_learned=b_learned,
        epochs=epochs,
        batch_size=batch_size,
        n_train=int(x_train.shape[0]),
        n_test=int(x_test.shape[0]),
        final_train_mse=loss_hist[-1] if loss_hist else test_mse,
        final_train_mae=mae_hist[-1] if mae_hist else test_mae,
        test_mse=test_mse,
        test_mae=test_mae,
        loss_history=loss_hist,
        mae_history=mae_hist,
        x_full=x.flatten(),
        y_full=y.flatten(),
        x_test_sorted=x_test_sorted,
        y_test_sorted=y_test_sorted,
        y_pred_sorted=y_pred_sorted,
        elapsed_sec=time.perf_counter() - t0,
    )


# =============================================================================
# 3. EXPERIMENTO INTERACTIVO: FUNCIÓN COSENO (CELDAS 19–24)
# =============================================================================

def run_cosine_experiment(
    freq_hz: float = 2.0,
    fs_hz: int = 1000,
    epochs: int = 300,
    batch_size: int = 32,
    hidden_units: int = 64,
    test_size: float = 0.20,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> CosineExperimentResult:
    """
    Replica la metodología exacta de las celdas 20 a 24 de `scratchpad_General.ipynb`:
    - x = np.arange(-2, 2, 1/fs).reshape(-1, 1)
    - y = np.cos(2 * np.pi * f * x)
    - train_test_split(x, y, test_size=0.20, random_state=42)
    - Input(shape=(1,)) -> Dense(64, relu) -> Dense(64, relu) -> Dense(64, relu) -> Dense(1)
    - compile(optimizer='adam', loss='mse', metrics=['mae'])
    """
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    t0 = time.perf_counter()
    tf.keras.utils.set_random_seed(seed)

    x = np.arange(-2.0, 2.0, 1.0 / float(fs_hz), dtype=np.float32).reshape(-1, 1)
    y = np.cos(2.0 * np.pi * float(freq_hz) * x).astype(np.float32)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed
    )

    inp = tf.keras.layers.Input(shape=(1,))
    d1 = tf.keras.layers.Dense(hidden_units, activation="relu")(inp)
    d2 = tf.keras.layers.Dense(hidden_units, activation="relu")(d1)
    d3 = tf.keras.layers.Dense(hidden_units, activation="relu")(d2)
    out = tf.keras.layers.Dense(1)(d3)
    model = tf.keras.Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    total_params = int(model.count_params())

    callbacks = []
    if progress_callback is not None:
        class _ProgressCB(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                if (epoch + 1) % max(1, epochs // 25) == 0 or (epoch + 1) == epochs:
                    progress_callback(epoch + 1, epochs, float(logs.get("loss", 0.0)))

        callbacks.append(_ProgressCB())

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=callbacks,
    )

    y_pred_test = np.asarray(model(x_test, training=False)).flatten()
    y_test_flat = y_test.flatten()

    test_mse = float(np.mean((y_test_flat - y_pred_test) ** 2))
    test_mae = float(np.mean(np.abs(y_test_flat - y_pred_test)))

    sort_tr = np.argsort(x_train.flatten())
    sort_te = np.argsort(x_test.flatten())

    loss_hist = [float(v) for v in history.history.get("loss", [])]
    mae_hist = [float(v) for v in history.history.get("mae", [])]

    del model
    tf.keras.backend.clear_session()
    gc.collect()

    return CosineExperimentResult(
        freq_hz=float(freq_hz),
        fs_hz=int(fs_hz),
        epochs=int(epochs),
        batch_size=int(batch_size),
        hidden_units=int(hidden_units),
        total_params=total_params,
        n_train=int(x_train.shape[0]),
        n_test=int(x_test.shape[0]),
        final_train_mse=loss_hist[-1] if loss_hist else test_mse,
        final_train_mae=mae_hist[-1] if mae_hist else test_mae,
        test_mse=test_mse,
        test_mae=test_mae,
        loss_history=loss_hist,
        mae_history=mae_hist,
        x_full=x.flatten(),
        y_full=y.flatten(),
        x_train_sorted=x_train.flatten()[sort_tr],
        y_train_sorted=y_train.flatten()[sort_tr],
        x_test_sorted=x_test.flatten()[sort_te],
        y_test_sorted=y_test_flat[sort_te],
        y_pred_sorted=y_pred_test[sort_te],
        elapsed_sec=time.perf_counter() - t0,
    )


# =============================================================================
# 4. EXPERIMENTOS INTERACTIVOS: SERIES DE TIEMPO (CELDAS 26–32)
# =============================================================================

def run_time_series_single_model_experiment(
    experiment_id: str = "exp3_celda31",
    architecture: str = "DNN",
    epochs: int = 20,
    batch_size: int = 16,
    w: int = 1000,
    p: int = 200,
    n_pasos: int = 10,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> TimeSeriesExperimentResult:
    """
    Entrena y evalúa UNA arquitectura seleccionada ('DNN', 'RNN', 'LSTM' o 'GRU')
    bajo el esquema metodológico de uno de los 4 experimentos del notebook:
    - 'exp1_celda29': Coseno 40,000 muestras, paso p=200, 32 unidades recurrentes (64 DNN).
    - 'exp2_celda30': Coseno 40,000 muestras, división cronológica 80/20, EarlyStopping + ReduceLROnPlateau.
    - 'exp3_celda31': Sensor ambiental sintético (N=16,000), Z-score sobre train (75%), predicción directa y autorregresiva.
    - 'exp4_celda32': Sensor ambiental sintético (N=40,000), división 70/15/15, paso=50, 64 unidades en todos los modelos.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    t0 = time.perf_counter()
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    horizonte = n_pasos * p

    # 1. Preparar datos según el experimento original seleccionado
    if experiment_id in ("exp1_celda29", "exp2_celda30"):
        fs = 10000
        f = 2.0
        t = np.arange(-2.0, 2.0, 1.0 / fs, dtype=np.float32)
        senal = np.cos(2.0 * np.pi * f * t).astype(np.float32)
        media, desviacion = 0.0, 1.0

        if experiment_id == "exp1_celda29":
            x_tr_list, y_tr_list, x_te_list, y_te_list = [], [], [], []
            for i in range(0, senal.shape[0] - w - 2 * p + 1, p):
                x_tr_list.append(senal[i : i + w])
                y_tr_list.append(senal[i + w : i + w + p])
                x_te_list.append(senal[i + w : i + w + p])
                y_te_list.append(senal[i + w + p : i + w + 2 * p])
            X_all = np.asarray(x_tr_list, dtype=np.float32)
            Y_all = np.asarray(y_tr_list, dtype=np.float32)
            n_val = max(1, int(len(X_all) * 0.2))
            x_train_st, y_train_st = X_all[:-n_val], Y_all[:-n_val]
            x_val_st, y_val_st = X_all[-n_val:], Y_all[-n_val:]
            serie_eval_norm = senal[int(len(senal) * 0.8) :]
            units = 64 if architecture == "DNN" else 32
        else:
            limite = int(len(senal) * 0.8)
            senal_train = senal[:limite]
            senal_test = senal[limite:]
            X_list, Y_list = [], []
            for i in range(0, len(senal_train) - w - p + 1, p):
                X_list.append(senal_train[i : i + w])
                Y_list.append(senal_train[i + w : i + w + p])
            X_all = np.asarray(X_list, dtype=np.float32)
            Y_all = np.asarray(Y_list, dtype=np.float32)
            n_val = max(1, int(len(X_all) * 0.2))
            x_train_st, y_train_st = X_all[:-n_val], Y_all[:-n_val]
            x_val_st, y_val_st = X_all[-n_val:], Y_all[-n_val:]
            serie_eval_norm = senal_test
            units = 64 if architecture == "DNN" else 32

    elif experiment_id == "exp3_celda31":
        n = 16000
        t = np.arange(n, dtype=np.float32)
        serie = (
            20.0
            + 0.000025 * t
            + 0.6 * np.sin(2.0 * np.pi * t / 2400.0)
            + 0.15 * np.sin(2.0 * np.pi * t / 450.0)
            + 0.025 * np.random.randn(n)
        ).astype(np.float32)
        limite = int(n * 0.75)
        serie_train = serie[:limite]
        serie_test = serie[limite:]
        media = float(serie_train.mean())
        desviacion = float(serie_train.std())
        serie_train_norm = (serie_train - media) / desviacion
        serie_eval_norm = (serie_test - media) / desviacion

        X_list, Y_list = [], []
        for i in range(0, len(serie_train_norm) - w - p + 1, 100):
            X_list.append(serie_train_norm[i : i + w])
            Y_list.append(serie_train_norm[i + w : i + w + p])
        X_all = np.asarray(X_list, dtype=np.float32)
        Y_all = np.asarray(Y_list, dtype=np.float32)
        n_val = max(1, int(len(X_all) * 0.2))
        x_train_st, y_train_st = X_all[:-n_val], Y_all[:-n_val]
        x_val_st, y_val_st = X_all[-n_val:], Y_all[-n_val:]
        units = 64 if architecture == "DNN" else 32

    else:  # exp4_celda32
        n = 40000
        t = np.arange(n, dtype=np.float32)
        serie = (
            20.0
            + 0.000025 * t
            + 0.6 * np.sin(2.0 * np.pi * t / 2400.0)
            + 0.15 * np.sin(2.0 * np.pi * t / 450.0)
            + 0.025 * np.random.randn(n)
        ).astype(np.float32)
        limite_train = int(n * 0.70)
        limite_val = int(n * 0.85)
        serie_train = serie[:limite_train]
        serie_val = serie[limite_train:limite_val]
        serie_test = serie[limite_val:]
        media = float(serie_train.mean())
        desviacion = float(serie_train.std())
        train_norm = (serie_train - media) / desviacion
        val_norm = (serie_val - media) / desviacion
        serie_eval_norm = (serie_test - media) / desviacion

        def _make_win(sig, step_w=50):
            xl, yl = [], []
            for i in range(0, len(sig) - w - p + 1, step_w):
                xl.append(sig[i : i + w])
                yl.append(sig[i + w : i + w + p])
            return np.asarray(xl, dtype=np.float32), np.asarray(yl, dtype=np.float32)

        x_train_st, y_train_st = _make_win(train_norm, 50)
        x_val_st, y_val_st = _make_win(val_norm, 50)
        units = 64

    def _desnorm(arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=np.float32) * desviacion + media

    # 2. Construir únicamente la arquitectura seleccionada
    if architecture == "DNN":
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(w,)),
                tf.keras.layers.Dense(units, activation="relu"),
                tf.keras.layers.Dense(p),
            ],
            name="DNN",
        )
        in_train, in_val = x_train_st, x_val_st
    elif architecture == "RNN":
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(w, 1)),
                tf.keras.layers.SimpleRNN(units),
                tf.keras.layers.Dense(p),
            ],
            name="RNN",
        )
        in_train, in_val = x_train_st[..., np.newaxis], x_val_st[..., np.newaxis]
    elif architecture == "LSTM":
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(w, 1)),
                tf.keras.layers.LSTM(units),
                tf.keras.layers.Dense(p),
            ],
            name="LSTM",
        )
        in_train, in_val = x_train_st[..., np.newaxis], x_val_st[..., np.newaxis]
    elif architecture == "GRU":
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(w, 1)),
                tf.keras.layers.GRU(units),
                tf.keras.layers.Dense(p),
            ],
            name="GRU",
        )
        in_train, in_val = x_train_st[..., np.newaxis], x_val_st[..., np.newaxis]
    else:
        raise ValueError(f"Arquitectura no soportada: {architecture}")

    total_params = int(model.count_params())
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
    )

    callbacks = []
    if experiment_id != "exp1_celda29":
        patience_es = 10 if experiment_id == "exp3_celda31" else 15
        patience_lr = 5 if experiment_id == "exp3_celda31" else 6
        callbacks.extend(
            [
                EarlyStopping(monitor="val_loss", patience=patience_es, restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=patience_lr, min_lr=1e-5),
            ]
        )

    if progress_callback is not None:
        class _ProgressCB(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                progress_callback(epoch + 1, epochs, float(logs.get("val_loss", logs.get("loss", 0.0))))

        callbacks.append(_ProgressCB())

    history = model.fit(
        in_train,
        y_train_st,
        validation_data=(in_val, y_val_st),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=(experiment_id == "exp1_celda29"),
        verbose=0,
    )

    train_loss_hist = [float(v) for v in history.history.get("loss", [])]
    val_loss_hist = [float(v) for v in history.history.get("val_loss", [])]
    best_val_mse = min(val_loss_hist) if val_loss_hist else 0.0

    # 3. Evaluación en ventana de prueba no vista (predicción directa y autorregresiva)
    def _predict_one(win_1d: np.ndarray) -> np.ndarray:
        arr = np.asarray(win_1d, dtype=np.float32).reshape(1, w)
        if architecture != "DNN":
            arr = arr.reshape(1, w, 1)
        return np.asarray(model(arr, training=False)).flatten()

    ventana_inicial = serie_eval_norm[:w]
    real_futuro = serie_eval_norm[w : w + horizonte]

    pred_direct_norm = _predict_one(ventana_inicial)
    y_true_direct = _desnorm(real_futuro[:p])
    y_pred_direct = _desnorm(pred_direct_norm)
    direct_mse = float(np.mean((y_true_direct - y_pred_direct) ** 2))
    direct_mae = float(np.mean(np.abs(y_true_direct - y_pred_direct)))

    t_initial = np.arange(w)
    t_direct = np.arange(w, w + p)

    # Predicción autorregresiva en n_pasos bloques de p muestras
    if len(real_futuro) >= horizonte:
        ventana = ventana_inicial.copy()
        preds_norm: List[float] = []
        for _ in range(n_pasos):
            step_pred = _predict_one(ventana)
            preds_norm.extend(step_pred.tolist())
            ventana = np.concatenate([ventana[p:], step_pred])

        y_pred_autoreg = _desnorm(np.asarray(preds_norm, dtype=np.float32))
        y_true_autoreg = _desnorm(real_futuro[:horizonte])
        autoreg_mse = float(np.mean((y_true_autoreg - y_pred_autoreg) ** 2))
        autoreg_mae = float(np.mean(np.abs(y_true_autoreg - y_pred_autoreg)))
        t_autoreg = np.arange(w, w + horizonte)
    else:
        y_pred_autoreg = None
        y_true_autoreg = None
        autoreg_mse = None
        autoreg_mae = None
        t_autoreg = None

    del model
    tf.keras.backend.clear_session()
    gc.collect()

    return TimeSeriesExperimentResult(
        experiment_id=experiment_id,
        architecture=architecture,
        total_params=total_params,
        w=w,
        p=p,
        epochs_requested=epochs,
        epochs_run=len(train_loss_hist),
        batch_size=batch_size,
        units=units,
        train_windows=(int(x_train_st.shape[0]), int(x_train_st.shape[1])),
        val_windows=(int(x_val_st.shape[0]), int(x_val_st.shape[1])),
        train_loss_history=train_loss_hist,
        val_loss_history=val_loss_hist,
        best_val_mse=best_val_mse,
        direct_mse=direct_mse,
        direct_mae=direct_mae,
        autoreg_steps=n_pasos,
        autoreg_mse=autoreg_mse,
        autoreg_mae=autoreg_mae,
        t_initial=t_initial,
        y_initial=_desnorm(ventana_inicial),
        t_direct=t_direct,
        y_true_direct=y_true_direct,
        y_pred_direct=y_pred_direct,
        t_autoreg=t_autoreg,
        y_true_autoreg=y_true_autoreg,
        y_pred_autoreg=y_pred_autoreg,
        elapsed_sec=time.perf_counter() - t0,
    )
