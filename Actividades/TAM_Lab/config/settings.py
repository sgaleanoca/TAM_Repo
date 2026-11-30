"""
Configuración centralizada, rutas relativas portables, identidad visual
y diagnóstico ligero del sistema para TAM Lab.

Importante:
- Este módulo NO importa TensorFlow, Keras, ChromaDB ni LangChain en el arranque
  para garantizar un inicio inmediato y bajo consumo de RAM.
- TAM Lab es 100 % autónomo y NO depende ni referencia los directorios de los
  proyectos originales (`Scratchpad`, `task_MNIST`, `CircuitAI`).
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


# =============================================================================
# 1. RUTAS RELATIVAS PORTABLES (EXCLUSIVAMENTE DENTRO DE TAM_Lab)
# =============================================================================

BASE_DIR: Path = Path(__file__).resolve().parent.parent

ASSETS_DIR: Path = BASE_DIR / "assets"
NOTEBOOKS_DIR: Path = ASSETS_DIR / "notebooks"
SCRATCHPAD_NOTEBOOK_PATH: Path = NOTEBOOKS_DIR / "scratchpad_General.ipynb"

MNIST_ASSETS_DIR: Path = ASSETS_DIR / "mnist"
MNIST_MODELS_DIR: Path = MNIST_ASSETS_DIR / "models"
MNIST_MLP_MODEL_PATH: Path = MNIST_MODELS_DIR / "mnist_mlp.keras"
MNIST_MLP_METRICS_PATH: Path = MNIST_MODELS_DIR / "training_metrics.json"
MNIST_CNN_MODEL_PATH: Path = MNIST_MODELS_DIR / "mnist_cnn.keras"
MNIST_CNN_METRICS_PATH: Path = MNIST_MODELS_DIR / "cnn_training_metrics.json"
MNIST_SAMPLES_DIR: Path = MNIST_ASSETS_DIR / "sample_images"
MNIST_IMAGES_DIR: Path = MNIST_ASSETS_DIR / "images"
MNIST_REPORTS_DIR: Path = MNIST_ASSETS_DIR / "reports"

CIRCUITAI_CORE_DIR: Path = BASE_DIR / "core" / "circuitai"
RAG_CACHE_DIR: Path = BASE_DIR / ".rag_cache"


# =============================================================================
# 2. METADATOS ACADÉMICOS Y NAVEGACIÓN
# =============================================================================

APP_TITLE: str = "TAM Lab — Teoría del Aprendizaje de Máquina"
APP_SUBTITLE: str = (
    "Universidad Nacional de Colombia · Sede Manizales · "
    "Ingeniería Electrónica · Periodo Académico 2026-II"
)

NAVIGATION_SECTIONS: List[str] = [
    "Inicio",
    "Scratchpad",
    "MNIST",
    "CircuitAI",
]

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
REQUIRED_OLLAMA_MODELS: List[str] = [
    "circuitai",
    "llama-documental",
    "qwen2.5:1.5b",
    "llama3.2:1b",
    "nomic-embed-text",
]


# =============================================================================
# 3. SUMAS DE VERIFICACIÓN SHA-256 ESPERADAS DE LOS ACTIVOS INTERNOS DE TAM_Lab
# =============================================================================

EXPECTED_INTERNAL_SHA256: List[Dict[str, str]] = [
    {
        "label": "Notebook Scratchpad (scratchpad_General.ipynb)",
        "rel_path": "assets/notebooks/scratchpad_General.ipynb",
        "sha256": "41aea71f021bc11185ffa5f665a3f38e1275b9847ffe66677738ae2838c6f003",
        "origin": "Copia íntegra del notebook original",
    },
    {
        "label": "Modelo MLP MNIST (mnist_mlp.keras)",
        "rel_path": "assets/mnist/models/mnist_mlp.keras",
        "sha256": "e44cbfc8d69be16a137bb5b3e7e3f028852da48acea12f0b6c877ed84d0a5772",
        "origin": "Copia íntegra de pesos preentrenados",
    },
    {
        "label": "Modelo CNN MNIST (mnist_cnn.keras)",
        "rel_path": "assets/mnist/models/mnist_cnn.keras",
        "sha256": "9c22cc64ea88d85be0f0e068a576e97f283b7cb227dfec02525ca2ae50b1b121",
        "origin": "Copia íntegra de pesos preentrenados",
    },
    {
        "label": "Métricas MLP (training_metrics.json)",
        "rel_path": "assets/mnist/models/training_metrics.json",
        "sha256": "856c5f10df9158dd99f5985b51edff8b4386dcd5c95ebeb3940370f1324c009b",
        "origin": "Copia íntegra de métricas originales",
    },
    {
        "label": "Métricas CNN (cnn_training_metrics.json)",
        "rel_path": "assets/mnist/models/cnn_training_metrics.json",
        "sha256": "fa924d1039dc56555b116f255df7ca59c8ffee7817dcf2a0f3059756e0df7904",
        "origin": "Copia íntegra de métricas originales",
    },
    {
        "label": "Prompts CircuitAI (core/circuitai/prompts.py)",
        "rel_path": "core/circuitai/prompts.py",
        "sha256": "90d279d0aaf91c7f28e7eebba0d4e248ab9eb4f868cca8faf0b96692e989bf80",
        "origin": "Copia íntegra de PROMPT_CLASIFICADOR y MENSAJE_RECHAZO",
    },
    {
        "label": "Modelfile Circuitos (core/circuitai/Modelfile)",
        "rel_path": "core/circuitai/Modelfile",
        "sha256": "733c71cc97ebfb7bebb69f0f522ceb8fe807e2be43d60038b62abed91b2e5866",
        "origin": "Copia íntegra de especificación Ollama",
    },
    {
        "label": "Modelfile Documental (core/circuitai/Modelfile.documental)",
        "rel_path": "core/circuitai/Modelfile.documental",
        "sha256": "8f1b6d39d7579e68ca3993711e6a7e876c6629ba5a3f56c8851ac61978089ba0",
        "origin": "Copia íntegra de especificación Ollama",
    },
    {
        "label": "Agente Circuitos (core/circuitai/modelo.py)",
        "rel_path": "core/circuitai/modelo.py",
        "sha256": "5c1f16612177d0d91f60ea247180fed2a2c04b93e2d0f536fcd98d7d16fc2668",
        "origin": "Adaptado (importación relativa core.circuitai.prompts)",
    },
    {
        "label": "Motor RAG (core/circuitai/rag.py)",
        "rel_path": "core/circuitai/rag.py",
        "sha256": "f38872e2368f9463f479fb2e352dc235fcc30cc95d1d08d44dd84ceca83f7306",
        "origin": "Adaptado (caché vectorial aislada en TAM_Lab/.rag_cache)",
    },
]


# =============================================================================
# 4. ESTILOS VISUALES ACADÉMICOS (COMPATIBLES CON TEMA CLARO Y OSCURO)
# =============================================================================

ACADEMIC_CSS: str = """
<style>
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.0rem;
        max-width: 1280px;
    }
    .tam-header-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 1.1rem 1.45rem;
        border-radius: 8px;
        border-left: 5px solid #0284c7;
        margin-bottom: 0.75rem;
    }
    .tam-header-title {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
        letter-spacing: -0.01em;
        color: #f8fafc;
    }
    .tam-header-subtitle {
        font-size: 0.9rem;
        color: #cbd5e1;
        margin: 0;
    }
    .tam-badge {
        display: inline-block;
        padding: 0.16rem 0.62rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.35rem;
    }
    .tam-badge-orig {
        background-color: rgba(37, 99, 235, 0.14);
        color: #2563eb;
        border: 1px solid rgba(37, 99, 235, 0.4);
    }
    .tam-badge-comp {
        background-color: rgba(217, 119, 6, 0.14);
        color: #d97706;
        border: 1px solid rgba(217, 119, 6, 0.4);
    }
    .tam-badge-exp {
        background-color: rgba(22, 163, 74, 0.14);
        color: #16a34a;
        border: 1px solid rgba(22, 163, 74, 0.4);
    }
    @media (prefers-color-scheme: dark) {
        .tam-badge-orig {
            color: #93c5fd;
            border-color: rgba(147, 197, 253, 0.45);
        }
        .tam-badge-comp {
            color: #fcd34d;
            border-color: rgba(252, 211, 77, 0.45);
        }
        .tam-badge-exp {
            color: #86efac;
            border-color: rgba(134, 239, 172, 0.45);
        }
    }
</style>
"""


# =============================================================================
# 5. DIAGNÓSTICO LIGERO Y VERIFICACIÓN CRIPTOGRÁFICA BAJO DEMANDA
# =============================================================================

@dataclass
class SystemDiagnostic:
    """
    Estado de recursos del sistema obtenido sin cargar modelos pesados.
    Separa explícitamente la comprobación de existencia de archivos de la
    disponibilidad de recursos de hardware/servicios y de la verificación SHA-256.
    """

    python_version: str
    platform_info: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    ollama_binary_found: bool
    ollama_service_active: bool
    ollama_models_available: List[str]
    assets_status: Dict[str, bool]


def _get_memory_info_gb() -> tuple[float, float]:
    """Lee `/proc/meminfo` en Linux sin dependencias externas."""
    total_kb = 0
    avail_kb = 0
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        try:
            for line in meminfo_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
        except Exception:
            pass
    return round(total_kb / (1024 * 1024), 2), round(avail_kb / (1024 * 1024), 2)


def _check_ollama_lightweight(timeout_sec: float = 0.8) -> tuple[bool, bool, List[str]]:
    """
    Verifica si el binario `ollama` existe y consulta `/api/tags` con timeout corto
    para conocer si el servicio está activo sin cargar ningún modelo en memoria.
    """
    binary_found = shutil.which("ollama") is not None
    service_active = False
    models: List[str] = []

    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                import json

                service_active = True
                payload = json.loads(resp.read().decode("utf-8"))
                for item in payload.get("models", []):
                    name = item.get("name", "")
                    if name:
                        models.append(name)
    except (urllib.error.URLError, TimeoutError, Exception):
        if binary_found:
            try:
                res = subprocess.run(
                    ["ollama", "list"],
                    capture_output=True,
                    text=True,
                    timeout=1.2,
                    check=False,
                )
                if res.returncode == 0:
                    service_active = True
                    lines = res.stdout.strip().splitlines()
                    for line in lines[1:]:
                        parts = line.split()
                        if parts:
                            models.append(parts[0])
            except Exception:
                pass

    return binary_found, service_active, models


def get_lightweight_diagnostic() -> SystemDiagnostic:
    """
    Ejecuta una inspección rápida de existencia de archivos internos de `TAM_Lab`,
    memoria RAM, CPU y disponibilidad del servicio local de Ollama sin importar
    TensorFlow ni depender de los directorios originales.
    """
    total_gb, avail_gb = _get_memory_info_gb()
    ollama_bin, ollama_up, ollama_models = _check_ollama_lightweight()

    sample_pngs = list(MNIST_SAMPLES_DIR.glob("*.png")) if MNIST_SAMPLES_DIR.exists() else []
    photo_jpgs = list(MNIST_IMAGES_DIR.glob("*.jpg")) if MNIST_IMAGES_DIR.exists() else []

    assets_status = {
        "Notebook Scratchpad (assets/notebooks/scratchpad_General.ipynb)": SCRATCHPAD_NOTEBOOK_PATH.is_file(),
        "Modelo MLP MNIST (assets/mnist/models/mnist_mlp.keras)": MNIST_MLP_MODEL_PATH.is_file(),
        "Modelo CNN MNIST (assets/mnist/models/mnist_cnn.keras)": MNIST_CNN_MODEL_PATH.is_file(),
        "Métricas de entrenamiento JSON (MLP y CNN)": (
            MNIST_MLP_METRICS_PATH.is_file() and MNIST_CNN_METRICS_PATH.is_file()
        ),
        "Galería manuscrita MNIST (26 muestras PNG + 3 fotos JPG)": (
            len(sample_pngs) >= 26 and len(photo_jpgs) >= 3
        ),
        "Reportes experimentales MNIST (REPORTE_PRUEBAS.md y test_results.json)": (
            (MNIST_REPORTS_DIR / "REPORTE_PRUEBAS.md").is_file()
            and (MNIST_REPORTS_DIR / "test_results.json").is_file()
        ),
        "Módulos y Modelfiles de CircuitAI (core/circuitai/)": (
            (CIRCUITAI_CORE_DIR / "modelo.py").is_file()
            and (CIRCUITAI_CORE_DIR / "rag.py").is_file()
            and (CIRCUITAI_CORE_DIR / "prompts.py").is_file()
            and (CIRCUITAI_CORE_DIR / "Modelfile").is_file()
            and (CIRCUITAI_CORE_DIR / "Modelfile.documental").is_file()
        ),
    }

    return SystemDiagnostic(
        python_version=platform.python_version(),
        platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_cores=os.cpu_count() or 1,
        ram_total_gb=total_gb,
        ram_available_gb=avail_gb,
        ollama_binary_found=ollama_bin,
        ollama_service_active=ollama_up,
        ollama_models_available=ollama_models,
        assets_status=assets_status,
    )


def verify_internal_assets_sha256() -> List[Dict[str, str]]:
    """
    Calcula realmente en tiempo de ejecución el hash criptográfico SHA-256 de los
    10 archivos críticos internos de `TAM_Lab` (~2.2 MB total) y los compara contra
    las firmas registradas durante la integración.
    """
    results: List[Dict[str, str]] = []
    for item in EXPECTED_INTERNAL_SHA256:
        file_path = BASE_DIR / item["rel_path"]
        expected = item["sha256"]
        if not file_path.is_file():
            results.append(
                {
                    "Archivo interno": item["label"],
                    "Ruta relativa": item["rel_path"],
                    "Origen": item["origin"],
                    "SHA-256 calculado": "Archivo no encontrado",
                    "Verificación criptográfica": "Ausente",
                }
            )
            continue

        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        matches = digest == expected
        results.append(
            {
                "Archivo interno": item["label"],
                "Ruta relativa": item["rel_path"],
                "Origen": item["origin"],
                "SHA-256 calculado": f"{digest[:16]}...{digest[-8:]}",
                "Verificación criptográfica": (
                    "SHA-256 verificado (Coincide)" if matches else "Discrepancia SHA-256"
                ),
            }
        )
    return results
