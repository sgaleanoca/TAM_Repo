"""
Extractor y cargador en caché del cuaderno original `scratchpad_General.ipynb`.

Este módulo lee exclusivamente el archivo JSON del notebook ubicado en
`TAM_Lab/assets/notebooks/scratchpad_General.ipynb` sin importar TensorFlow
ni ejecutar código. Recupera:
- Celdas Markdown y código fuente Python exacto.
- Salidas textuales (`stream`, `execute_result`, `display_data` en texto/HTML)
  limpiando secuencias de escape ANSI para su presentación académica.
- Imágenes `image/png` codificadas en base64 almacenadas en las celdas.
- Errores o interrupciones (`KeyboardInterrupt`) registrados en la sesión original.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st

from config.settings import SCRATCHPAD_NOTEBOOK_PATH


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def strip_ansi(text: str) -> str:
    """Elimina códigos de color/formato ANSI de las salidas de consola de Keras/Jupyter."""
    return _ANSI_ESCAPE_RE.sub("", text)


@dataclass
class NotebookOutput:
    """Representa una salida individual almacenada dentro de una celda del notebook."""

    output_type: str  # 'stream', 'display_data', 'execute_result', 'error'
    text: str = ""
    html: str = ""
    png_bytes: Optional[bytes] = None
    error_name: str = ""
    error_value: str = ""


@dataclass
class NotebookCell:
    """Representa una celda (markdown o code) del notebook original."""

    index: int
    cell_type: str  # 'markdown' | 'code'
    source: str
    execution_count: Optional[int] = None
    outputs: List[NotebookOutput] = field(default_factory=list)

    @property
    def has_outputs(self) -> bool:
        return len(self.outputs) > 0

    @property
    def png_images(self) -> List[bytes]:
        return [o.png_bytes for o in self.outputs if o.png_bytes is not None]

    @property
    def text_outputs(self) -> List[str]:
        texts: List[str] = []
        for o in self.outputs:
            if o.output_type == "stream" and o.text.strip():
                texts.append(o.text)
            elif o.output_type in ("display_data", "execute_result") and o.text.strip():
                # Ignorar representaciones triviales de figuras cuando ya hay PNG
                if o.png_bytes is not None and o.text.strip().startswith("<Figure"):
                    continue
                if o.text.strip().startswith("<matplotlib."):
                    continue
                texts.append(o.text)
            elif o.output_type == "error":
                texts.append(f"[{o.error_name}] {o.error_value}".strip())
        return texts


@dataclass
class ScratchpadSectionData:
    """Agrupa las celdas de una de las 5 secciones del notebook original."""

    key: str
    title: str
    cell_range: Tuple[int, int]  # (inicio_inclusivo, fin_inclusivo)
    cells: List[NotebookCell]

    @property
    def code_cells(self) -> List[NotebookCell]:
        return [c for c in self.cells if c.cell_type == "code"]

    @property
    def combined_code(self) -> str:
        parts = []
        for c in self.code_cells:
            parts.append(f"# --- Celda {c.index} ---\n{c.source.strip()}")
        return "\n\n".join(parts)

    @property
    def all_png_images(self) -> List[Tuple[int, int, bytes]]:
        """Devuelve lista de `(cell_index, img_order, png_bytes)`."""
        imgs: List[Tuple[int, int, bytes]] = []
        for c in self.cells:
            for idx, img in enumerate(c.png_images):
                imgs.append((c.index, idx + 1, img))
        return imgs


# Mapa exacto de las 5 secciones en las 33 celdas (índices 0 a 32) de scratchpad_General.ipynb
SECTION_DEFINITIONS: Dict[str, Tuple[str, int, int]] = {
    "densa": ("1. Red Neuronal Densa (MLP)", 0, 4),
    "cnn": ("2. Red Neuronal Convolucional (CNN)", 5, 13),
    "regresion": ("3. Regresión Lineal", 14, 18),
    "coseno": ("4. Aproximación de Función Coseno", 19, 24),
    "series": ("5. Predicción de Series Temporales", 25, 32),
}


def _parse_cell_outputs(raw_outputs: list) -> List[NotebookOutput]:
    parsed: List[NotebookOutput] = []
    for raw in raw_outputs:
        otype = raw.get("output_type", "")
        if otype == "stream":
            raw_text = "".join(raw.get("text", []))
            parsed.append(
                NotebookOutput(
                    output_type="stream",
                    text=strip_ansi(raw_text),
                )
            )
        elif otype in ("display_data", "execute_result"):
            data = raw.get("data", {})
            raw_txt = "".join(data.get("text/plain", []))
            raw_html = "".join(data.get("text/html", []))
            png_b64 = data.get("image/png")
            png_bytes: Optional[bytes] = None
            if png_b64:
                if isinstance(png_b64, list):
                    png_b64 = "".join(png_b64)
                try:
                    png_bytes = base64.b64decode(png_b64)
                except Exception:
                    png_bytes = None
            parsed.append(
                NotebookOutput(
                    output_type=otype,
                    text=strip_ansi(raw_txt),
                    html=raw_html,
                    png_bytes=png_bytes,
                )
            )
        elif otype == "error":
            parsed.append(
                NotebookOutput(
                    output_type="error",
                    error_name=raw.get("ename", "Error"),
                    error_value=strip_ansi(raw.get("evalue", "")),
                )
            )
    return parsed


@st.cache_data(show_spinner=False)
def load_scratchpad_notebook(
    notebook_path: str = str(SCRATCHPAD_NOTEBOOK_PATH),
) -> Dict[str, ScratchpadSectionData]:
    """
    Lee y estructura en caché las 33 celdas de `scratchpad_General.ipynb` en sus 5 secciones.
    No ejecuta ninguna celda ni importa TensorFlow.
    """
    path = Path(notebook_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró la copia del notebook en '{path}'. "
            "Verifique el directorio TAM_Lab/assets/notebooks/."
        )

    raw_nb = json.loads(path.read_text(encoding="utf-8"))
    raw_cells = raw_nb.get("cells", [])

    all_cells: List[NotebookCell] = []
    for idx, rc in enumerate(raw_cells):
        ctype = rc.get("cell_type", "code")
        source = "".join(rc.get("source", []))
        exec_count = rc.get("execution_count")
        outputs = _parse_cell_outputs(rc.get("outputs", []))
        all_cells.append(
            NotebookCell(
                index=idx,
                cell_type=ctype,
                source=source,
                execution_count=exec_count,
                outputs=outputs,
            )
        )

    sections: Dict[str, ScratchpadSectionData] = {}
    for key, (title, start_idx, end_idx) in SECTION_DEFINITIONS.items():
        sec_cells = [c for c in all_cells if start_idx <= c.index <= end_idx]
        sections[key] = ScratchpadSectionData(
            key=key,
            title=title,
            cell_range=(start_idx, end_idx),
            cells=sec_cells,
        )

    return sections
