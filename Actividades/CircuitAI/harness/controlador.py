import json
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def skill(nombre):
    if nombre not in ('circuitos', 'documental'):
        raise ValueError('Skill desconocida')
    return (BASE / 'skills' / f'{nombre}.md').read_text(encoding='utf-8')


def ejecutar(modelo, prompt, timeout=180):
    return subprocess.run(
        ['ollama', 'run', modelo, prompt], capture_output=True,
        text=True, check=True, timeout=timeout
    ).stdout.strip()


def datos(**kwargs):
    return json.dumps(kwargs, ensure_ascii=False)


def decision(invocar, instrucciones, **contenido):
    """Falla cerrada ante etiquetas inesperadas."""
    try:
        return invocar(instrucciones, datos(**contenido)).strip().upper() == 'VALIDO'
    except Exception:
        return False
