import json
import re


def espacios(texto):
    return re.sub(r'\s+', ' ', texto).strip()


def validar_citas(salida, fragmentos):
    """Solo admite texto literal de los fragmentos, nunca prosa generada."""
    try:
        obj = json.loads(salida)
        if not isinstance(obj, dict) or set(obj) != {'citas'}:
            return []
        citas = obj['citas']
        if not isinstance(citas, list) or not 1 <= len(citas) <= 4:
            return []
        mapa = {f['id']: f for f in fragmentos}
        resultado = []
        for cita in citas:
            if not isinstance(cita, dict) or set(cita) != {'id', 'texto'}:
                return []
            if type(cita['id']) is not int or not isinstance(cita['texto'], str):
                return []
            fuente = mapa.get(cita['id'])
            texto = espacios(cita['texto'])
            if not fuente or len(texto) < 10 or texto not in espacios(fuente['texto']):
                return []
            if not isinstance(fuente['pagina'], int) or fuente['pagina'] < 1:
                return []
            item = {'id': fuente['id'], 'pagina': fuente['pagina'], 'texto': texto}
            if item not in resultado:
                resultado.append(item)
        return resultado
    except (ValueError, TypeError, KeyError):
        return []
