"""Registro experimental local; independiente de Pygame y del reconocedor."""
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path


class MatchMetrics:
    def __init__(self, directory, assistance, seed=None):
        self.seed = seed
        self.id = uuid.uuid4().hex
        self.path = Path(directory) / f'{self.id}.jsonl'
        self.modes = {bool(assistance)}
        self.mode = bool(assistance)
        self.duration = 0.0
        self.mode_time = {'ON': 0.0, 'OFF': 0.0}
        self.counts = dict.fromkeys(('strokes', 'hybrid_accepted', 'rule_blocked',
            'authorized', 'no_hit', 'hits', 'targets', 'defeated', 'lives_lost',
            'advice_opportunities', 'advice_matches', 'shields_used', 'pulses_used', 'pulse_advice_followed'), 0)
        self.latencies = []
        self.closed = False
        self.failed = False
        self.emit('start', assistance=self.mode, build='16.6-pilot', seed=self.seed)

    def emit(self, event, **data):
        if self.failed:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(schema=4, match_id=self.id, event=event,
                    utc=datetime.now(timezone.utc).isoformat(),
                    game_seconds=round(self.duration, 4), **data),
                    ensure_ascii=False, allow_nan=False) + '\n')
        except (OSError, ValueError, TypeError) as e:
            self.failed = True
            print(f'Metricas no disponibles: {e}')

    def tick(self, dt):
        if not self.closed:
            self.duration += dt
            self.mode_time['ON' if self.mode else 'OFF'] += dt

    def toggle(self, enabled):
        if self.closed:
            return
        self.mode = bool(enabled)
        # Cambiar antes de jugar no convierte una partida en mixta.
        if self.duration == 0 and self.counts['strokes'] == 0:
            self.modes = {self.mode}
        else:
            self.modes.add(self.mode)
        self.emit('assistance', enabled=self.mode)

    def stroke(self, result, advice):
        if self.closed:
            return
        d = result['decision']; a = result['spell_authorization']
        combat = result.get('combat', {})
        accepted = bool(d['accepted']); authorized = bool(a['authorized'])
        hits = int(combat.get('hits', 0)); defeated = int(combat.get('defeated', 0))
        c = self.counts
        c['strokes'] += 1; c['hybrid_accepted'] += accepted
        c['rule_blocked'] += accepted and not authorized
        c['authorized'] += authorized; c['no_hit'] += authorized and hits == 0
        c['hits'] += hits; c['targets'] += int(combat.get('targets', 0)); c['defeated'] += defeated
        if self.mode and advice:
            c['advice_opportunities'] += 1
            c['advice_matches'] += authorized and a['rune'] == advice
        latency = float(result['latency_ms'])
        if math.isfinite(latency):
            self.latencies.append(latency)
        self.emit('stroke', assistance=self.mode, advice=advice if self.mode else None,
            candidate=(result.get('prediction') or {}).get('class_name'),
            hybrid_accepted=accepted, hybrid_reason=d.get('reason'),
            authorized=authorized, rune=a['rune'], rule_reason=a['reason'],
            closure_ratio=a['closure_ratio'], hits=hits, targets=int(combat.get('targets', 0)), defeated=defeated,
            core_energy=combat.get('core_energy'),
            latency_ms=latency if math.isfinite(latency) else None)

    def core_event(self, action, energy, advised=False):
        if self.closed:
            return
        self.counts['shields_used' if action == 'shield' else 'pulses_used'] += 1
        if action == 'pulse' and self.mode and advised:
            self.counts['pulse_advice_followed'] += 1
        self.emit('core', action=action, energy=energy, assistance=self.mode,
                  advised=bool(advised and self.mode))

    def damage(self, lives):
        if not self.closed:
            self.counts['lives_lost'] += 1
            self.emit('damage', lives=lives)

    def finish(self, reason, score, level, lives):
        if self.closed:
            return
        self.closed = True
        mode = 'MIXED' if len(self.modes)>1 else ('ON' if True in self.modes else 'OFF')
        self.emit('summary', reason=reason, mode=mode, mode_seconds=self.mode_time, seed=self.seed, build='16.6-pilot',
            score=score, level=level, lives=lives, **self.counts,
            mean_latency_ms=sum(self.latencies)/len(self.latencies) if self.latencies else None)
        if not self.failed:
            print(f'Metricas guardadas: {self.path}')
