"""Deterministic offline camera/morph experiments, not FractalSync runtime state.

Normalized t is a presentation test coordinate. Rendering budgets never enter
these equations. Changing a path requires rechecking the joint morphology.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRESETS = {p['id']: p for p in json.loads((HERE / 'presets.json').read_text())}
DETAIL_TARGET = json.loads((HERE / 'detail-target.json').read_text())
DETAIL_PRESET = json.loads((HERE / 'detail-presets.json').read_text())[0]


def unit(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Degenerate camera vector')
    return vector / length


def sample_flight(candidate: str, t: float) -> dict:
    """Return a complete state for one of the four fixed experiments."""
    if candidate not in PRESETS or not 0.0 <= t <= 1.0:
        raise ValueError('Expected candidate A/B/C/D and t in [0,1]')
    preset = copy.deepcopy(PRESETS[candidate])
    u = preset['uniforms']
    eye = np.asarray(u['Eye'], dtype=float)
    forward = unit(np.asarray(u['Target']) - eye)
    right = unit(np.cross(forward, u['Up']))
    up = unit(np.cross(right, forward))
    s = math.sin(math.pi * t)
    wave = math.sin(2.0 * math.pi * t)
    look = forward

    if candidate == 'A':
        eye += 1.5*t*forward + .05*s*right + .02*wave*up
        look = unit(forward + .1*s*right)
        u['Scale'] += .025*wave
    elif candidate in ('B', 'C'):
        path = preset['path']
        eye += path['forward_distance']*t*forward
        u[path['morph_uniform']] += path['morph_amplitude']*wave
    else:
        u['PK_C'][0] += .085*s
        u['PK_C'][2] += .022*s
        u['PK_Size'] += .14*wave
        u['PK_CSize'][0] += .02*s
        eye += 1.8*t*forward + .022*s*right + .014*wave*up
        look = unit(forward + .22*s*right + .08*wave*up)
        u['uMaxSteps'] = 700
        u['uStepScale'] = .6

    u['Eye'] = eye.tolist()
    u['Target'] = (eye + look).tolist()
    u['Up'] = up.tolist()
    preset['t'] = t
    return preset


def sample_detail(t: float) -> dict:
    """Fixed morphology and FOV; actual translation toward one selected surface."""
    if not 0 <= t <= 1: raise ValueError('Expected t in [0,1]')
    preset = copy.deepcopy(DETAIL_PRESET)
    u = preset['uniforms']
    progress = t*t*(3.-2.*t)
    distance = DETAIL_TARGET['hit_distance'] / 64.**progress
    target = np.asarray(DETAIL_TARGET['target_point'])
    direction = np.asarray(DETAIL_TARGET['direction'])
    u['Eye'] = (target - direction*distance).tolist()
    u['uAOScale'] = distance*.15
    u['uMaterial'] = 0
    preset['t'] = t
    preset['approach_factor'] = 64.**progress
    return preset
