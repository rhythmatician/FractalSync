"""Offline causal inverse-chain diagnostics for issue #322.

Run from the repository root with:
    .venv/bin/python formal/checks/causal_spiral_tracking.py

This does not implement runtime behavior. All branch selection uses the current
sample and previous accepted full state. The higher-precision reference follows
an explicitly piecewise-linear interpolation of the sampled c path. Neither
sampled checks nor mpmath computations certify IEEE rounding or unobserved paths.
The predeclared synthetic fixtures are independent of the unavailable Lateralus
shot and its future-aware initial state.
"""
from __future__ import annotations

import argparse
import cmath
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
from typing import TypeAlias

import mpmath
from mpmath import mp, mpc
import numpy as np
import PIL
from PIL import Image, ImageDraw

Json: TypeAlias = None | bool | int | float | str | list['Json'] | dict[str, 'Json']
BASE = Path(__file__).resolve().parent
DEPTH = 250
GUARD_FRACTION = 0.5
ROOT_FLOOR = 1e-12
REFERENCE_DPS = 90
REFERENCE_SUBDIVISIONS = 4


@dataclass(frozen=True)
class State:
    parameter: complex
    discriminant_root: complex
    chain: tuple[complex, ...]
    epoch: int


@dataclass(frozen=True)
class Step:
    state: State | None
    reason: str
    failed_level: int | None
    max_guard_ratio: float
    min_choice_margin: float


@dataclass(frozen=True)
class Fixture:
    name: str
    path: tuple[complex, ...]
    word_seed: int
    description: str


@dataclass
class Session:
    """Offline lifecycle example: a rejected state stays lost until reset.

    This is a diagnostic contract example, not a shared runtime implementation.
    Seeks/rebinding should call reset explicitly and obtain a new identity epoch.
    """
    state: State | None
    epoch: int

    def update(self, c: complex) -> Step:
        if self.state is None:
            return Step(None, 'reset_required', None, 0.0, 0.0)
        result = advance(self.state, c)
        self.state = result.state
        return result

    def reset(self, c: complex, word: tuple[int, ...]) -> State:
        self.epoch += 1
        self.state = initialize(c, word, self.epoch)
        return self.state


def pair(z: complex) -> list[Json]:
    return [float(z.real), float(z.imag)]


def branch_word(seed: int, depth: int = DEPTH) -> tuple[int, ...]:
    """Explicit reproducible bits, independent of all path samples.

    Use SHA-256(seed, block) rather than global random state. Bit zero chooses
    the principal square root at initialization; bit one chooses its negative.
    """
    bits: list[int] = []
    block = 0
    while len(bits) < depth:
        digest = hashlib.sha256(f'causal-spiral-v1:{seed}:{block}'.encode()).digest()
        bits.extend((byte >> bit) & 1 for byte in digest for bit in range(8))
        block += 1
    return tuple(bits[:depth])


def initialize(c: complex, word: tuple[int, ...], epoch: int = 0) -> State:
    """Select the minus fixed-point branch and a specified inverse word at c."""
    discriminant_root = cmath.sqrt(1 - 4 * c)
    chain = [(1 - discriminant_root) / 2]
    for bit in word:
        root = cmath.sqrt(chain[-1] - c)
        chain.append(-root if bit else root)
    return State(c, discriminant_root, tuple(chain), epoch)


def nearest_root(q: complex, old: complex) -> tuple[complex, float]:
    principal = cmath.sqrt(q)
    d_plus = abs(principal - old)
    d_minus = abs(-principal - old)
    root = principal if d_plus <= d_minus else -principal
    # Absolute distance gap, normalized by the root-pair separation.
    separation = 2 * abs(root)
    margin = abs(d_plus - d_minus) / separation if separation else 0.0
    return root, margin


def checked_root(q: complex, old: complex) -> tuple[complex | None, str, float, float]:
    if not all(math.isfinite(v) for v in (q.real, q.imag, old.real, old.imag)):
        return None, 'nonfinite', math.inf, 0.0
    # Finite inputs do not guarantee finite intermediates: complex squares,
    # norms, subtraction, and the ratio can overflow. In particular NaN must
    # never fall through a comparison and accidentally become an accepted step.
    try:
        old_norm = abs(old)
        if not math.isfinite(old_norm):
            return None, 'nonfinite', math.inf, 0.0
        if old_norm <= ROOT_FLOOR:
            return None, 'root_floor', math.inf, 0.0
        old_squared = old * old
        old_norm_squared = old_norm ** 2
        difference = q - old_squared
        if not all(math.isfinite(v) for v in (
                old_squared.real, old_squared.imag, old_norm_squared,
                difference.real, difference.imag)):
            return None, 'nonfinite', math.inf, 0.0
        difference_norm = abs(difference)
        ratio = difference_norm / old_norm_squared
        if not math.isfinite(difference_norm) or not math.isfinite(ratio):
            return None, 'nonfinite', math.inf, 0.0
        if ratio >= GUARD_FRACTION:
            return None, 'step_guard', ratio, 0.0
        root, margin = nearest_root(q, old)
        root_norm = abs(root)
        if not all(math.isfinite(v) for v in (root.real, root.imag, root_norm, margin)):
            return None, 'nonfinite', math.inf, 0.0
        if root_norm <= ROOT_FLOOR or margin <= 0:
            return None, 'coalescence_or_tie', ratio, margin
    except (OverflowError, ZeroDivisionError, ValueError):
        return None, 'nonfinite', math.inf, 0.0
    return root, 'accepted', ratio, margin


def invalid_root_checks() -> list[Json]:
    """Focused checks of the diagnostic's rejection boundary, not IEEE proofs."""
    cases = (
        ('nan_radicand', complex(math.nan, 0), 1 + 0j, 'nonfinite'),
        ('infinite_radicand', complex(1, math.inf), 1 + 0j, 'nonfinite'),
        ('nan_previous_root', 1 + 0j, complex(1, math.nan), 'nonfinite'),
        ('infinite_previous_root', 1 + 0j, complex(math.inf, 0), 'nonfinite'),
        ('exact_root_floor', 1 + 0j, complex(ROOT_FLOOR, 0), 'root_floor'),
        ('coalesced_new_roots', 0j, 1 + 0j, 'step_guard'),
        ('equidistant_root_pair', -1 + 0j, 1 + 0j, 'step_guard'),
        ('finite_complex_square_overflow', 1 + 0j, complex(1e308, 1e308), 'nonfinite'),
        ('finite_squared_norm_overflow', 1 + 0j, complex(1.3e154, 0.5e154), 'nonfinite'),
        ('finite_subtraction_overflow', complex(-1.7e308, 0), complex(1.3e154, 0), 'nonfinite'),
        ('finite_norm_overflow', complex(1.3e308, 1.3e308), 1 + 0j, 'nonfinite'),
        ('finite_ratio_overflow', complex(1e308, 0), complex(2 * ROOT_FLOOR, 0), 'nonfinite'),
    )
    results: list[Json] = []
    for name, q, old, expected_reason in cases:
        root, reason, ratio, margin = checked_root(q, old)
        assert root is None and reason == expected_reason, (name, root, reason)
        assert not math.isnan(ratio) and math.isfinite(margin)
        results.append({'case': name, 'rejected': True, 'reason': reason})
    _root, tie_margin = nearest_root(-1 + 0j, 1 + 0j)
    assert tie_margin == 0
    valid_root, valid_reason, _, _ = checked_root(1 + 0j, 1 + 0j)
    assert valid_root == 1 and valid_reason == 'accepted'
    results.append({'case': 'unchanged_valid_root', 'accepted': True})
    return results


def advance(state: State, c: complex) -> Step:
    """Atomically accept all levels or return no new state.

    Rejection is a lost/uncertain event. A caller must explicitly initialize a
    new epoch to resume; it must not quietly present rebinding as continuation.
    """
    disc, reason, ratio, margin = checked_root(1 - 4 * c, state.discriminant_root)
    if disc is None:
        return Step(None, reason, -1, ratio, margin)
    chain = [(1 - disc) / 2]
    max_ratio, min_margin = ratio, margin
    for level, old_root in enumerate(state.chain[1:], start=1):
        root, reason, ratio, margin = checked_root(chain[-1] - c, old_root)
        max_ratio, min_margin = max(max_ratio, ratio), min(min_margin, margin)
        if root is None:
            return Step(None, reason, level, max_ratio, min_margin)
        chain.append(root)
    return Step(State(c, disc, tuple(chain), state.epoch), 'accepted', None,
                max_ratio, min_margin)


def mp_initial(c: complex, word: tuple[int, ...]) -> tuple[mpc, list[mpc]]:
    # mp.mpf(float) preserves the exact binary64 input, avoiding a separate
    # exact-decimal-vs-rounded-input experiment in the precision comparison.
    parameter = mpc(c.real, c.imag)
    disc = mp.sqrt(1 - 4 * parameter)
    chain = [(1 - disc) / 2]
    for bit in word:
        root = mp.sqrt(chain[-1] - parameter)
        chain.append(-root if bit else root)
    return disc, chain


def mp_nearest(q: mpc, old: mpc) -> mpc:
    root = mp.sqrt(q)
    return root if abs(root - old) <= abs(-root - old) else -root


def mp_advance(disc: mpc, chain: list[mpc], c: mpc) -> tuple[mpc, list[mpc]]:
    disc = mp_nearest(1 - 4 * c, disc)
    updated = [(1 - disc) / 2]
    for old in chain[1:]:
        updated.append(mp_nearest(updated[-1] - c, old))
    return disc, updated


def fixtures() -> tuple[Fixture, ...]:
    """Frozen analytic paths; no optimization or fit to outcomes."""
    paths: list[Fixture] = []
    settings = (
        ('near_default', complex(-0.7269, 0.1889), 0.0015, 117, 1),
        ('different_start', complex(-0.8, 0.156), 0.003, 128, 7),
        ('upper_start', complex(-0.4, 0.63), 0.004, 121, 19),
        ('near_parabolic', complex(0.28, 0.01), 0.001, 133, 29),
    )
    for name, start, amplitude, steps, seed in settings:
        path = tuple(start + amplitude * complex(
            math.sin(2 * math.pi * j / steps),
            0.7 * math.sin(4 * math.pi * j / steps)) for j in range(steps + 1))
        paths.append(Fixture(name, path, seed,
            'Two-frequency closed synthetic path; alternate initial parameter and fixed branch word.'))
    base_path = paths[0].path
    paths.append(Fixture('near_default_perturbed', tuple(c + 0.0002 * complex(
        math.sin(6 * math.pi * j / (len(base_path) - 1)),
        0.6 * math.sin(10 * math.pi * j / (len(base_path) - 1)))
        for j, c in enumerate(base_path)), 1,
        'Same initial parameter and word as near_default, with a fixed smooth higher-frequency perturbation.'))
    c0 = complex(-0.7269, 0.1889)
    # This path intentionally reaches the fixed-point collision at c=1/4.
    paths.append(Fixture('fixed_point_collision',
        tuple(c0 + (complex(0.25, 0) - c0) * j / 32 for j in range(33)), 1,
        'Large sampled steps toward the discriminant collision; rejection is expected.'))
    paths.append(Fixture('discontinuous_jump',
        (c0, c0 + 0.00001j, complex(0.7, 0.5)), 1,
        'A jump with no claimed continuous route; rejection is expected.'))
    return tuple(paths)


def evaluate(fixture: Fixture) -> tuple[dict[str, Json], list[State]]:
    word = branch_word(fixture.word_seed)
    state = initialize(fixture.path[0], word)
    states = [state]
    max_endpoint_error = 0.0
    max_chain_error = 0.0
    max_ratio = 0.0
    min_margin = 1.0
    min_root = min(abs(z) for z in state.chain[1:])
    min_multiplier = abs(2 * state.chain[0])
    first_nonrepelling_frame: int | None = 0 if min_multiplier <= 1 else None
    worst_chain_frame = 0
    worst_chain_level = 0
    max_residual = 0.0
    rejected_frame: int | None = None
    failed_level: int | None = None
    rejection_reason = ''
    with mp.workdps(REFERENCE_DPS):
        disc_ref, chain_ref = mp_initial(state.parameter, word)
        for frame, c in enumerate(fixture.path[1:], start=1):
            trial = advance(state, c)
            max_ratio = max(max_ratio, trial.max_guard_ratio)
            if trial.state is None:
                rejected_frame, failed_level = frame, trial.failed_level
                rejection_reason = trial.reason
                break
            old_c = mpc(state.parameter.real, state.parameter.imag)
            new_c = mpc(c.real, c.imag)
            for sub in range(1, REFERENCE_SUBDIVISIONS + 1):
                ref_c = old_c + (new_c - old_c) * mp.mpf(sub) / REFERENCE_SUBDIVISIONS
                disc_ref, chain_ref = mp_advance(disc_ref, chain_ref, ref_c)
            state = trial.state
            states.append(state)
            errors = [float(abs(mpc(z.real, z.imag) - ref))
                      for z, ref in zip(state.chain, chain_ref, strict=True)]
            if max(errors) > max_chain_error:
                max_chain_error = max(errors)
                worst_chain_frame = frame
                worst_chain_level = errors.index(max(errors))
            max_endpoint_error = max(max_endpoint_error, errors[-1])
            min_margin = min(min_margin, trial.min_choice_margin)
            min_root = min(min_root, *(abs(z) for z in state.chain[1:]))
            min_multiplier = min(min_multiplier, abs(2 * state.chain[0]))
            if first_nonrepelling_frame is None and abs(2 * state.chain[0]) <= 1:
                first_nonrepelling_frame = frame
            max_residual = max(max_residual, *(abs(z * z + c - parent)
                for parent, z in zip(state.chain[:-1], state.chain[1:], strict=True)))
    result: dict[str, Json] = {
        'name': fixture.name, 'description': fixture.description,
        'samples': len(fixture.path), 'initial_c': pair(fixture.path[0]),
        'word_seed': fixture.word_seed,
        'branch_word_sha256': hashlib.sha256(bytes(word)).hexdigest(),
        'accepted_steps': len(states) - 1, 'rejected_frame': rejected_frame,
        'rejection_reason': rejection_reason, 'failed_level': failed_level,
        'max_guard_ratio_including_rejection': max_ratio,
        'min_accepted_choice_margin': min_margin,
        'min_accepted_inverse_root_modulus': min_root,
        'min_accepted_anchor_multiplier_modulus': min_multiplier,
        'first_nonrepelling_anchor_frame': first_nonrepelling_frame,
        'repelling_anchor_at_every_accepted_sample': first_nonrepelling_frame is None,
        'max_accepted_root_residual_binary64': max_residual,
        'max_accepted_endpoint_error_vs_refined_mp': max_endpoint_error,
        'max_accepted_all_levels_error_vs_refined_mp': max_chain_error,
        'worst_chain_error_frame': worst_chain_frame,
        'worst_chain_error_level': worst_chain_level,
        'initial_endpoint': pair(states[0].chain[-1]),
        'last_accepted_endpoint': pair(states[-1].chain[-1]),
        'scope': 'Algebraic fixed-initial-word continuation. The repulsion flag is a separate gate for this repelling-anchor candidate; accepted algebraic steps may already have lost Julia-landmark justification. Not original-shot or visual-identity validation.',
    }
    return result, states


def causality_and_resets(fixture: Fixture) -> dict[str, Json]:
    word = branch_word(fixture.word_seed)
    prefix = fixture.path[:20]
    histories = (prefix + (complex(0.7, 0.5),), prefix + (complex(-1.2, 0.2),))
    prefix_states: list[list[State]] = []
    for history in histories:
        state = initialize(history[0], word)
        accepted = [state]
        for c in history[1:20]:
            step = advance(state, c)
            if step.state is None:
                raise AssertionError('Frozen prefix unexpectedly rejected')
            state = step.state
            accepted.append(state)
        prefix_states.append(accepted)
    identical = prefix_states[0] == prefix_states[1]
    assert identical
    old = prefix_states[0][-1]
    session = Session(old, old.epoch)
    failed = session.update(complex(0.7, 0.5))
    assert failed.state is None
    blocked = session.update(old.parameter)
    assert blocked.state is None and blocked.reason == 'reset_required'
    reset = session.reset(complex(-0.8, 0.156), word)
    resumed = session.update(complex(-0.8, 0.156001))
    assert resumed.state is not None and resumed.state.epoch == 1
    return {
        'identical_prefix_states_with_different_future_suffixes': identical,
        'compared_prefix_samples': 20,
        'rejected_step_returns_no_committed_state': failed.state is None,
        'old_state_preserved_after_rejection': old == prefix_states[0][-1],
        'updates_blocked_until_explicit_reset': blocked.reason == 'reset_required',
        'explicit_reset_epoch': reset.epoch,
        'continuation_after_reset_accepted': resumed.state is not None,
        'reset_semantics': 'New branch identity; no claim of recovering the lost original landmark.',
    }


def root_loop_and_coalescence() -> dict[str, Json]:
    samples = 64
    root = 1 + 0j
    max_ratio = 0.0
    for j in range(1, samples + 1):
        q = cmath.exp(2j * math.pi * j / samples)
        updated, reason, ratio, _margin = checked_root(q, root)
        assert updated is not None, reason
        root, max_ratio = updated, max(max_ratio, ratio)
    endpoint_only, reason, ratio, _ = checked_root(1 + 0j, 1 + 0j)
    assert endpoint_only is not None and abs(root + 1) < 1e-12
    collision, collision_reason, _, _ = checked_root(0j, 0.01 + 0j)
    zero_old, zero_old_reason, _, _ = checked_root(0.0001 + 0j, 0j)
    return {
        'radicand_loop': 'q(t)=exp(2*pi*i*t), equivalently one inverse root with parent=0 and c(t)=-q(t)',
        'samples': samples, 'continued_end_root': pair(root),
        'max_sampled_guard_ratio': max_ratio,
        'same_start_end_radicand_endpoint_only_root': pair(endpoint_only),
        'endpoint_only_guard_ratio': ratio,
        'endpoint_only_vs_full_loop_error': abs(root - endpoint_only),
        'collision_rejected': collision is None, 'collision_reason': collision_reason,
        'zero_previous_root_rejected': zero_old is None, 'zero_previous_reason': zero_old_reason,
        'interpretation': 'Identical parameter endpoints can hide a root sign change. A sample-only guard does not certify the unobserved continuous path.',
    }


def endpoint_reconstruction() -> dict[str, Json]:
    """Causal initialization, then forward reconstruction from its endpoint."""
    c = complex(-0.7269, 0.1889)
    word = branch_word(1)
    result: dict[str, Json] = {'parameter': pair(c), 'word_seed': 1, 'depth': DEPTH}
    with mp.workdps(200):
        _disc, exact_chain = mp_initial(c, word)
        endpoint = exact_chain[-1]
        current = complex(endpoint)
        first_bad: int | None = None
        maximum_error_before_stop = 0.0
        for level in range(1, DEPTH + 1):
            current = current * current + c
            error = float(abs(mpc(current.real, current.imag) - exact_chain[-1 - level]))
            maximum_error_before_stop = max(maximum_error_before_stop, error)
            if first_bad is None and error > 1e-6:
                first_bad = level
            if not math.isfinite(error) or error > 1e100:
                break
        hp = endpoint
        max_hp_error = mp.mpf(0)
        for level_hp in range(1, DEPTH + 1):
            hp = hp * hp + mpc(c.real, c.imag)
            max_hp_error = max(max_hp_error, abs(hp - exact_chain[-1 - level_hp]))
        # Contrast carrying the entire rounded state with forward reconstruction.
        rounded_chain = tuple(complex(z) for z in exact_chain)
        max_stored_error = max(float(abs(mpc(z.real, z.imag) - ref))
            for z, ref in zip(rounded_chain, exact_chain, strict=True))
        log_amplification = sum(mp.log(abs(2 * z), 10) for z in exact_chain[1:])
        result.update({
            'binary64_first_ancestor_error_above_1e_6': first_bad,
            'binary64_forward_levels_evaluated': level,
            'binary64_max_error_before_stop': maximum_error_before_stop,
            'stored_rounded_full_chain_max_coordinate_error': max_stored_error,
            'high_precision_dps': 200,
            'high_precision_all_250_ancestors_max_error': str(max_hp_error),
            'log10_endpoint_to_anchor_derivative_modulus': float(log_amplification),
            'scope': 'This branch was initialized from c0 only. High precision recovers this chosen branch, not the historical future-selected shot branch.',
        })
    assert first_bad is not None and max_hp_error < mp.mpf('1e-50')
    return result


def rounded_endpoint_collision() -> dict[str, Json]:
    """Two preimage chains at c=0 collapse to the same binary64 endpoint.

    With a=floor(2^250/7), set z_j=exp(2*pi*i*(a mod 2^j)/2^j),
    and replace a by a+1 for the other chain. Both have z_0=1 and
    z_j^2=z_(j-1); their first ancestors have opposite signs.
    """
    denominator = 2 ** DEPTH
    index = denominator // 7
    with mp.workdps(200):
        chains: list[list[mpc]] = []
        for k in (index, index + 1):
            chains.append([mp.exp(2 * mp.pi * mp.j * (k % (2 ** j)) / (2 ** j))
                           for j in range(DEPTH + 1)])
        rounded = [complex(chain[-1]) for chain in chains]
        assert rounded[0] == rounded[1]
        exact_distance = abs(chains[0][-1] - chains[1][-1])
        ancestor_distance = abs(chains[0][1] - chains[1][1])
        max_residual = max(abs(chain[j] ** 2 - chain[j - 1])
                           for chain in chains for j in range(1, DEPTH + 1))
        assert exact_distance > 0 and abs(ancestor_distance - 2) < mp.mpf('1e-190')
        return {
            'parameter': [0.0, 0.0], 'anchor': [1.0, 0.0], 'depth': DEPTH,
            'index': str(index), 'second_index': str(index + 1),
            'formula': 'z_j = exp(2*pi*i*(a mod 2^j)/2^j), a=floor(2^250/7) or a+1',
            'endpoint_distance_200_digits': str(exact_distance),
            'rounded_binary64_endpoints_identical': rounded[0] == rounded[1],
            'common_rounded_endpoint': pair(rounded[0]),
            'level_1_ancestor_distance': float(ancestor_distance),
            'max_preimage_equation_residual_200_digits': str(max_residual),
            'scope': 'A controlled numerical rounding collision on the unit-circle Julia set, not a spiral-visibility example or formal IEEE proof.',
        }


def reference_refinement_check(fixture: Fixture, accepted_steps: int) -> dict[str, Json]:
    """Resolve whether the stress-case error is a coarse reference artifact."""
    traces: list[list[list[mpc]]] = []
    for digits, subdivisions in ((REFERENCE_DPS, REFERENCE_SUBDIVISIONS), (180, 8)):
        with mp.workdps(digits):
            disc, chain = mp_initial(fixture.path[0], branch_word(fixture.word_seed))
            trace = [chain]
            for start, end in zip(fixture.path[:accepted_steps],
                                  fixture.path[1:accepted_steps + 1], strict=True):
                old_c, new_c = mpc(start.real, start.imag), mpc(end.real, end.imag)
                for sub in range(1, subdivisions + 1):
                    c = old_c + (new_c - old_c) * mp.mpf(sub) / subdivisions
                    disc, chain = mp_advance(disc, chain, c)
                trace.append(chain)
            traces.append(trace)
    with mp.workdps(180):
        error = max(abs(a - b)
            for first, second in zip(traces[0], traces[1], strict=True)
            for a, b in zip(first, second, strict=True))
        assert error < mp.mpf('1e-60')
        return {
            'fixture': fixture.name, 'accepted_steps': accepted_steps,
            'first_digits': REFERENCE_DPS, 'first_subdivisions': REFERENCE_SUBDIVISIONS,
            'second_digits': 180, 'second_subdivisions': 8,
            'max_all_levels_difference': str(error),
            'scope': 'Numerical convergence on the specified piecewise-linear route; not an interval certificate.',
        }


def render_image(c: complex, center: complex, width: float = 0.04, size: int = 160,
                 cap: int = 768) -> tuple[Image.Image, dict[str, Json]]:
    """Noncanonical diagnostic Julia escape field, binary64 pixel iteration."""
    x = (np.arange(size) + 0.5 - size / 2) * width / size + center.real
    y = (size / 2 - np.arange(size) - 0.5) * width / size + center.imag
    z = x[None, :] + 1j * y[:, None]
    counts = np.full(z.shape, cap, dtype=np.int32)
    smooth = np.full(z.shape, float(cap))
    active = np.ones(z.shape, dtype=np.bool_)
    for n in range(1, cap + 1):
        z[active] = z[active] ** 2 + c
        escaped = active & (np.abs(z) > 16)
        counts[escaped] = n
        smooth[escaped] = n + 1 - np.log2(np.log(np.abs(z[escaped])))
        active[escaped] = False
        if not active.any():
            break
    phase = np.sqrt(np.maximum(smooth, 0) + 1) * 0.45
    rgb = np.stack([0.5 + 0.5 * np.sin(phase + shift)
                    for shift in (0.0, 2.1, 4.2)], axis=-1)
    rgb[active] = 0
    raw = np.asarray(np.clip(rgb * 255, 0, 255), dtype=np.uint8)
    image = Image.fromarray(raw)
    draw = ImageDraw.Draw(image)
    h = size // 2
    draw.line((h - 5, h, h + 5, h), fill=(255, 255, 255))
    draw.line((h, h - 5, h, h + 5), fill=(255, 255, 255))
    return image, {
        'c': pair(c), 'center': pair(center), 'width': width, 'size': size,
        'iteration_cap': cap, 'escape_radius': 16,
        'unresolved_pixel_fraction': float(active.mean()),
        'resolved_escape_count_median': float(np.median(counts[~active])) if (~active).any() else None,
        'image_rgb_std': float(raw.std()),
        'renderer': 'Offline diagnostic escape-count palette, not canonical shader parity.',
    }


def render_montage(trajectories: list[tuple[Fixture, list[State]]], outdir: Path) -> list[Json]:
    selected = [item for item in trajectories if item[0].name in
                ('near_default', 'different_start', 'near_parabolic')]
    montage = Image.new('RGB', (352, 214 * len(selected)), '#15171b')
    draw = ImageDraw.Draw(montage)
    results: list[Json] = []
    for row, (fixture, states) in enumerate(selected):
        # Choose the largest displacement in c rather than the closed-loop end.
        index = max(range(len(states)), key=lambda k: abs(states[k].parameter - states[0].parameter))
        for col, state_index in enumerate((0, index)):
            state = states[state_index]
            img, metrics = render_image(state.parameter, state.chain[-1])
            x, y = 10 + 172 * col, 35 + 214 * row
            montage.paste(img, (x, y))
            draw.text((x, y - 17), f'frame {state_index}', fill='white')
            metrics.update({'fixture': fixture.name, 'frame': state_index})
            results.append(metrics)
        draw.text((10, 214 * row + 5), fixture.name, fill='#8edbf2')
        draw.text((10, 214 * row + 199), 'cross = selected preimage; fixed width 0.04', fill='#cccccc')
    outdir.mkdir(parents=True, exist_ok=True)
    montage.save(outdir / 'synthetic-landmark-views.png')
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE / 'causal-spiral-tracking-results.json')
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args()
    comparisons: list[Json] = []
    trajectories: list[tuple[Fixture, list[State]]] = []
    for fixture in fixtures():
        comparison, states = evaluate(fixture)
        comparisons.append(comparison)
        trajectories.append((fixture, states))
        print(f"{fixture.name}: accepted {comparison['accepted_steps']}, rejected {comparison['rejected_frame']}, max chain error {comparison['max_accepted_all_levels_error_vs_refined_mp']}", flush=True)
    results: dict[str, Json] = {
        'schema': 'fractalsync-causal-spiral-research/1',
        'issue': 'https://github.com/rhythmatician/FractalSync/issues/322',
        'environment': {'python': platform.python_version(), 'mpmath': mpmath.__version__,
                        'numpy': np.__version__, 'pillow': PIL.__version__},
        'depth': DEPTH, 'guard_fraction': GUARD_FRACTION, 'root_floor': ROOT_FLOOR,
        'reference_decimal_digits': REFERENCE_DPS,
        'reference_subdivisions_per_sample': REFERENCE_SUBDIVISIONS,
        'reference_interpolation': 'Piecewise linear through the same binary64 c samples; 90-digit arithmetic.',
        'initialization': 'Minus fixed-point root (1-sqrt(1-4c0))/2, then a SHA-256-derived specified inverse branch word; no future trajectory input.',
        'fixtures': comparisons,
        'causality_and_reset_checks': causality_and_resets(fixtures()[0]),
        'invalid_root_checks': invalid_root_checks(),
        'root_loop_and_coalescence': root_loop_and_coalescence(),
        'endpoint_reconstruction': endpoint_reconstruction(),
        'rounded_endpoint_collision': rounded_endpoint_collision(),
        'limitations': [
            'Recorded Lateralus trajectory and cached oracle state were not present in this checkout; none of its reported measurements are reproduced here.',
            'The arbitrary causal branch word does not select the visually preferred historical spiral.',
            'mpmath comparisons and binary64 guards are numerical diagnostics, not interval or IEEE correctness certificates.',
            'A guard at sample endpoints does not certify an arbitrary unobserved intervening path.',
            'Fixed-point repulsion and algebraic preimage equations do not establish perceptual spiral visibility.',
            'No captured performance, audio path, missing-frame scheduling, runtime/GPU timing, or canonical-shader parity evaluation is included.',
        ],
    }
    stress_fixture, stress_states = next(
        item for item in trajectories if item[0].name == 'fixed_point_collision')
    results['reference_refinement_check'] = reference_refinement_check(stress_fixture, len(stress_states) - 1)
    if not args.no_render:
        results['diagnostic_render_samples'] = render_montage(trajectories, BASE / 'causal-spiral-tracking')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
