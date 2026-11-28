"""Evaluate the fixed-binding tutorial on recorded PCM through CycleBank."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import runtime_core
import soundfile as sf  # type: ignore[import-untyped]


@dataclass
class Role:
    identity: int
    nominal_hz: float
    phase: float
    time: float
    frequency: float
    pending: int | None = None
    consecutive: int = 0
    replacements: int = 0

    @classmethod
    def bind(cls, mode: runtime_core.CycleMode, time: float) -> "Role":
        return cls(mode.id, mode.frequency_hz, mode.phase, time, mode.frequency_hz)

    def observe(
        self, observed: dict[int, runtime_core.CycleMode], time: float, other_identity: int,
        *, allow_replacement: bool,
        policy: ort.InferenceSession | None = None,
    ) -> float | None:
        current = observed.get(self.identity)
        predicted = self.phase + math.tau * self.frequency * (time - self.time)
        if current is None or not self.frequency_matches(current):
            if not allow_replacement:
                return None
            candidates = [
                mode for mode in observed.values()
                if mode.id not in (other_identity, self.identity)
                and self.frequency_matches(mode)
                and abs(math.remainder(mode.phase - predicted, math.tau)) <= 0.5
            ]
            if len(candidates) != 1:
                self.pending, self.consecutive = None, 0
                return None
            current = candidates[0]
            if policy is not None:
                challengers = [mode for mode in observed.values()
                               if mode.id not in (other_identity, self.identity, current.id)]
                challengers.sort(key=lambda mode: abs(mode.frequency_hz - self.nominal_hz))
                features = [
                    [mode.confidence, abs(mode.frequency_hz - self.nominal_hz),
                     abs(math.remainder(mode.phase - predicted, math.tau)), 0.0]
                    for mode in [current, *challengers[:2]]
                ]
                features.extend([[0.0, 0.45, 3.1, 0.0]] * (3 - len(features)))
                scores = policy.run(["decisions"], {"candidates": np.asarray([features], dtype=np.float32)})[0]
                if int(scores[0].argmax()) != 0:
                    self.pending, self.consecutive = None, 0
                    return None
            self.consecutive = self.consecutive + 1 if current.id == self.pending else 1
            self.pending = current.id
            if self.consecutive < 3:
                return None
            self.identity = current.id
            self.replacements += 1
        self.pending, self.consecutive = None, 0
        self.phase, self.time, self.frequency = current.phase, time, current.frequency_hz
        return self.phase

    def frequency_matches(self, mode: runtime_core.CycleMode) -> bool:
        return abs(mode.frequency_hz - self.nominal_hz) <= 0.08


def replay(
    path: Path, model: Path, seconds: int, *, binding: str = "fixed",
    role_model: Path | None = None,
    initial_dwell: float = 0.0,
    record_candidates: bool = False,
) -> dict[str, object]:
    audio, sample_rate = sf.read(path, frames=seconds * sf.info(path).samplerate,
                                 dtype="float32", always_2d=True)
    pcm = audio.mean(axis=1)
    clock = runtime_core.AnalysisTimebase()
    bank = runtime_core.CycleBank({"f_min_hz": 0.5, "f_max_hz": 5.0})
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    role_policy = (
        ort.InferenceSession(str(role_model), providers=["CPUExecutionProvider"])
        if role_model is not None else None
    )
    bound = None
    bound_time = None
    candidate_streaks: dict[int, tuple[float, float]] = {}
    roles: tuple[Role, Role] | None = None
    position = [-0.7569, 0.1439]
    windows: list[list[float]] = []
    gains: list[float] = [0.0, 0.0]
    availability = [0, 0]
    evidence = [
        dict.fromkeys(("same_id_in_band", "other_id_in_band", "below_confidence", "no_mode_in_band"), 0)
        for _ in range(2)
    ]
    distinct_pair_evidence_ticks = 0
    ticks = 0
    evaluation_ticks = 0
    commands = 0
    refusal_counts = {"invalid_input": 0, "start_unavailable": 0, "endpoint_unavailable": 0}
    joint_ticks = 0
    max_rate_error = 0.0
    history = []
    physics_inputs = []
    candidate_history = []
    for start in range(0, len(pcm), sample_rate):
        for tick in clock.ingest(pcm[start:start + sample_rate], sample_rate, start):
            modes = bank.observe_tick(tick)
            if record_candidates:
                candidate_history.append({
                    "time": tick["timeSeconds"],
                    "modes": [{
                        "id": mode.id,
                        "hz": mode.frequency_hz,
                        "confidence": mode.confidence,
                        "frequency_uncertainty": mode.frequency_uncertainty,
                        "age": mode.age,
                        "missing": mode.missing_observations,
                    } for mode in modes],
                })
            if tick["timeSeconds"] < 12.0:
                continue
            evaluation_ticks += 1
            candidates = sorted(
                (mode for mode in modes if mode.confidence >= 0.8),
                key=lambda mode: (-mode.confidence, mode.id),
            )
            if bound is None:
                now = float(tick["timeSeconds"])
                next_streaks: dict[int, tuple[float, float]] = {}
                for mode in candidates:
                    started, frequency = candidate_streaks.get(mode.id, (now, mode.frequency_hz))
                    if abs(frequency - mode.frequency_hz) > 0.08:
                        started, frequency = now, mode.frequency_hz
                    next_streaks[mode.id] = (started, frequency)
                candidate_streaks = next_streaks
                eligible = [mode for mode in candidates
                            if now - candidate_streaks[mode.id][0] >= initial_dwell]
                if len(eligible) < 2:
                    continue
                first, second = sorted(eligible[:2], key=lambda mode: mode.frequency_hz)
                bound_time = now
                bound = (first.id, second.id)
                roles = (Role.bind(first, tick["timeSeconds"]), Role.bind(second, tick["timeSeconds"]))
            observed = {mode.id: mode for mode in candidates}
            if roles is not None:
                in_band_ids = []
                for counts, role in zip(evidence, roles, strict=True):
                    trusted_ids = {mode.id for mode in candidates if role.frequency_matches(mode)}
                    in_band_ids.append(trusted_ids)
                    if role.identity in trusted_ids:
                        counts["same_id_in_band"] += 1
                    elif trusted_ids:
                        counts["other_id_in_band"] += 1
                    elif any(role.frequency_matches(mode) for mode in modes):
                        counts["below_confidence"] += 1
                    else:
                        counts["no_mode_in_band"] += 1
                distinct_pair_evidence_ticks += int(any(
                    first != second for first in in_band_ids[0] for second in in_band_ids[1]
                ))
            if binding != "fixed" and roles is not None:
                a, b = roles
                replace = binding == "reassociate"
                tracked = [
                    a.observe(observed, tick["timeSeconds"], b.identity, allow_replacement=replace, policy=role_policy),
                    b.observe(observed, tick["timeSeconds"], a.identity, allow_replacement=replace, policy=role_policy),
                ]
            else:
                tracked = [observed[identity].phase if identity in observed else None for identity in bound]
            present = [phase is not None for phase in tracked]
            joint_ticks += int(all(present))
            for index, available in enumerate(present):
                availability[index] += int(available)
            phases = [math.cos(phase) if phase is not None else 0.0 for phase in tracked]
            ticks += 1
            command_phases = [0.00075 * value for value in phases]
            windows.append(command_phases)
            if len(windows) == 32:
                packed = runtime_core.patchbay_tutorial_gain_window(windows)
                if packed is None:
                    raise RuntimeError("Invalid gain window")
                window = np.asarray([packed], dtype=np.float32)
                gains = session.run(["gains"], {"source_windows": window})[0][0].tolist()
                windows.clear()
            # Preserve every command for Physics, including ticks refused by the kinematic replay.
            physics_inputs.append({
                "time": tick["timeSeconds"],
                "dt": tick["dtSeconds"],
                "present": present,
                "phases": command_phases,
                "source_phase_radians": tracked,
                "gains": gains.copy(),
            })
            # Missing roles issue zero immediately, including between policy updates.
            step = json.loads(runtime_core.patchbay_tutorial_step_json(
                position[0], position[1], command_phases, gains, 0.15,
                float(tick["dtSeconds"]),
            ))
            if step is None:
                refusal_counts["invalid_input"] += 1
                continue
            if step["measured"] is None:
                reason = "endpoint_unavailable" if step["command"]["available"] else "start_unavailable"
                refusal_counts[reason] += 1
                continue
            max_rate_error = max(max_rate_error, float(np.linalg.norm(
                np.asarray(step["measured"]) - step["command"]["achievable"],
            )))
            position = step["end"]
            commands += 1
            history.append({"time": tick["timeSeconds"], "present": present, "gains": gains, **step})
    if bound is None or commands == 0:
        raise RuntimeError(f"No executable bound passage in {path.name}")
    return {
        "recording": path.name, "bound_ids": bound, "ticks": ticks,
        "binding": binding,
        "initial_dwell": initial_dwell,
        "bound_time_seconds": bound_time,
        "joint_fraction_of_evaluation": joint_ticks / evaluation_ticks,
        "learned_replacement_veto": role_model is not None and binding == "reassociate",
        "replacements": [role.replacements for role in roles] if roles else [0, 0],
        "availability": [count / ticks for count in availability],
        "joint_availability": joint_ticks / ticks,
        "initial_role_frequencies_hz": [role.nominal_hz for role in roles] if roles else [],
        "role_evidence_ticks": evidence,
        "distinct_pair_evidence_fraction": distinct_pair_evidence_ticks / ticks,
        "max_measured_step_rate_error": max_rate_error,
        "executed_steps": commands, "refusal_counts": refusal_counts, "steps": history,
        "physics_inputs": physics_inputs,
        "candidate_history": candidate_history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binding", choices=("fixed", "guarded", "reassociate"), default="fixed")
    parser.add_argument("--role-model", type=Path)
    parser.add_argument("--initial-dwell", type=float, default=0.0)
    parser.add_argument("--record-candidates", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.initial_dwell) or args.initial_dwell < 0:
        parser.error("--initial-dwell must be finite and nonnegative")
    recordings = [
        replay(path, args.model, args.seconds, binding=args.binding, role_model=args.role_model,
               initial_dwell=args.initial_dwell, record_candidates=args.record_candidates)
        for path in args.audio
    ]
    args.output.write_text(json.dumps(recordings, indent=2), encoding="utf-8")
    print(json.dumps([{k: v for k, v in row.items() if k not in ("steps", "physics_inputs", "candidate_history")} for row in recordings], indent=2))
