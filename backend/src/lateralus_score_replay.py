"""Offline evaluation of a causal Lateralus score follower."""

import argparse
import json
from pathlib import Path

import numpy as np

from .lateralus_cue_pilot import HELD, TRAIN, features

STEP = 0.5
SECTIONS = ("verse_1", "pre_chorus_1", "verse_2", "pre_chorus_2")
DESTINATIONS = (1, 13, 1, 13)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def observations(track: str, source: str, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    path = cache / f"{track}.npz"
    if not path.exists():
        ticks, rows = features(Path(source))
        ends = np.arange(STEP, ticks[-1], STEP)
        edges = np.searchsorted(ticks, np.concatenate(([0.], ends)), side="right")
        chroma = np.stack([rows[a:b, :12].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])])
        chroma /= np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-9)
        np.savez_compressed(path, ends=ends, chroma=chroma)
    with np.load(path) as data:
        return data["ends"], data["chroma"]


def reference_times(grid: np.ndarray, alignment: list[list[float]]) -> np.ndarray:
    x, y = np.asarray(alignment)[:, :2].T
    rate, offset = np.polyfit(x, y, 1)
    mapped = np.interp(grid, x, y)
    outside = (grid < x[0]) | (grid > x[-1])
    mapped[outside] = rate * grid[outside] + offset
    return np.maximum.accumulate(mapped)


def follow(reference: np.ndarray, stream: np.ndarray) -> np.ndarray:
    """Advance a score-position distribution using only completed audio bins."""
    costs = np.full(reference.shape[1], np.inf)
    positions = []
    for query in stream:
        distance = 1.0 - np.clip(np.einsum("rtd,d->rt", reference, query).max(axis=0), 0, 1)
        stay = costs + .07
        advance = np.r_[np.inf, costs[:-1]]
        skip = np.r_[np.inf, np.inf, costs[:-2]] + .07
        next_cost = distance + np.minimum(np.minimum(stay, advance), skip)
        # Allow song acquisition after audience noise or a spoken introduction.
        next_cost[0] = min(next_cost[0], costs.min() + .35 + distance[0], 1.0 + distance[0])
        next_cost -= next_cost.min()
        costs = next_cost
        positions.append(int(costs.argmin()))
    return np.asarray(positions)


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "features"
    cache.mkdir(exist_ok=True)
    paths = read_json(args.inputs)
    anchors = read_json(args.alignment)
    grid = np.arange(STEP, 245., STEP)
    bank = []
    for track in TRAIN:
        ends, chroma = observations(track, paths[track], cache)
        location = grid if track == "studio" else reference_times(grid, anchors[track])
        bank.append(np.stack([np.interp(location, ends, col) for col in chroma.T], axis=-1))
        print(f"Prepared reference {track}", flush=True)
    ticks, stream = observations(HELD, paths[HELD], cache)
    print(f"Replaying {HELD} from recording start", flush=True)
    position = grid[follow(np.stack(bank), stream)]
    # A replay prefix must produce the same estimates without the remainder.
    prefix = int(np.searchsorted(ticks, 150.))
    np.testing.assert_array_equal(grid[follow(np.stack(bank), stream[:prefix])], position[:prefix])

    phrases = read_json(args.phrases)
    course_rows = read_json(args.courses)
    course = next(row for row in course_rows if (row["source"], row["destination"]) == (1, 13))
    travel = course["candidates"][course["best_candidate"]]["seconds"]
    score_times = np.array([min(p["start_seconds"] for p in phrases
                                if p["track"] == "studio" and p["section"] == section)
                            for section in SECTIONS])
    score = [{"occurrence": label, "destination_period": period,
              "studio_score_seconds": float(time)}
             for label, period, time in zip(SECTIONS, DESTINATIONS, score_times, strict=True)]
    (args.output / "score.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    # Holdout annotations are first read here, after inference and causal check.
    truth = np.array([min(p["start_seconds"] for p in phrases
                          if p["track"] == HELD and p["section"] == section)
                      for section in SECTIONS])
    events = []
    for index, (label, period) in enumerate(zip(SECTIONS, DESTINATIONS, strict=True)):
        deadline = truth[index] - (travel if index else 0.)
        frame = int(np.searchsorted(ticks, deadline, side="right") - 1)
        expected = score_times[index]
        estimated = position[frame]
        crossing = np.flatnonzero(position >= expected)
        # Allow one observation interval for the sampled departure decision.
        departure_ticks = np.flatnonzero(position >= expected - (travel + STEP if index else 0.))
        issued = float(ticks[departure_ticks[0]]) if len(departure_ticks) else None
        events.append({"occurrence": label, "destination": period,
                       "heldout_end_seconds": max(p["end_seconds"] for p in phrases
                           if p["track"] == HELD and (p["section"] == label
                               or p["section"] == label + "_continued")),
                       "heldout_start_seconds": truth[index], "departure_deadline_seconds": deadline,
                       "estimated_score_seconds_at_deadline": estimated,
                       "eta_seconds_at_deadline_at_unit_tempo": expected - estimated,
                       "first_estimated_crossing_seconds": float(ticks[crossing[0]]) if len(crossing) else None,
                       "first_departure_request_seconds": issued,
                       "request_minus_deadline_seconds": issued - deadline if issued is not None else None,
                       "next_occurrence_at_deadline": (SECTIONS[next_index]
                           if (next_index := int(np.searchsorted(score_times, estimated, side="left"))) < len(SECTIONS)
                           else None)})
    test_range = (ticks >= truth[0]) & (ticks <= truth[-1])
    target = np.interp(ticks[test_range], truth, score_times)
    error = np.abs(position[test_range] - target)
    elapsed_error = np.abs(ticks[test_range] - target)
    report = {
        "training_references": TRAIN, "holdout": HELD,
        "course_seconds_rest_to_rest": travel, "course_reverse_assumed_symmetric": True,
        "median_score_error_seconds": float(np.median(error)),
        "median_elapsed_clock_error_seconds": float(np.median(elapsed_error)),
        "phase_reference": "piecewise linear between approximate holdout phrase starts",
        "events": events, "tracker_feature_prefix_invariance_verified": True,
        "departure_rule": "one observation interval of margin over the tested route time",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "trace.npz", time=ticks, position=position)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "alignment", "phrases", "courses", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
