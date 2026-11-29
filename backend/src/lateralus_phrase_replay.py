"""Fit a causal correction to the Lateralus score follower, then replay Reno."""

import argparse
import json
from pathlib import Path

import numpy as np

from .lateralus_score_replay import HELD, STEP, TRAIN, follow, observations, read_json, reference_times


def causal_features(grid, bank, chroma):
    index = follow(bank, chroma)
    position = grid[index]
    previous = position[np.maximum(0, np.arange(len(position)) - 8)]
    return position, np.column_stack((position / 240, (position-previous)/4, chroma))


def by_track(phrases, name):
    sections = ("verse_1", "pre_chorus_1", "verse_2", "verse_2_continued", "pre_chorus_2")
    return [p for section in sections for p in phrases
            if p["track"] == name and p["section"] == section]


def run(inputs, alignment, annotations, cache, output, portland=False):
    output.mkdir(parents=True, exist_ok=True)
    sources, anchors, phrases = map(read_json, (inputs, alignment, annotations))
    score = by_track(phrases, "studio")
    grid = np.arange(STEP, 245., STEP)
    training = (*TRAIN, "wYFfsSR_khg") if portland else TRAIN
    streams = {name: observations(name, sources[name], cache) for name in training}
    references = []
    for name, (times, audio) in streams.items():
        mapped = grid if name == "studio" else reference_times(grid, anchors[name])
        references.append(np.stack([np.interp(mapped, times, col) for col in audio.T], axis=1))
    bank = np.stack(references)
    fit_x, fit_y = [], []
    score_knots = np.array([p["start_seconds"] for p in score])
    for i, name in enumerate(training):
        times, audio = streams[name]
        positions, design = causal_features(grid, np.delete(bank, i, axis=0), audio)
        labels = by_track(phrases, name)
        assert [(p["section"], p["syllables"]) for p in labels] == [
            (p["section"], p["syllables"]) for p in score]
        reliable = np.array([not p.get("review_flag") for p in labels])
        live_knots = np.array([p["start_seconds"] for p in labels])[reliable]
        assert np.all(np.diff(live_knots) > 0)
        target = np.interp(times, live_knots, score_knots[reliable])
        in_scope = (times >= live_knots[0]) & (times <= live_knots[-1])
        in_scope &= np.abs(target - positions) < 8
        for p in labels:
            if p.get("review_flag"):
                in_scope &= ~((times >= p["start_seconds"]) & (times < p["end_seconds"]))
        fit_x.append(design[in_scope])
        fit_y.append((target - positions)[in_scope])
    x, y = np.concatenate(fit_x), np.concatenate(fit_y)
    offset, scale = x.mean(axis=0), x.std(axis=0).clip(min=.01)
    z = (x-offset)/scale
    weights = np.linalg.solve(z.T@z + 30*np.eye(z.shape[1]), z.T@(y-y.mean()))
    np.savez_compressed(output/"tracker.npz", bank=bank, grid=grid, offset=offset,
                        scale=scale, weights=weights, bias=y.mean())
    times, audio = observations(HELD, sources[HELD], cache)

    def predict(stream):
        position, design = causal_features(grid, bank, stream)
        correction = ((design-offset)/scale @ weights+y.mean()).clip(-2, 2)
        return position, position+correction

    baseline, learned = predict(audio)
    for k in (210, 300, 450):
        np.testing.assert_array_equal(predict(audio[:k])[1], learned[:k])
    truth = by_track(phrases, HELD)
    assert len(truth) == len(score)
    assert [(p["section"], p["syllables"]) for p in truth] == [
        (p["section"], p["syllables"]) for p in score]
    palette = {0: "black", 2: "white joins black", 5: "red and yellow join black and white",
               12: "black", 14: "white joins black", 17: "red and yellow join black and white"}
    score_export = [dict(palette=palette.get(i), **p) for i,p in enumerate(score)]
    (output/"score.json").write_text(json.dumps(score_export,indent=2), encoding="utf-8")
    report = {}
    for name, estimate in (("baseline", baseline), ("learned", learned)):
        def crossing(threshold):
            matches = np.flatnonzero(estimate >= threshold)
            return float(times[matches[0]]) if len(matches) else None

        events, requests = [], []
        for i, (expected, actual) in enumerate(zip(score, truth)):
            cue = crossing(expected["start_seconds"])
            preceding = score[max(i-1, 0)]
            release = preceding["end_seconds"] - min(.15, .25 * (
                preceding["end_seconds"]-preceding["start_seconds"]))
            departure = crossing(min(expected["start_seconds"], release)) if i else cue
            if departure is None or cue is None:
                raise ValueError("Score follower did not reach all cues")
            events.append(dict(section=expected["section"], period=expected["syllables"],
                               palette=palette.get(i), cue_seconds=cue,
                               reference_seconds=actual["start_seconds"],
                               error_seconds=cue-actual["start_seconds"], departure_seconds=departure))
            requests.append(dict(actual, command_seconds=departure))
        report[name] = events
        (output/f"{name}-requests.json").write_text(json.dumps(requests,indent=2), encoding="utf-8")
    (output/"cue-timing.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Training bins: {len(x)}. Reno feature-prefix checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "alignment", "annotations", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--portland", action="store_true")
    run(**vars(parser.parse_args()))
