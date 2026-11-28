"""Create the controlled quiet reprise used in the combined browser lesson."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]


def write_fixture(source: Path, output: Path) -> None:
    rate = sf.info(source).samplerate
    opening, _ = sf.read(source, frames=18 * rate, dtype="float64", always_2d=True)
    if len(opening) != 18 * rate:
        raise ValueError("The fixture needs at least 18 seconds of source audio")
    return_phrase = 0.693 * resample_poly(opening[11 * rate:], 26, 25, axis=0)
    # Smooth the cuts without changing the phrase matching window.
    fade = np.linspace(0.0, 1.0, max(2, round(0.05 * rate)))[:, None]
    opening[-len(fade):] *= fade[::-1]
    return_phrase[:len(fade)] *= fade
    return_phrase[-len(fade):] *= fade[::-1]
    silence = np.zeros((rate, opening.shape[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, np.concatenate((opening, silence, return_phrase, silence)), rate, subtype="FLOAT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_fixture(args.source, args.output)
