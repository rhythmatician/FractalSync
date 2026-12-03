"""Compare the preserved score with a freshly generated historical score.

This checks outputs, not whether the original source's intent is preserved.
Pass the two JSON files as positional arguments; stdout is a scene-by-scene audit.
"""

import json
import math
import sys
from pathlib import Path


def main() -> None:
    reference = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    generated = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if reference["fps"] != generated["fps"] or len(reference["frames"]) != len(generated["frames"]):
        raise ValueError("Scores have different clocks or lengths")
    cues = reference["cues"]
    # Scene labels and cue times can have been edited after generation. Use the
    # preserved score's intervals; numerical equality is still meaningful.
    names = ("c_real", "c_imag", "center_real", "center_imag", "zoom", "phase", "saturation", "brightness", "palette", "rotation")
    fps = reference["fps"]
    for index, (start, name) in enumerate(cues):
        end = cues[index + 1][0] if index + 1 < len(cues) else len(reference["frames"]) / fps
        begin_frame, end_frame = math.ceil(start * fps), min(math.ceil(end * fps), len(reference["frames"]))
        errors = [0.0] * len(names)
        for frame in range(begin_frame, end_frame):
            for column in range(len(names)):
                delta = abs(reference["frames"][frame][column] - generated["frames"][frame][column])
                if column == 5:
                    delta = abs((delta + 0.5) % 1.0 - 0.5)
                errors[column] = max(errors[column], delta)
        matches = [field for field, error in zip(names, errors) if error <= 1e-7]
        print(json.dumps({"scene": name, "start_seconds": start, "end_seconds": end, "frames": end_frame - begin_frame, "matches_at_1e-7": matches, "max_c_error": max(errors[:2])}))


if __name__ == "__main__":
    main()
