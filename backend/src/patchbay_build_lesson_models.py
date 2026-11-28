"""Build combined tutorial models from synthetic lessons and optional recorded inputs."""

import argparse
from pathlib import Path
import subprocess
import sys


LESSONS = (
    ("envelope", "tutorial-envelope", ()),
    ("kepler", "tutorial-kepler", ()),
    ("phase", "tutorial-phase", ()),
    ("presentation", "tutorial-presentation", ()),
    ("reprise_view", "tutorial-reprise-palette-render-tuned", ("--palette",)),
    ("role", "tutorial-stage-roles", ()),
    ("shape", "tutorial-shape", ()),
    ("transition", "tutorial-transition", ()),
)


def build(output: Path, recorded: list[tuple[str, str, tuple[str, ...]]]) -> None:
    source = Path(__file__).resolve().parent
    for name, directory, flags in (*LESSONS, *recorded):
        subprocess.run(
            [sys.executable, str(source / f"patchbay_{name}_lesson.py"),
             "--output", str(output / directory), *flags],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--role-candidates", type=Path)
    parser.add_argument("--role-held", nargs="+")
    parser.add_argument("--reprise-train", nargs="+")
    parser.add_argument("--reprise-held", nargs="+")
    parser.add_argument("--camera-sweep", type=Path)
    parser.add_argument("--camera-held-sites", nargs="+")
    parser.add_argument("--gain-train", type=Path)
    parser.add_argument("--gain-held", type=Path)
    parser.add_argument("--gain-baseline", type=Path)
    parser.add_argument("--anchor-probes", type=Path)
    parser.add_argument("--anchor-relative-loss", action="store_true")
    args = parser.parse_args()
    recorded = []
    inputs = (
        (args.role_candidates, args.role_held, "role candidates and held recording names"),
        (args.reprise_train, args.reprise_held, "reprise training and held recordings"),
        (args.camera_sweep, args.camera_held_sites, "camera sweep and held site IDs"),
    )
    for data, held, description in inputs:
        if bool(data) != bool(held):
            parser.error(f"Supply both {description}")
    if args.role_candidates:
        recorded.append(("initial_role", "tutorial-initial-role",
                         ("--input", str(args.role_candidates), "--held", *args.role_held)))
    if args.reprise_train:
        recorded.append(("reprise", "tutorial-reprise-spectral-tempo",
                         ("--spectral", "--augment-tempo", "--train", *args.reprise_train,
                          "--held", *args.reprise_held)))
    if args.camera_sweep:
        recorded.append(("camera", "tutorial-camera-turn",
                         ("--input", str(args.camera_sweep), "--held-sites", *args.camera_held_sites)))
    gain_inputs = (args.gain_train, args.gain_held, args.gain_baseline)
    if any(gain_inputs) and not all(gain_inputs):
        parser.error("Supply gain training and held replays and the baseline model")
    if all(gain_inputs):
        recorded.append(("cyclebank_gain", "tutorial-shared-window",
                         ("--train", str(args.gain_train), "--held", str(args.gain_held),
                          "--baseline", str(args.gain_baseline))))
    if args.anchor_relative_loss and not args.anchor_probes:
        parser.error("Relative anchor loss requires anchor probes")
    if args.anchor_probes:
        flags = ("--relative-loss",) if args.anchor_relative_loss else ()
        recorded.append(("anchor", "tutorial-anchor-rotating",
                         ("--input", str(args.anchor_probes), *flags)))
    build(args.output, recorded)
