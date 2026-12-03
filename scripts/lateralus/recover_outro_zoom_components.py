"""Recover the generator's timed outro pullback and separate kick Drive."""
import hashlib
import json
import math
from pathlib import Path
import sys


def smooth(x):
    x = min(max(x, 0.), 1.)
    return x*x*x*(10. + x*(-15. + 6.*x))


def main():
    band_path, score_path, output_path = map(Path, sys.argv[1:4])
    band_bytes, score_bytes = band_path.read_bytes(), score_path.read_bytes()
    bands = [[float(v) for v in row.split()] for row in band_bytes.decode("utf-8").splitlines() if row.strip()]
    score = json.loads(score_bytes)
    fps, frames = score["fps"], score["frames"]
    if fps != 60 or len(bands) != len(frames):
        raise ValueError("studio source clock or band length differs")
    body = 0.
    kick = 0.
    attacks = []
    for row in bands:
        body += (row[0]-body)*.09
        attack = min(max((row[0]-body-.09)/.62, 0.), 1.)
        kick = max(attack, kick*.84)
        attacks.append(kick)
    # 531–531.7 is a blend with the prior scene, and needs separate source
    # values; do not misrepresent it as this pure, unblended outro formula.
    first = math.ceil(531.7*fps - 1e-9)
    values = []
    error = 0.
    for i in range(first, len(frames)):
        t = i/fps
        remaining = min(max(1.-(t-533.)/31.25, 0.), 1.)
        pullback = smooth(1.-remaining**3)
        fade_kick = 1.-smooth((t-552.25)/12.)
        drive = .32*attacks[i]*fade_kick
        exit_progress = min(max((t-546.)/18.25, 0.), 1.)
        exit_mix = exit_progress**2*(3.-2.*exit_progress)
        authored = 2.4*math.pow(1.05/2.4, pullback)*math.pow(.32/1.05, exit_mix)
        final = (2.4*math.pow(1.05/2.4, pullback)*(1.+drive))*math.pow(.32/1.05, exit_mix)
        error = max(error, abs(final-frames[i][4]))
        values.append({"authored_zoom":authored,"kick_attack":attacks[i],
                       "kick_gain":.32*fade_kick,"kick_multiplier":1.+drive,"final_zoom":final})
    if error > 1e-12:
        raise ValueError(f"outro zoom differs from reference: {error}")
    out = {"version":1,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
           "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),"fps":fps,"first_frame":first,
           "source":"studio_low_band_attack", "max_zoom_error":error,
           "automation":{"pullback_start":533.,"pullback_duration":31.25,"exit_start":546.,"exit_duration":18.25,
                         "kick_fade_start":552.25,"kick_fade_duration":12.,"kick_gain":.32},
           "limitation":"531–531.7 seconds uses a prior-scene transition and is not represented here.",
           "frames":values}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"first_frame":first,"frames":len(values),"max_zoom_error":error}))


if __name__ == "__main__":
    main()
