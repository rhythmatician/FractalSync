"""Compare landmark bands and the deep inverse-orbit multiplier prediction."""

import mpmath as mp

from check_julia_spiral_landmarks import landmarks


def summarize(samples, depths):
    selected = [samples[n - 1] for n in depths]
    weight = sum(abs(w) ** 2 for w, _ in selected)
    fit = sum(w.conjugate() * dw for w, dw in selected) / weight
    total = sum(abs(dw) ** 2 for _, dw in selected)
    residual = sum(abs(dw - fit * w) ** 2 for w, dw in selected) / total
    turns = [mp.im(dw / w) for w, dw in selected]
    return fit, residual, (min(turns), max(turns))


def main():
    mp.mp.dps = 60
    center = mp.mpc("-0.7269", "0.1889")
    step = mp.mpf("0.00025")
    bands = (
        (128, 256, 512, 768, 1024),
        (160, 288, 544, 800, 1056),
        (768, 832, 896, 960, 1024),
    )
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            c = center + step * mp.mpc(x, y)
            samples = list(landmarks(c, 1088))
            multiplier = 1 - mp.sqrt(1 - 4 * c)
            assert abs(multiplier) > 1
            predicted = -2 / (multiplier * (1 - multiplier))
            w1, dw1 = samples[1023]
            w2, dw2 = samples[1087]
            slope = (dw2 / w2 - dw1 / w1) / 64
            results = [summarize(samples, band) for band in bands]
            print(
                f"offset ({x:+d},{y:+d}) | residuals "
                + " ".join(f"{float(residual):.1%}" for _, residual, _ in results)
                + f" | outer-to-inner turn extrema {float(results[0][2][0]):+.1f},"
                f" {float(results[0][2][1]):+.1f}"
                + f" | deep slope error {float(abs(slope - predicted) / abs(predicted)):.2%}"
            )
            if x == y == 0:
                print("  fitted rates:", ", ".join(mp.nstr(fit, 7) for fit, _, _ in results))
                print("  deep slope:", mp.nstr(slope, 7), "predicted:", mp.nstr(predicted, 7))


if __name__ == "__main__":
    main()
