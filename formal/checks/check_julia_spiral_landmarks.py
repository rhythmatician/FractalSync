"""Measure a ladder of marked preperiodic Julia points without a renderer."""

import mpmath as mp


def landmarks(c, depth):
    """Pull back -p, choosing the square root closest to p at each step."""
    p = (1 - mp.sqrt(1 - 4 * c)) / 2
    dp = 1 / (1 - 2 * p)
    q, dq = -p, -dp
    for _ in range(depth):
        root = mp.sqrt(q - c)
        q = min((root, -root), key=lambda z: abs(z - p))
        dq = (dq - 1) / (2 * q)
        yield q - p, dq - dp


def main():
    mp.mp.dps = 60
    c = mp.mpc("-0.7269", "0.1889")
    indices = (128, 256, 512, 768, 1024)
    samples = list(landmarks(c, max(indices)))
    h = mp.mpf("1e-18")
    for direction in (1, 1j):
        plus = list(landmarks(c + h * direction, max(indices)))
        minus = list(landmarks(c - h * direction, max(indices)))
        for (w, dw), (wp, _), (wm, _) in zip(samples, plus, minus):
            assert abs((wp - wm) / (2 * h) - dw * direction) < mp.mpf("1e-20")
    print("depth  radius       d(log radius)/dx  d(angle)/dx")
    selected = [samples[n - 1] for n in indices]
    for n, (w, dw) in zip(indices, selected):
        assert (-dw) / (-w) == dw / w
        rate = dw / w
        print(f"{n:5d}  {float(abs(w)):10.6f}  {float(rate.real):16.6f}  {float(rate.imag):11.6f}")
    weight = sum(abs(w) ** 2 for w, _ in selected)
    fit = sum(w.conjugate() * dw for w, dw in selected) / weight
    total = sum(abs(dw) ** 2 for _, dw in selected)
    residual = sum(abs(dw - fit * w) ** 2 for w, dw in selected) / total
    print("Common complex rate for +real motion:", mp.nstr(fit, 8))
    print("Residual displacement energy fraction:", mp.nstr(residual, 6))


if __name__ == "__main__":
    main()
