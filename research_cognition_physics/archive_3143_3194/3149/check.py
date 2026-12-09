"""Spectral flow at a local seam in two finite periodically closed strips."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def hamiltonian(k, width, g, orientation, derivative=False):
    """Blocks along y have real hopping, nearest-neighbour sin/cos along x."""
    n = 4 * width
    h = np.zeros((n, n))
    for strip, eta in enumerate([1, orientation]):
        base = strip * 2 * width
        for y in range(width):
            a = base + 2 * y
            h[a, a] = eta * (math.cos(k) if derivative else math.sin(k))
            h[a + 1, a + 1] = -h[a, a]
            v = -math.sin(k) if derivative else math.cos(k) - 1
            h[a, a + 1] = h[a + 1, a] = v
            if y + 1 < width and not derivative:
                h[a + 1, a + 2] = h[a + 2, a + 1] = 1
    if not derivative:
        left, right = 2 * width - 1, 2 * width
        h[left, right] = h[right, left] = g
    return h


def modes(k, w, g, eta):
    energy, vec = np.linalg.eigh(hamiltonian(k, w, g, eta))
    velocities = np.sum(vec * (hamiltonian(k, w, g, eta, True) @ vec), axis=0)
    weights = np.sum(vec[2 * w - 1:2 * w + 1] ** 2, axis=0)
    return energy, velocities, weights


def edge_lines(k, w, g, eta):
    en, vel, prob = modes(k, w, g, eta)
    ids = sorted(np.argsort(prob)[-2:], key=lambda i: en[i])
    return [[round(float(v), 9) for v in (en[i], vel[i], prob[i])] for i in ids]


def exact_zero_polynomial(w, g, parity):
    """P(tan(k/2)); drop the polynomial's k=0 root, treated separately."""
    def combine(terms):
        result = [Fraction(0)] * max(len(v) + shift for v, shift, scale in terms)
        for poly, shift, scale in terms:
            for i, c in enumerate(poly):
                result[i + shift] += c * scale
        return result
    last, curr = [1], [1, 0, 5]
    for _ in range(2, w):
        last, curr = curr, combine([(curr, 0, 1), (curr, 2, 5), (last, 4, -4)])
    return combine([(curr, 1, 4), (curr, 0, -2 * parity * g), (last, 3, -4)])


def sturm_positive_roots(poly):
    """Exact signed remainders, normalized with positive scalings."""
    seq = [poly, [i * poly[i] for i in range(1, len(poly))]]
    while len(seq[-1]) > 1:
        rem, divisor = seq[-2][:], seq[-1]
        while len(rem) >= len(divisor):
            shift, scale = len(rem) - len(divisor), rem[-1] / divisor[-1]
            for i, c in enumerate(divisor):
                rem[i + shift] -= scale * c
            while rem and rem[-1] == 0:
                rem.pop()
        if not rem:
            break
        seq.append([-v / abs(rem[-1]) for v in rem])
    assert all(isinstance(a, Fraction) for row in seq for a in row)
    def changes(values):
        signs = [1 if v > 0 else -1 for v in values if v != 0]
        return sum(x != y for x, y in zip(signs, signs[1:]))
    at_zero = changes([p[0] for p in seq])
    at_infty = changes([p[-1] for p in seq])
    return [at_zero, at_infty, at_zero - at_infty]


def calculate():
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    geom = inp["geometry"]
    w, length = geom["width"], geom["circumference"]
    assert (geom["mass"], geom["interrow_hopping"], geom["chemical_potential"]) == (-1, 1, 0)
    g = Fraction(*geom["seam_hopping_rational"])
    k = inp["spectroscopy"]["holdout_k"]
    certs = {}
    for parity in [1, -1]:
        polynomial = exact_zero_polynomial(w, g, parity)
        certs[str(parity)] = sturm_positive_roots(polynomial)
        if parity == 1:
            left, right = 0.01, float(g)
            for _ in range(54):
                mid = (left + right) / 2
                if np.polynomial.polynomial.polyval(mid, [float(c) for c in polynomial]) < 0:
                    left = mid
                else:
                    right = mid
            root = 2 * math.atan((left + right) / 2)
    assert [certs["1"][2], certs["-1"][2]] == [1, 0]
    gf = float(g)
    at_root = []
    for kr in [-root, root]:
        en, vel, prob = modes(kr, w, gf, -1)
        i = np.argmin(abs(en))
        assert abs(en[i]) < 1e-12 and vel[i] < 0 and prob[i] > 0.9
        at_root.append([round(float(v), 9) for v in (kr, vel[i], prob[i], (length * kr) % math.tau)])
    res = {"round": 3149, "w": w, "length": length, "g": gf, "spectral_records": {},
           "Sturm_at_zero_at_infinity_number_positive": certs,
           "opposite_bulk_zero_k_velocity_seamweight_twist_rad": at_root}
    for eta in [1, -1]:
        res["spectral_records"][str(eta)] = {
            "zero_twist_j0_energy_derivative_seam_weight": edge_lines(0, w, gf, eta),
            "holdout_energies_velocities_weights": edge_lines(k, w, gf, eta)}
    exp = inp["experimental_comparison"]
    res["experimental_residuals_in_h_over_e_squared"] = np.round(
        np.array(exp["rows"]) - np.array(exp["ideal_rows"]), 4).tolist()
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = calculate()
    path = HERE / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
        print("3149 check OK")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

