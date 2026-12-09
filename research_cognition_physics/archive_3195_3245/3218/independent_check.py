"""Odd two-body spectrum from a shallow dimer and its static mechanical polarizability."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
SAMPLE = json.loads((HERE.parent / "3216/inputs.json").read_text(encoding="utf8"))


def panel(lo, hi, order):
    x, w = leggauss(order)
    return (lo + hi + (hi - lo) * x) / 2, w * (hi - lo) / 2


def odd_weight(qa, theta_max, order):
    # k/kappa = tan(theta) compactifies the infinite radial domain.
    theta, w = panel(0, theta_max, order)
    x = np.tan(theta)[:, None]
    u, wu = panel(-1, 1, order)
    shift = qa / 2
    center = 1 + x**2 + shift**2
    cross = 2 * x * shift * u
    odd = cross / (center**2 - cross**2)
    angular = (odd**2) @ wu
    return (2 / math.pi) * np.dot(w, x[:, 0]**2 * (1 + x[:, 0]**2) * angular)


def evaluate():
    h = SAMPLE["h_J_s"]
    hbar = h / (2 * math.pi)
    mass = SAMPLE["li6_mass_u"] * SAMPLE["atomic_mass_unit_kg"]
    binding_hz = 1000 * min(SAMPLE["finite_size_test"]["binding_kHz"])
    binding = h * binding_hz
    kappa = math.sqrt(mass * binding) / hbar
    q = 4 * math.pi / (SAMPLE["geometry"]["lambda_nm"] * 1e-9)
    qa = q / kappa
    recoil_hz = (hbar * q)**2 / (4 * mass * h)
    total = (1 - math.atan(qa / 2) / (qa / 2)) / 2
    fractions = []
    for end_energy in (1.5, 2, 3, 5):
        upper = math.atan(math.sqrt(end_energy - 1))
        weight = odd_weight(qa, upper, 48)
        assert abs(weight - odd_weight(qa, upper, 32)) < 1e-12
        fractions.append({"top_frequency_kHz": round((recoil_hz + end_energy*binding_hz)/1000, 6),
                          "weight_per_pair": round(weight, 9),
                          "fraction_of_odd_total": round(weight / total, 9)})
    assert abs(odd_weight(qa, math.pi / 2, 48) - total) < 1e-13
    theta, w = panel(0, math.pi/2, 48)
    x = np.tan(theta)
    measure = 4/(3*math.pi) * x**4 / (1+x**2)**3
    assert abs(w @ measure - 1/24) < 1e-13
    assert abs(2 * w @ (measure/(1+x**2)) - 1/32) < 1e-13
    assert abs(w @ (measure*(1+x**2)) - 1/4) < 1e-13
    susceptibility = 1/(32*kappa**2*binding)
    force = .1 * kappa * binding
    return {"binding_kHz": binding_hz/1000, "qa": round(qa, 9), "sample_length_nm": round(1e9/kappa, 7),
            "odd_threshold_kHz": round((recoil_hz+binding_hz)/1000, 6),
            "odd_total_per_pair": round(total, 9), "finite_windows": fractions,
            "chi_m_per_N": float(f"{susceptibility:.9g}"),
            "illustrative_force_N": float(f"{force:.9g}"),
            "one_sided_second_order_shift_Hz": round(-susceptibility*force**2/(2*h), 6),
            "one_sided_induced_half_separation_nm": round(susceptibility*force*1e9, 8),
            "symmetric_second_order_shift_Hz": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = evaluate()
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == data
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")

