"""Recoil and actual two-null-leg relay areas in a flat three-dimensional laboratory."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def recoil(mass, epsilon):
    # Elastic reflection from a free mirror; its rest mass stays fixed.
    returned = mass * epsilon / (mass + 2 * epsilon)
    p = epsilon + returned
    final_energy = mass + epsilon - returned
    assert math.isclose(final_energy ** 2 - p ** 2, mass ** 2)
    eta = math.asinh(p / mass)
    assert math.isclose(eta, math.log1p(2 * epsilon / mass))
    return returned, eta


def relay_area(T, X, count):
    # Reconstruct each relay via its outgoing ray and the independent return-to-q condition.
    mu, weights = np.polynomial.legendre.leggauss(count)
    area = 0.
    for m, w in zip(mu, weights):
        transverse = math.sqrt(1 - m*m)
        lo, hi = 0., T
        for _ in range(66):
            arrival = (lo + hi) / 2
            inbound = math.hypot(X - m * arrival, transverse * arrival)
            if arrival + inbound < T:
                lo = arrival
            else:
                hi = arrival
        lam = (lo + hi) / 2
        assert math.isclose(lam, (T*T - X*X) / (2 * (T - X*m)), abs_tol=2e-14)
        area += 2 * math.pi * w * lam ** 2
    return area


def integrate_clock(eta, tick, tau=1, width=1/512):
    # Smooth monotone test kick centered at tick. Integrate cosh and sinh of the rapidity.
    mu, weights = np.polynomial.legendre.leggauss(48)
    v = (mu + 1) / 2
    y = eta * v**2 * (3 - 2*v)
    pre, post = tick - width / 2, tau - tick - width / 2
    time = pre + width * np.dot(weights, np.cosh(y)) / 2 + post * math.cosh(eta)
    x = width * np.dot(weights, np.sinh(y)) / 2 + post * math.sinh(eta)
    return time, x


def run():
    d = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    mass, epsilon, tau = d["clock_mass"], d["source_photon_energy"], d["proper_duration"]
    returned, eta = recoil(mass, epsilon)
    C = math.cosh(eta) - 1
    w = d["switch_window_over_duration"]
    records = []
    for s in d["relative_impulse_instants"]:
        T = tau * (s + (1-s) * math.cosh(eta))
        X = tau * (1-s) * math.sinh(eta)
        invariant = T*T - X*X
        assert math.isclose(invariant, tau*tau*(1 + 2*s*(1-s)*C))
        A = relay_area(T, X, 64)
        assert abs(A - relay_area(T, X, 24)) < 2e-13
        assert math.isclose(A, math.pi * invariant, abs_tol=5e-14)
        t2, x2 = integrate_clock(eta, s*tau, tau, w*tau)
        smooth = (t2*t2 - x2*x2) / tau**2
        assert abs(smooth - invariant / tau**2) <= 2*w*C
        records.append({"tick_fraction": s, "inertial_T": round(T, 11), "inertial_X": round(X, 11),
                        "relay_area_over_pi_tau_squared": round(A / (math.pi*tau*tau), 11),
                        "smooth_area_over_pi_tau_squared": round(smooth, 11)})
    # Energy uncertainty and finite acceleration interval are allowed to differ across the runs.
    band = d["halfwidth_of_energy_over_mass"]
    c = lambda ratio: 2 * ratio ** 2 / (1+2*ratio)
    c_low, c_high = c(epsilon/mass-band), c(epsilon/mass+band)
    gap = records[1]["relay_area_over_pi_tau_squared"] - records[0]["relay_area_over_pi_tau_squared"]
    conservative = c_low / 2 - 3 * c_high / 8 - 4*w*c_high
    assert math.isclose(gap, 1/32) and conservative > 2*d["ranging_error_in_area_over_pi_tau_squared"]
    return {"energy_returned": returned, "mirror_final_energy": mass + epsilon - returned,
            "mirror_final_momentum": epsilon + returned, "rapidity": round(eta, 11),
            "predicted_relay_areas": records, "normalized_ideal_difference": gap,
            "normalized_gap_min_before_ranging_errors": round(conservative, 11),
            "pair_ranging_error_allowance": 2*d["ranging_error_in_area_over_pi_tau_squared"],
            "observed_route": "p to relay to q in flat space; transverse area element per launch solid angle"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    out = HERE / "results.json"
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == data
    else:
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("2647 main", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
