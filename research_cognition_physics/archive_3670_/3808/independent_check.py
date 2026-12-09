"""Exact angular identities and an independent integration in emission time."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def calculate():
    d = json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf8"))
    t0, tg = d["source_recoils_eV"]
    amplitude = 2 * math.sqrt(t0 * tg)
    tau = d["source_half_life_fs"] / math.log(2)
    b = 3 * (d["design_second_moment_rms_eV"] / amplitude) ** 2
    assert 0 < b < 1
    s = 2 * b / (1 - b)
    gamma_rate = d["redirection_rate_per_mean_life"]
    ca = math.cos(math.radians(d["gate_half_angle_deg"]))
    nodes, weights = np.polynomial.legendre.leggauss(80)
    y = (nodes + 1) / 2  # y = exp(-t/tau) is uniform
    u = y ** (1 / s)
    def avg(v):
        return float(np.dot(weights / 2, v))
    assert abs(avg(u ** 2) - b) < 1e-10
    angles, w = np.polynomial.legendre.leggauss(18)
    w = w / 2
    # Joint distribution before a reset is diagonal; after it the two axes
    # have independent uniform projections. These have the same marginals.
    straight = np.diag(w)
    reset = np.outer(w, w)
    assert np.allclose(straight.sum(axis=0), reset.sum(axis=0))
    assert np.allclose(straight.sum(axis=1), reset.sum(axis=1))
    product = np.outer(angles, angles)
    dir0 = 3 * float(np.sum(straight * product))
    dir1 = 3 * float(np.sum(reset * product))
    intervals = []
    for rate in [0, gamma_rate]:
        persistence = y ** rate
        numerical = avg(u * (dir0 * persistence + dir1 * (1 - persistence)))
        exact = 1 / (1 + 1 / s + rate)
        assert abs(numerical - exact) < 1e-9
        intervals.append([ca * exact, exact])
    gap = intervals[0][0] - intervals[1][1] - 2 * d["max_residual_systematic_per_model"]
    x_max = 1 + d["assumed_heat_noise_bound_eV"] / amplitude
    y_max = 1 + math.sqrt(tg / t0) * (1 - ca) + d["assumed_mechanical_noise_bound_fraction_initial_recoil"]
    bound = 3 * x_max * y_max
    # With |Z| <= bound, P(|mean - E| >= gap/2) <= 2 exp(-N gap^2/(8 bound^2)).
    n = math.floor(8 * bound ** 2 * math.log(2 / d["alpha"]) / gap ** 2) + 1
    assert gap > 0 and 2 * math.exp(-n * gap ** 2 / (8 * bound ** 2)) < d["alpha"]
    return {"scope": "design example; same-event mechanical readout outstanding",
            "mean_life_fs": round(tau, 6), "central_kinetic_deposit_eV": round(t0 + tg, 6),
            "doppler_amplitude_eV": round(amplitude, 6),
            "relative_gamma_momentum_variation_bound": round(amplitude / (1000 * d["source_excited_gamma_kev"]), 8),
            "speed_second_moment": round(b, 7), "speed_decay_time_over_mean_life": round(s, 7),
            "straight_and_direction_reset_correlator_intervals": [[round(v, 7) for v in pair] for pair in intervals],
            "remaining_separation_after_systematics": round(gap, 7),
            "sufficient_independent_accepted_events": n}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = calculate()
    path = ROOT / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == result
    else:
        with path.open("x", encoding="utf8", newline="\n") as out:
            out.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))
