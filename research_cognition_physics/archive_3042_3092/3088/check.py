"""Phase-referenced comparison of two finite material generators."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def propagator(generator, area):
    values, vectors = np.linalg.eigh(generator)
    return (vectors * np.exp(-1j * area * values)) @ vectors.conj().T


def norm(matrix):
    return float(np.linalg.norm(matrix, ord=2))


def finite_bound(times, budget, tolerance, limit):
    # Synthetic shorter exposures bound the logarithm even when either direct scan wraps.
    candidates = []
    for p in range(-limit, limit + 1):
        for q in range(-limit, limit + 1):
            area = p * times[0] + q * times[1]
            if not 0 < area * budget < math.pi / 3:
                continue
            radius = 2 * math.sin(area * budget / 2)
            bound = (abs(p) + abs(q)) * tolerance / (area * (1 - radius))
            candidates.append((bound, p, q, area))
    bound, p, q, area = min(candidates)
    return {"multiplicities": [p, q], "synthetic_area": area, "generator_bound": bound}


def run(data):
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1., -1.])
    material, cfg, field = (data[key] for key in ("materials", "calibration", "field_example"))
    measured = material["exchange_x"] * x + material["detuning_z"] * z
    reversed_exchange = -material["exchange_x"] * x + material["detuning_z"] * z
    s1, s2, test = cfg["first"], math.sqrt(cfg["second_squared"]), cfg["held_out"]
    u, alternative = propagator(measured, test), propagator(reversed_exchange, test)
    plus = np.array([1, 1]) / math.sqrt(2)
    ramsey_contrast = float((plus @ (u - alternative) @ plus).imag)
    assert np.allclose(abs(u)**2, abs(alternative)**2)
    assert abs(ramsey_contrast) > 0.6

    aliases = []
    for n in cfg["pell_denominators"]:
        nearest = round(n * s2)
        # Rationalize the residual to avoid cancellation for the largest examples.
        residual = (2 * n**2 - nearest**2) / (n * s2 + nearest)
        gap_second = 2 * abs(math.sin(math.pi * residual))
        assert n % 2 == 1 and abs(2 * n**2 - nearest**2) == 1
        aliases.append({"n": n, "second_scan_error": gap_second, "half_scan_error": 2.0})
    bound = finite_bound((s1, s2), cfg["norm_budget"], cfg["per_scan_operator_tolerance"],
                         cfg["integer_search_limit"])
    bound["held_out_unitary_bound"] = abs(test) * bound["generator_bound"]
    # A fresh off-axis error is an explicit noncommuting test of the certificate.
    y = np.array([[0, -1j], [1j, 0]])
    perturbed = measured + 0.00063 * y
    for s in (s1, s2):
        assert norm(propagator(measured, s) - propagator(perturbed, s)) < cfg["per_scan_operator_tolerance"]
    assert norm(u - propagator(perturbed, test)) <= bound["held_out_unitary_bound"]

    lam = field["displacement_channel"]
    # y(y-1) Z vanishes on both calibration arms, and has opposite slopes there.
    slope_changes = [float(lam * (2 * coordinate - 1)) for coordinate in (0, 1)]
    freq = material["energy_scale_Hz"]
    redshift = field["acceleration_m_s2"] * field["height_m"] / field["c_m_s"]**2
    return {
        "binding_doublet_span_in_units": float(np.ptp(np.linalg.eigvalsh(measured))),
        "reversed_exchange_ramsey_imaginary_difference": ramsey_contrast,
        "diagonal_preparation_population_difference": round(float(np.max(abs(abs(u)**2 - abs(alternative)**2))), 12),
        "aliases": aliases, "finite_precision_certificate": bound,
        "force_difference_on_two_arms_in_units_for_z_up": slope_changes,
        "proper_time_s_for_first_scan": 1 / (2 * math.pi * freq),
        "laboratory_days_for_one_metre_weak_field_scan": 1 / (2 * math.pi * freq * redshift * 86400),
    }


def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
