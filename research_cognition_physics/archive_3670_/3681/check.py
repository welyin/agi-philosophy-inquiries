"""Inclusive weak calibration and signed pair heat, in natural MeV units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def response(s, masses):
    ratio = 4 * np.square(masses) / s
    return (1 + 0.5 * ratio) * np.sqrt(np.maximum(0, 1 - ratio))


def heat(mass, cold, hot, prefactor, cutoff, n, band=None, blocking=True):
    """Each mass has unit weight. prefactor includes all three neutrino flavours."""
    lower, upper = (2 * mass, cutoff) if band is None else (
        max(2 * mass, band[0]), min(cutoff, band[1])
    )
    if lower >= upper:
        return 0.
    nodes, weights = np.polynomial.legendre.leggauss(n)
    # Coordinates sqrt(s)=lower+t^2, q0=sqrt(s)+y^2 smooth the thresholds.
    tmax = math.sqrt(upper - lower)
    t = (nodes + 1) * tmax / 2
    u = lower + t*t
    outer = weights * tmax * t * 2 * u
    ymax = np.sqrt(cutoff - u)[:, None]
    y = (nodes + 1) * ymax / 2
    inner = weights * ymax * y
    q0 = u[:, None] + y*y
    q = y * np.sqrt(2*u[:, None] + y*y)
    beta = np.sqrt(np.maximum(0, 1 - (2*mass/u)**2))

    def angular_moments(speed, temp):
        centre = q0[:, :, None] / 2
        delta = (q * speed)[:, :, None] * nodes / 2
        factor = 1 / ((1+np.exp(-(centre+delta)/temp)) * (1+np.exp(-(centre-delta)/temp)))
        return factor @ weights, factor @ (weights * nodes**2)

    if blocking:
        a0, a2 = angular_moments(1, cold)
        b0, b2 = angular_moments(beta[:, None], hot)
        v2 = beta[:, None]**2
        angle = ((2-v2)*a0*b0 + v2*(a2*b2 + .5*(a0-a2)*(b0-b2))) / (4*(1-v2/3))
    else:
        angle = 2.
    population = np.exp(-q0/hot) - np.exp(-q0/cold)
    integrand = u[:, None]**4 * response(u*u, mass)[:, None] * q*q0 * population * angle
    return float(prefactor * (outer @ np.sum(inner*integrand, axis=1)))


def calculate():
    cfg = load(HERE / "inputs.json")
    source = load(HERE / cfg["matter"])
    masses = source["reference_electron_mass_MeV"] * np.array(source["relative_masses"])
    normalization = cfg["contact_G_MeV_inverse_squared"]**2 / (6*math.pi)
    prefactor = cfg["neutrino_flavours"] * normalization / (64*math.pi**4)
    hot, cold = cfg["charged_temperature_MeV"], cfg["neutrino_temperature_MeV"]
    band = cfg["held_out_cm_energy_band_MeV"]
    high = response(cfg["calibration_cm_energy_MeV"]**2, masses)
    middle = np.array(cfg["calibration_weights_used_to_construct_single_rate"])
    null = np.cross(np.ones(3), high)
    lam = -middle/null
    endpoints = np.stack([middle+step*null for step in (lam[null>0].max(), lam[null<0].min())])
    endpoints[np.abs(endpoints)<1.e-14] = 0.
    rank_matrix = np.stack([np.ones(3), high, response(np.mean(band)**2, masses)])
    assert np.all(endpoints >= 0) and np.allclose(endpoints.sum(axis=1), cfg["sum_of_extra_vector_weights"])
    assert np.allclose(endpoints @ high, middle @ high) and np.linalg.matrix_rank(rank_matrix)==3
    cutoff = 24.

    def integrate(edge, nodes, energy_gate=None):
        return np.array([heat(m, cold, hot, prefactor, edge, nodes, energy_gate) for m in masses])

    all_heat = integrate(cutoff, 64)
    gate_heat = integrate(cutoff, 64, band)
    independent_grid = integrate(20., 40)
    band_check = integrate(20., 40, band)
    z = cutoff/hot
    tail = prefactor*(2/3)*hot**9*math.factorial(8)*math.exp(-z)*sum(z**k/math.factorial(k) for k in range(9))
    classical = heat(0., cold, hot, prefactor, cutoff, 64, blocking=False)
    exact_classical = 576*normalization/math.pi**4*(hot**9-cold**9)
    assert abs(classical/exact_classical-1) < 1.e-8
    assert heat(masses[0], hot, hot, prefactor, cutoff, 24) == 0.
    for fine, coarse in ((all_heat, independent_grid), (gate_heat, band_check)):
        assert np.allclose(fine, coarse, atol=tail*4, rtol=1.e-6)
    rates = endpoints @ all_heat
    window = endpoints @ gate_heat
    assert (min(rates)>0 and min(window)==0 and (max(rates)-min(rates))>2*max(rates)*cfg["holdout_ratio_precision"])
    return {
        "mass_MeV": masses.tolist(), "response_at_4_MeV": high.tolist(),
        "weight_endpoints": endpoints.tolist(),
        "equal_trace": endpoints.sum(axis=1).tolist(), "equal_calibration": (endpoints@high).tolist(),
        "independent_observable_determinant": float(np.linalg.det(rank_matrix)),
        "contact_normalization_MeV_inverse_fourth": normalization,
        "extra_pair_heat_unit_weight_MeV_fifth": all_heat.tolist(),
        "extra_pair_heat_band_unit_weight_MeV_fifth": gate_heat.tolist(),
        "extra_pair_heat_at_endpoints_MeV_fifth": rates.tolist(),
        "extra_pair_heat_band_at_endpoints_MeV_fifth": window.tolist(),
        "extra_full_heat_relative_separation": float(abs(np.diff(rates)[0])/max(rates)),
        "quadrature_max_relative_change_full": float(np.max(abs(all_heat/independent_grid-1))),
        "quadrature_relative_change_light_window": float(abs(gate_heat[0]/band_check[0]-1)),
        "cutoff_24_MeV_tail_absolute_bound_per_unit_weight_MeV_fifth": tail,
        "unblocked_massless_relative_error": abs(classical/exact_classical-1),
        "common_initial_state_equal_temperature_pair_heat": 0.,
        "scope": "extra charged species pair creation/annihilation instantaneous heat; crossed elastic channel and expansion needed for total cosmological evolution"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--write", action="store_true")
    options.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    output = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.write:
        (HERE / "results.json").write_text(output, encoding="utf-8")
    if args.check:
        saved = load(HERE / "results.json")
        assert data.keys() == saved.keys()
        roundoff_fields = {
            "quadrature_max_relative_change_full",
            "quadrature_relative_change_light_window",
            "unblocked_massless_relative_error",
        }
        for field, value in data.items():
            if isinstance(value, str):
                assert value == saved[field], field
                continue
            absolute = 1.e-12 if field in roundoff_fields else 0.
            np.testing.assert_allclose(value, saved[field], rtol=1.e-10, atol=absolute, err_msg=field)
        print("3681: saved rates, weights, analytic limits and convergence checks agree")
    else:
        print(output, end="")
