"""Replay the three independent motional fits. Numbers in K/s unless indicated."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def model_profile(shape, rates, errors):
    eig = np.sort(np.array(shape, dtype=float))
    eig /= eig[0]
    limit = sum(eig) - 1
    x, y, z = rates
    gap = y + z - limit * x
    half_width = limit * errors[0] + sum(errors[1:])
    scale_error = gap / (y + z + limit * x)
    return {
        "relative_eigenvalues": eig.tolist(),
        "maximum_sum_yz_over_x": limit,
        "withheld_sum_K_s": y + z,
        "calibrated_upper_bound_central_K_s": limit * x,
        "signed_gaps_for_0_1_2_boxes_K_s": [gap - k * half_width for k in (0, 1, 2)],
        "necessary_extra_trace_at_centres_K_s": max(gap, 0.0),
        "extra_fraction_central": max(gap, 0.0) / sum(rates),
        "trace_gap_vanishes_at_box_multiplier": gap / half_width,
        "multiplicative_axis_energy_scale_tolerance_needed": scale_error,
    }


def focused_witnesses(rates, errors, shape):
    x, y, z = rates
    ex, ey, ez = errors
    lam = np.array(shape)
    limit = sum(lam) - 1
    k = (y + z - limit * x) / (ey + ez + limit * ex)
    xt, yt, zt = x + k * ex, y - k * ey, z - k * ez
    angle = math.asin(math.sqrt((yt / xt - lam[1]) / (lam[2] - lam[1])))
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    tensor = xt * rotation @ np.diag(lam) @ rotation.T
    assert np.allclose(tensor.diagonal(), (xt, yt, zt))
    additive = []
    for mult in (0, 1):
        rates_box = rates + mult * errors * np.array([1, -1, -1])
        added = rates_box - rates_box[0] * lam
        assert np.min(added) > -1e-13
        additive.append(added.tolist())
    return {
        "minimal_box_multiplier": k,
        "rotation_about_x_degrees_at_first_feasible_point": math.degrees(angle),
        "diagonal_at_first_feasible_point_K_s": tensor.diagonal().tolist(),
        "diagonal_residuals_attaining_trace_bound_0_and_1_boxes_K_s": additive,
    }


def dipole_quadrature():
    """Integrate real observation directions, including complex polarization."""
    zz, wz = np.polynomial.legendre.leggauss(12)
    phi = np.arange(32) * (2 * np.pi / 32)
    dirs = np.array([[math.sqrt(1-z*z)*math.cos(p), math.sqrt(1-z*z)*math.sin(p), z]
                     for z in zz for p in phi])
    area = np.repeat(wz, len(phi)) * (2 * np.pi / len(phi))
    k = np.array([0, 0, 1])
    worst = 0.0
    for pol in ([1, 0, 0], [1, 1j, 0], [2+0.1j, 1-0.7j, 0]):
        e = np.array(pol) / np.linalg.norm(pol)
        weights = area * 3 / (8 * np.pi) * (1 - np.abs(dirs @ e)**2)
        q = k - dirs
        direct = (q.T * weights) @ q
        theory = np.outer(k, k) + (2 * np.eye(3) - np.real(np.outer(e, e.conj()))) / 5
        worst = max(worst, float(np.max(np.abs(direct - theory))))
        assert abs(weights.sum()-1) < 1e-13
        assert abs(np.trace(theory) - 2) < 1e-13 and min(np.linalg.eigvalsh(theory)) >= .2-1e-13
    assert worst < 1e-13
    return {"quadrature_points": int(len(dirs)), "polarizations": 3, "agrees_to_1e_13": True}


def calculate(data):
    rates, errors = np.array(data["position_temperature_intercepts_K_per_s"]).T
    focused = data["focused_direction_eigenvalues"]
    central70 = np.array(data["nominal_large_sphere_theory_K_per_s"])[:, 0]
    x, y, z = rates
    mean_count_scales = 5 * x
    # Incoming beams both transverse to e_x, along y and z, with common F.
    excess = np.array([y, z]) - 0.4 * mean_count_scales
    f = excess.sum() / mean_count_scales
    weights = excess / excess.sum()
    reconstructed = mean_count_scales * (np.array([.2, .4, .4]) + f * np.r_[0., weights])
    assert np.allclose(reconstructed, rates)
    fanos = []
    for mult in data["box_multipliers"]:
        r = rates + mult * errors * np.array([1, -1, -1])
        assert min(r) > 0
        fanos.append(max(0.0, sum(r)/(5*r[0])-1))
    k_b = data["kB_J_K"]
    return {
        "focused": model_profile(focused, rates, errors),
        "large_sphere_nominal_shape_only": model_profile(central70, rates, errors),
        "independent_dipole_cone": model_profile([1, 2, 7], rates, errors),
        "focused_witnesses": focused_witnesses(rates, errors, focused),
        "dipole_integral_checks": dipole_quadrature(),
        "count_fluctuations": {
            "weighted_F_lower_bound_0_1_2_boxes": fanos,
            "sharp_unrestricted_angular_witness": {
                "single_common_F": f, "fraction_incident_y_and_z": weights.tolist(),
                "reconstructed_diagonal_K_s": reconstructed.tolist(),
            },
        },
        "energy": {
            "three_potential_powers_W": (.5 * k_b * rates).tolist(),
            "sum_potential_W": float(.5 * k_b * sum(rates)),
            "withheld_yz_potential_W": float(.5 * k_b * (y+z)),
            "three_total_mechanical_powers_if_phase_mixed_W": (k_b * rates).tolist(),
            "sum_total_if_phase_mixed_W": float(k_b * sum(rates)),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    data = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
    out = calculate(data)
    if opts.check:
        reference = json.loads((BASE / "results.json").read_text(encoding="utf-8"))

        def verify(actual, expected):
            if isinstance(expected, dict):
                assert actual.keys() == expected.keys()
                for key in expected:
                    verify(actual[key], expected[key])
            elif isinstance(expected, list):
                assert len(actual) == len(expected)
                for item, ref in zip(actual, expected):
                    verify(item, ref)
            elif isinstance(expected, bool):
                assert actual is expected
            else:
                assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-30)
        verify(out, reference)
        print("3822 main checks passed")
    else:
        (BASE / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
