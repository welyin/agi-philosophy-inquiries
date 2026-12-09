"""Dressed-charge and root-density checks on a second spin-chain material."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def solve_material(h_over_j, order):
    """XXX rapidity sea in J S_i.S_{i+1} units, sat field h/J=2."""
    nodes, weights = np.polynomial.legendre.leggauss(order)

    def at(cutoff):
        x = cutoff * nodes
        quadrature = cutoff * weights
        kernel = lambda dx: 1.0 / (math.pi * (1.0 + dx**2))
        bare_density = lambda u: 1.0 / (2.0 * math.pi * (u**2 + 0.25))
        system = np.eye(order) + kernel(x[:, None] - x[None, :]) * quadrature
        charge, density = np.linalg.solve(
            system, np.stack((np.ones_like(x), bare_density(x)), axis=1)
        ).T
        edge = kernel(cutoff - x) * quadrature
        charge_edge = 1 - edge @ charge
        density_edge = bare_density(cutoff) - edge @ density
        edge_energy = h_over_j * charge_edge - math.pi * density_edge
        return edge_energy, charge_edge, 0.5 - quadrature @ density

    lo, hi = 0.0, 3.0
    assert at(lo)[0] < 0 < at(hi)[0]
    for _ in range(48):
        mid = (lo + hi) / 2
        if at(mid)[0] > 0:
            hi = mid
        else:
            lo = mid
    _, dressed, magnetization = at((lo + hi) / 2)
    xi = 1.0 / (8 * dressed**2 - 1)
    return {
        "rapidity_edge": (lo + hi) / 2,
        "Z": dressed,
        "beta2_over_2pi": 1 / (2 * dressed**2),
        "xi": xi,
        "spin_magnetization": magnetization,
        "soliton_q_over_pi_upper": 1 + 2 * magnetization,
        "bound_mass_ratios": [
            2 * math.sin(n * math.pi * xi / 2) for n in range(1, math.ceil(1 / xi))
        ],
    }


def calculate():
    # Dender et al., Phys. Rev. Lett. 79, 1750, 7 T along b.
    copper = solve_material(0.52, 48)
    coarse = solve_material(0.52, 32)
    assert abs(coarse["Z"] - copper["Z"]) < 1e-12
    assert abs(coarse["soliton_q_over_pi_upper"] - copper["soliton_q_over_pi_upper"]) < 1e-12
    copper["breather_meV_from_022_soliton"] = [
        0.22 * ratio for ratio in copper["bound_mass_ratios"]
    ]
    first = copper["breather_meV_from_022_soliton"][0]
    copper["first_breather_meV_minus_reported_017"] = first - 0.17
    copper["q_over_pi_minus_reported_112"] = copper["soliton_q_over_pi_upper"] - 1.12
    copper["two_equal_peak_halfwidths_meV_to_admit_M1_equals_Ms"] = (0.22 - 0.17) / 2

    # Umegaki et al., 10 T perpendicular to (110), g and J fixed independently
    # of the two neutron peak energies. Qc=1 at q=pi in the authors' indexing.
    fluoride = solve_material(2.32 * 0.057883818 * 10 / 8.87, 48)
    ratio = fluoride["bound_mass_ratios"][0]
    fluoride["first_breather_meV_from_069_soliton"] = 0.69 * ratio
    fluoride["reported_M1_minus_prediction_meV"] = 0.82 - 0.69 * ratio
    fluoride["equal_peak_halfwidth_admission_meV_at_fixed_ratio"] = (
        0.82 - 0.69 * ratio
    ) / (1 + ratio)
    fluoride["lower_upper_Qc"] = [1 - 2 * fluoride["spin_magnetization"],
                                  1 + 2 * fluoride["spin_magnetization"]]

    # Kenzelmann et al., Phys. Rev. Lett. 93, 017204, 11 T along c.
    observed, theory, obs_width, th_width = 0.23, 0.026, 0.07, 0.007
    cdc = {
        "reported_b_polarized_intensity": [observed, obs_width],
        "reported_single_breather_prediction": [theory, th_width],
        "central_missing_intensity": observed - theory,
        "central_fraction_explained": theory / observed,
        "two_box_min_gap": observed - 2 * obs_width - (theory + 2 * th_width),
        "box_width_multiple_for_contact": (observed - theory) / (obs_width + th_width),
        "first_moment_zero_field_calc_J": 0.25 - math.log(2),
        "11T_discrete_fraction_of_reference_first_moment": 0.25 / 0.34,
    }
    assert abs(copper["q_over_pi_minus_reported_112"]) < 0.02
    assert abs(copper["first_breather_meV_minus_reported_017"]) < 0.01
    assert cdc["two_box_min_gap"] > 0
    return {"copper_benzoate": copper, "KCuGaF6": fluoride, "CDC": cdc}


def main():
    flags = argparse.ArgumentParser()
    group = flags.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = flags.parse_args()
    # Rounded serialization keeps the check portable across CPU linear algebra backends.
    def normalized(obj):
        if isinstance(obj, dict):
            return {key: normalized(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [normalized(value) for value in obj]
        return round(float(obj), 10)

    result = normalized(calculate())
    target = HERE / "independent_results.json"
    if args.write:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert result == json.loads(target.read_text(encoding="utf-8"))
        print("3021 independent: rapidity, masked mass/position and intensity checks passed")


if __name__ == "__main__":
    main()
