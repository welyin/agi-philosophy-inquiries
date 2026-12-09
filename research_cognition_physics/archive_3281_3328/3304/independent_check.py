"""Direct canonical-momentum, Maxwell-stress and polarization checks for 3304."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
D_COEFF = 4 / (81 * math.sqrt(30))


def half_line(order):
    nodes, weights = leggauss(order)
    u = (nodes + 1) / 2
    return u / (1 - u), weights / (2 * (1 - u) ** 2)


def radial_s(n, r):
    if n == 1:
        return 2 * np.exp(-r), -2 * np.exp(-r)
    scale = np.exp(-r / 2) / (2 * math.sqrt(2))
    return (2 - r) * scale, (r / 2 - 2) * scale


def momentum_radials(n, p):
    """Spherical Bessel transforms; i**(-l) for the d state is applied by caller."""
    norm = math.sqrt(2 / math.pi)
    a = 1 / n
    den = a**2 + p**2
    r2j0 = 2 * a / den**2
    if n == 1:
        s = 2 * r2j0
    else:
        r3j0 = (6 * a**2 - 2 * p**2) / den**3
        s = (2 * r2j0 - r3j0) / (2 * math.sqrt(2))
    a = 1 / 3
    d = D_COEFF * 48 * a * p**2 / (a**2 + p**2) ** 4
    return norm * s, norm * d


def calc_line(n, order):
    r, w = half_line(order)
    x, wx = leggauss(INPUT["direction_cosine_order"])
    y = math.sqrt(5) * (3 * x**2 - 1) / 2
    dy = 3 * math.sqrt(5) * x
    ang = np.dot(wx / 2, x**2 * y)
    derivative_ang = np.dot(wx / 2, x * (1 - x**2) * dy)
    rs, drs = radial_s(n, r)
    rd = D_COEFF * r**2 * np.exp(-r / 3)
    drd = D_COEFF * r * (2 - r / 3) * np.exp(-r / 3)
    pos_kin = np.dot(w, r**2 * drs * (ang * drd + derivative_ang * rd / r))
    s_p, d_p = momentum_radials(n, r)
    p_kin = -ang * np.dot(w, r**4 * s_p * d_p)
    for rf in (rs, rd, s_p, d_p):
        assert abs(np.dot(w, r**2 * rf**2) - 1) < 3e-9
    field = -ang * np.dot(w, r * rs * rd)
    qzz = ang * np.dot(w, r**4 * rs * rd)
    gap = (1 / n**2 - 1 / 9) / 2
    time_deriv = -gap**2 * qzz / 2
    assert abs(pos_kin - p_kin) < 2e-11
    assert abs(time_deriv - p_kin - field) < 2e-11
    return {
        "angular_gap": gap,
        "mass_quadrupole_zz": qzz,
        "kinetic_zz_momentum_representation": p_kin,
        "kinetic_zz_cartesian_gradient": pos_kin,
        "maxwell_zz_coulomb_cross_term": field,
        "conserved_zz_from_quadrupole": time_deriv,
        "field_over_total": field / time_deriv,
        "kinetic_over_total": p_kin / time_deriv,
    }


def sky(order, limit):
    x, weights = leggauss(order)
    shape = np.diag([-0.5, -0.5, 1.0])
    sums = np.zeros(2)
    for z, w in zip(limit * x, limit * weights):
        # Rotation symmetry of this aligned m=0 state makes azimuth arbitrary.
        s = math.sqrt(1 - z**2)
        n = np.array([s, 0, z])
        theta = np.array([z, 0, -s])
        phi = np.array([0., 1., 0.])
        photon = np.array([theta @ shape @ n, phi @ shape @ n])
        spin2 = np.array([theta @ shape @ theta - phi @ shape @ phi,
                          2 * theta @ shape @ phi]) / math.sqrt(2)
        sums += w * 2 * math.pi * np.array([spin2 @ spin2, photon @ photon])
    return sums


def calculate():
    assert INPUT["initial_nlm"] == [3, 2, 0]
    orders = INPUT["infinite_interval_orders"]
    lines = {}
    for n in INPUT["final_s_levels"]:
        low, high = [calc_line(n, order) for order in orders]
        assert max(abs(low[k] - high[k]) for k in low) < 5e-9
        lines[f"3d_to_{n}s"] = high
    first, second = lines.values()
    assert abs(first["field_over_total"] - 0.2) < 1e-10
    assert abs(second["field_over_total"] - 7 / 8) < 1e-10
    scale = 1 / first["kinetic_over_total"]
    wrong_rate = (scale * second["kinetic_over_total"]) ** 2
    assert abs(wrong_rate - 25 / 1024) < 1e-10
    order = INPUT["direction_cosine_order"]
    total = sky(order, 1.)
    shape_norm_sq = 1.5
    assert np.allclose(total / shape_norm_sq, [8 * math.pi / 5, 4 * math.pi / 5])
    beta = INPUT["equatorial_belt_abs_cosine_max"]
    band = sky(order, beta) / total
    assert abs(band[0] - 15 / 8 * (beta - 2 * beta**3 / 3 + beta**5 / 5)) < 1e-12
    assert abs(band[1] - 15 / 2 * (beta**3 / 3 - beta**5 / 5)) < 1e-12
    pairs = {}
    for name, (plus, minus) in INPUT["opposite_charge_pairs_in_electron_mass_units"].items():
        mass = plus * minus / (plus + minus)
        eff_charge = (minus / (plus + minus))**2 - (plus / (plus + minus))**2
        pairs[name] = {"reduced_mass": mass, "effective_E2_charge_over_e": eff_charge,
                       "G_rate_mass_factor": mass**3, "E2_rate_mass_charge_factor": eff_charge**2 * mass}
    ratio = pairs["equal_mass_example"]["G_rate_mass_factor"] / pairs["heavy_positive_mass_example"]["G_rate_mass_factor"]
    return {"lines": lines, "kinetic_coupling_first_line_calibration": scale,
            "wrong_second_tensor_rate_over_conserved_rate": wrong_rate,
            "both_polarizations_integrals_over_STF_norm_squared": {
                "spin_2": total[0] / shape_norm_sq, "electric_quadrupole": total[1] / shape_norm_sq},
            "equatorial_belt_fractions": {"spin_2": band[0], "electric_quadrupole": band[1]},
            "equal_charge_magnitude_pair_examples": pairs,
            "equal_mass_tensor_rate_over_heavy_positive_case": ratio}


def rounded(obj):
    if isinstance(obj, dict):
        return {key: rounded(val) for key, val in obj.items()}
    return float(f"{obj:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = rounded(calculate())
    output = HERE / "independent_results.json"
    if args.check:
        assert report == json.loads(output.read_text(encoding="utf-8")), "Stored result differs"
        print("3304 independent checks passed")
    else:
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
