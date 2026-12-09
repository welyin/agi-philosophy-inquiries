"""Phase-matched squared Zeeman slopes and two statically isospectral spin drives."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rot(t):
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def values(p, oblique, theta_deg, r, cfg):
    theta = math.radians(theta_deg)
    sine = math.sin(theta)
    d = oblique ** 2 - p ** 2
    delta = d / sine ** 2
    transverse = math.sqrt(p ** 2 + delta)
    phi = math.asin(r * math.tan(theta)) / 2
    s = r ** 2 / (2 * math.cos(theta)**2 * (1 + math.sqrt(1 - (r * math.tan(theta))**2)))
    g_shifted = math.sqrt(p**2 + s * d)
    metric = np.diag([p, transverse])
    b = np.array([math.cos(theta), math.sin(theta)])

    def at(angle, bend):
        return np.linalg.norm(metric @ rot(bend) @ [math.cos(angle), math.sin(angle)])**2

    odd = (at(theta, phi) - at(theta, -phi)) / 2
    axial = at(0, phi) - at(0, 0)
    assert math.isclose(odd, d*r, rel_tol=1e-12)
    assert math.isclose(axial, d*s, rel_tol=1e-12)
    assert math.isclose(axial*(delta - axial), (odd/math.sin(2*theta))**2, rel_tol=1e-12)

    def apparatus(bend):
        g1 = metric @ rot(bend)
        direction = math.atan2(transverse * math.sin(bend), p * math.cos(bend))
        return g1, rot(-direction) @ g1

    for bend in (0, phi, -phi, 0.2):
        g1, g2 = apparatus(bend)
        assert np.allclose(g1.T @ g1, g2.T @ g2)
        assert abs((g2 @ [1., 0.])[1]) < 1e-13
        assert np.allclose(np.linalg.norm(g1 @ b), np.linalg.norm(g2 @ b))
    step = 1e-7
    pos, neg = apparatus(step), apparatus(-step)
    slopes = [(pa[1, 0] - na[1, 0]) / (2 * step) for pa, na in zip(pos, neg)]
    assert np.allclose(slopes, [transverse, 0.])
    return {
        "g_perp_conditionally_inferred": transverse,
        "bend_rad_conditionally_inferred": phi,
        "independent_axial_splitting_shift_MHz": ((g_shifted - p) * cfg["muB_over_h_GHz_T"] *
                                                 cfg["axis_test_field_T"] * 1000),
        "predicted_change_in_axis_squared_g": axial,
        "dimensionless_Rabi_over_Larmor_per_peak_radian_design_1": transverse / (2 * p),
        "Rabi_MHz_weak_dither_design_1": (cfg["mechanical_reference_MHz_approx"] *
                                          cfg["separate_weak_dither_peak_angle_rad"] * transverse / (2 * p)),
        "Rabi_MHz_weak_dither_design_2_mechanics_only": 0.,
    }


def calculate(cfg):
    pars = [cfg["g_axis"], cfg["g_X"], [cfg["theta_deg"], cfg["theta_design_halfwidth_deg_not_reported_as_measurement"]],
            cfg["design_oblique_odd_squared_g_over_static_difference"]]
    nominal = values(*(p[0] for p in pars), cfg)
    # The axial squared shift coefficient rises with |r| and theta; for absolute MHz
    # change the difference sqrt((1-s)p²+s*b²)-p decreases with p and rises with b.
    rows = [values(*q, cfg) for q in itertools.product(*[[v-e, v+e] for v,e in pars])]
    ranges = {k: [min(z[k] for z in rows), max(z[k] for z in rows)] for k in nominal}
    return {"nominal":nominal, "registered_sensitivity_box":ranges,
            "two_design_Rabi_windows_gap_MHz":ranges["Rabi_MHz_weak_dither_design_1"][0] -
                       2*cfg["Rabi_readout_design_abs_halfwidth_MHz"]}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a,list):
        assert len(a) == len(b)
        for v,w in zip(a,b):
            compare(v,w)
    else:
        assert math.isclose(a,b,abs_tol=1e-12,rel_tol=3e-12), (a,b)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8")))
    path=HERE / "independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3778 oblique/axial finite holdout and isospectral spin drives verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
