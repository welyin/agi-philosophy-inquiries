"""Joint logical record and thermal mechanical pointer; model audit only."""
import argparse
import cmath
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np


ROOT = Path(__file__).resolve().parent


def solve(reg):
    hb = reg["h_J_s"] / (2 * math.pi)
    w = 2 * math.pi * reg["clamp_frequency_Hz"]
    m = reg["clamp_mass_kg"]
    force = reg["force_aN"] * 1e-18
    k = w / reg["clamp_Q"]
    z = k / 2 - 1j * w
    therm = 1 / math.tanh(hb * w / (2 * reg["kB_J_K"] * reg["temperature_K"]))
    x0 = math.sqrt(hb / (2 * m * w))
    g = force * x0 / hb
    normal = NormalDist()
    ztail = normal.inv_cdf(1 - reg["signed_quadrature_tail"])
    xx = np.array([[0., 1.], [1., 0.]])
    x_a = np.kron(np.eye(2), np.kron(xx, np.eye(2)))
    XXX = np.kron(xx, np.kron(xx, xx))
    target = np.zeros(8)
    target[[0, 7]] = 1 / math.sqrt(2)
    rho = np.outer(target, target)
    # An extra neutral perfectly distinguishing record of X_A.
    spoiled = (rho + x_a @ rho @ x_a) / 2
    detail = {}
    for ns in reg["times_ns"]:
        t = ns * 1e-9
        ptr = abs(g * (1 - cmath.exp(-z * t)) / z)
        signal = 2 * ptr / math.sqrt(therm)
        corr_integral = ((cmath.exp(-z * t) - 1 + z * t) / z ** 2).real
        vis = math.exp(-4 * g ** 2 * therm * corr_integral)
        # Independent Simpson quadrature of integral_0^t (t-s) C(s) ds.
        offs = np.linspace(0, t, 2001)
        vals = (t - offs) * np.exp(-k * offs / 2) * np.cos(w * offs)
        cross = t / 6000 * (vals[0] + vals[-1] + 4 * vals[1:-1:2].sum() + 2 * vals[2:-1:2].sum())
        assert math.isclose(vis, math.exp(-4 * g ** 2 * therm * cross), abs_tol=1e-12)
        post = (1 + vis) / 2 * rho + (1 - vis) / 2 * x_a @ rho @ x_a
        assert math.isclose(float(np.trace(XXX @ post)), 1, abs_tol=1e-12)
        detail[str(ns)] = {
            "mean_over_thermal_quadrature_sd_each_branch": float(format(signal, ".11g")),
            "single_quadrature_optimal_sign_accuracy": normal.cdf(signal),
            "ideal_signed_gaussian_records_per_arm_sign_vs_opposite_conditional_on_target": math.ceil((ztail / signal) ** 2),
            "magnitude_of_remaining_offdiag_in_X_basis": vis,
            "ghz_fidelity_before_local_terminal_readouts": float(np.vdot(target, post @ target)),
        }
    p = reg["single_shot_discrimination_example"]
    f0 = reg["joint_partner_fidelity_target"]
    return {
        "zpf_m": x0, "thermal_quadrature_variance_over_ground": therm,
        "g_rad_per_second": g,
        "ghz_fidelity_ceiling_for_requested_discrimination": (1 + 2 * math.sqrt(p * (1 - p))) / 2,
        "discrimination_ceiling_for_requested_fidelity": 0.5 * (1 + math.sqrt(1 - (2 * f0 - 1) ** 2)),
        "extra_neutral_marker_fidelity": float(np.vdot(target, spoiled @ target)),
        "extra_neutral_marker_XXX": float(np.trace(XXX @ spoiled)),
        "duration_ns": detail,
    }


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, int):
        assert a == b
    else:
        assert math.isclose(a, b, rel_tol=3e-12, abs_tol=2e-14), (a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = solve(json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf8")))
    path = ROOT / "independent_results.json"
    if args.check:
        compare(result, json.loads(path.read_text(encoding="utf8")))
        print("3776 same-shot thermal pointer, GHZ disturbance, quadrature exposure verified")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
