"""Franck–Condon recoil following a CPB flip, with independent bare-line charge noise."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def hermite_family(points, highest):
    """H_n(x)/sqrt(2^n n!), for integration against a Gaussian."""
    polynomials = np.empty((highest + 1, len(points)))
    polynomials[0] = 1.0
    polynomials[1] = math.sqrt(2) * points
    for n in range(1, highest):
        polynomials[n + 1] = (math.sqrt(2 / (n + 1)) * points * polynomials[n]
                              - math.sqrt(n / (n + 1)) * polynomials[n - 1])
    return polynomials


def overlap_probabilities(inp, gate_width, order_x, order_gate):
    f = inp["mechanical_MHz"]
    spring_split = inp["stark_MHz"] / f
    nmax = inp["last_outgoing_n"]
    nodes, weights = np.polynomial.hermite.hermgauss(order_x)
    offsets, mix = np.polynomial.hermite.hermgauss(order_gate)
    if not gate_width:
        offsets, mix = np.array([0.]), np.array([math.sqrt(math.pi)])
    out = np.zeros((nmax + 1, nmax + 1))
    for z, wz in zip(offsets, mix):
        bias = 8 * inp["Ec_MHz"] * math.sqrt(2) * gate_width * z
        gap = math.hypot(inp["EJ_MHz"], bias)
        gz = inp["gm_MHz"] * bias / gap
        # From the second derivative of sqrt(EJ^2 + bias^2).
        t = spring_split * (inp["EJ_MHz"] / gap) ** 3
        lg, le = math.sqrt(1 - t), math.sqrt(1 + t)
        cg, ce = math.sqrt(2) * gz / (f * (1 - t)), -math.sqrt(2) * gz / (f * (1 + t))
        scale = (lg + le) / 2
        q = (lg * cg + le * ce) / (lg + le) + nodes / math.sqrt(scale)
        prefactor = ((lg * le) ** .25 / math.sqrt(math.pi * scale)
                     * math.exp(-lg * le * (cg - ce) ** 2 / (2 * (lg + le))))
        initial = hermite_family(math.sqrt(lg) * (q - cg), nmax)
        final = hermite_family(math.sqrt(le) * (q - ce), nmax)
        matrix = prefactor * (final * weights) @ initial.T
        out += (wz / math.sqrt(math.pi)) * matrix**2
    return out


def characterize(p, n):
    levels = np.arange(p.shape[0])
    weights = p[:, n]
    return {"central": float(weights[n]), "odd": float(weights[(levels - n) % 2 == 1].sum()),
            "pair_minus": float(weights[n - 2]), "pair_plus": float(weights[n + 2]),
            "closure": float(weights.sum())}


def calculate(inp):
    out = {}
    for label, width in [("centered", 0), ("bare_line_charge_noise", inp["sigma_gate_pairs"])]:
        p = overlap_probabilities(inp, width, inp["position_orders"][-1], inp["noise_orders"][-1])
        p_low = overlap_probabilities(inp, width, inp["position_orders"][0], inp["noise_orders"][0])
        states = {str(n): characterize(p, n) for n in inp["fock"]}
        num_levels = np.arange(p.shape[0])
        n = 43
        spread = inp["ensemble_widths"][-1]
        ensemble = np.exp(-.5 * ((num_levels - n) / spread)**2)
        ensemble /= ensemble.sum()
        width_central = float(np.dot(ensemble, np.diag(p)))
        central = states["43"]["central"]
        out[label] = {
            "initial_ground_sector_by_n": states,
            "illustrative_ensemble_central": width_central,
            "integrator_comparison_max_abs_n40_to_46": float(
                np.max(np.abs(p[:, 40:47] - p_low[:, 40:47]))),
            "excited_sector_to_all_closure_at_n43": float(p[n, :].sum()),
            "decay_central_by_bath_relative_weight": {
                str(w): float(central / (central + w * (p[n, :].sum() - central)))
                for w in inp["bath_sideband_relative"]},
            "conditional_bath_multiplier_for_quoted_central":
                central * (1 - inp["reported_central_area"]) / ((1 - central) * inp["reported_central_area"]),
        }
        assert all(abs(v["closure"] - 1) < 1e-9 for v in states.values())
        assert out[label]["integrator_comparison_max_abs_n40_to_46"] < 1e-7
    f = inp["mechanical_MHz"]
    t = inp["stark_MHz"] / f
    out["centered_spacing_MHz"] = {
        "excited_ladder": f * math.sqrt(1+t), "ground_ladder": f * math.sqrt(1-t),
        "absorption_pair": 2 * f * math.sqrt(1+t), "emission_pair": 2 * f * math.sqrt(1-t),
        "adjacent_n_carrier": f * (math.sqrt(1+t) - math.sqrt(1-t)),
        "sample_width_from_fano_MHz": inp["stark_MHz"] * math.sqrt(43*inp["approx_Fano"])}
    assert out["centered"]["initial_ground_sector_by_n"]["43"]["odd"] < 1e-16
    return out


def same(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    return math.isclose(x, y, rel_tol=3e-8, abs_tol=2e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf-8-sig")))
    dest = ROOT / "independent_results.json"
    if args.check:
        assert same(result, json.loads(dest.read_text(encoding="utf-8-sig")))
        print("PASS 3756 independent recoil, parity, bare-noise and bath checks")
    else:
        dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")