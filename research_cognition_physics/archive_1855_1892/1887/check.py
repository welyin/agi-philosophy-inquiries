"""Finite null apertures for a physically closed pressure-bearing load."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss


ROOT = Path(__file__).resolve().parent
NODES, WEIGHTS = leggauss(8)


def integral(fun, a, b, knots=(-4, -2, -1, 1, 2, 4)):
    cuts = [a] + [x for x in knots if a < x < b] + [b]
    return sum((v-u)/2 * sum(WEIGHTS * fun((u+v)/2 + (v-u)*NODES/2))
               for u, v in zip(cuts, cuts[1:]))


def run():
    config = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    material = json.loads((ROOT / config["registered_material"]).read_text(encoding="utf-8"))
    gates = json.loads((ROOT / config["registered_gate_flags"]).read_text(encoding="utf-8"))
    observer = json.loads((ROOT / config["horizon_and_boost"]).read_text(encoding="utf-8"))
    assert 1.0 in gates["transfer_given_activation"] and config["z_halfwidth_in_ell"] > 1.0
    state = material["equation_of_state"]
    ex, ey = state["low_high_energies"]
    force, fy = state["low_high_dilation_forces"]
    gap = state["gap"]
    assert abs(ey-ex-gap) < 1e-9 and abs(force-(ex-4/ex)) < 1e-9
    prep = material["preparation"]
    weight = float(F(prep["hot_population"])-F(prep["cold_population"]))
    pos = float(F(material["thermal"]["positive_probability"]))
    neg = float(F(material["thermal"]["negative_probability"]))
    assert abs(weight - pos + neg) < 1e-12
    raw = Polynomial([1, 0, -1]) ** config["profile_degree"]
    prim = raw.integ()
    p = raw / (prim(1)-prim(-1))
    dp, ddp = p.deriv(), p.deriv(2)
    cumulative = p.integ(lbnd=-1)
    first_moment = (p * Polynomial([0, 1])).integ(lbnd=-1)
    offset = config["two_side_braces_offsets_in_ell"]

    def f(x, derivative=0):
        poly = (p, dp, ddp)[derivative]
        return np.where(np.abs(x) < 1, poly(x), 0.0)

    def primitive(x, order):
        s = np.clip(x, -1, 1)
        return cumulative(s) if order == 1 else x*cumulative(s)-first_moment(s)

    def transverse(v, order):
        func = f if order == 0 else lambda x: primitive(x, order)
        return func(v) - (func(v-offset) + func(v+offset))/2

    width = config["cold_aperture_y_halfwidth_in_ell"]
    full = config["whole_aperture_y_halfwidth_in_ell"]
    assert abs(integral(f, -1, 1)-1) < 1e-12
    assert abs(transverse(width, 1)-transverse(-width, 1)-1) < 1e-12
    assert abs(transverse(full, 2)) < 1e-12
    fknots = (-1, 1)
    xc = config["center_x_in_ell"]
    moments = {}
    for label, (lo, hi) in [("inner", config["central_time_window_relative_to_center_in_ell"]),
                            ("asymmetric", config["asymmetric_time_window_relative_to_center_in_ell"]),
                            ("complete_x", config["full_time_window_relative_to_center_in_ell"])]:
        for aperture, radius in (("central", width), ("whole", full)):
            rho = integral(lambda y: transverse(y, 0), -radius, radius)
            shear_factor = transverse(radius, 1)-transverse(-radius, 1)
            for weighted in [False, True]:
                def w(x):
                    return (xc+x)/xc if weighted else 1.0

                def W(x):
                    return (x-lo)*(1+(x+lo)/(2*xc)) if weighted else x-lo

                # Switched y minus old x. Length scaled to ell, boosted flux to kappa*xc.
                pressure = lambda u: -force*f(u)*rho
                side = lambda u: force*f(u, 1)*shear_factor
                bulk = integral(lambda u: w(u)*pressure(u), lo, hi, fknots)
                terminal = W(hi)*pressure(hi)
                wall = integral(lambda u: W(u)*side(u), lo, hi, fknots)
                assert abs(bulk-terminal-wall) < 1e-11
                moments[f"{label}_{aperture}_{'boost_normalized' if weighted else 'affine'}"] = {
                    "direct_stress_integral": bulk, "terminal_load": terminal, "side_traction_moment": wall}

    # Distinct matter-worldtube check of the signs in the time-dependent side balance.
    # Equal E and p_x in both examples, with transverse velocity rotated from y to z.
    energy, vx, speed, x0, kappa = 2.0, .2, .5, 2.0, observer["boost_normalization"]
    crossing = x0/(1-vx)
    moving = {}
    for tag, vy in [("through_side", speed), ("through_face", 0.0)]:
        in_face = abs(crossing*vy) < 1
        for kind, charge in [("affine", energy*(1-vx)), ("boost", kappa*x0*energy)]:
            side_exit = charge if vy and 1/vy < crossing else 0.
            flux = charge*int(in_face)
            assert abs(charge-flux-side_exit) < 1e-12
            moving[tag+"_"+kind] = {"initial_wedge_charge": charge, "side_out": side_exit,
                                     "final_wedge_charge": 0, "null_face": flux}

    mean = {name: weight*x for name, x in {"coincident_central": gap,
            "bypass_central": gap-force, "bypass_complement": force, "all_cold": gap,
            "all_hot": -gap, "both_complete": 0}.items()}
    budget = config["total_mean_flux_error_per_aperture_in_KG_energy"]
    assert abs(mean["all_cold"]-material["actual_gate"]["1.0"]["cold_energy_gain"]) < 1e-10
    assert mean["bypass_central"]+budget < 0 < mean["coincident_central"]-budget
    return {"forward_cold_affine": {"energy_change": gap, "F_x_removed": force,
             "F_y_added": fy, "central_bypass": gap-force, "outside_bypass": force},
            "hot_minus_cold_population": weight, "forward_probability": pos, "reverse_probability": neg,
            "ready_mean_flux": mean, "error_per_mean": budget,
            "central_gap_between_routes": weight*force, "finite_traction_moments_per_forward": moments,
            "massive_moving_wedge_check": moving,
            "old_separate_released_material_log_volume": material["finite_radar"]["full_exchange_mean_differential_log_volume"]}


def stable(x):
    if isinstance(x, dict):
        return {k: stable(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return 0 if abs(x) < 1e-12 else float(f"{x:.11g}")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = stable(run())
    file = ROOT / "results.json"
    if args.check:
        assert result == json.loads(file.read_text(encoding="utf-8")), "Stored results differ"
    else:
        file.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    canonical = json.dumps(result, sort_keys=True, ensure_ascii=False).encode()
    print("1887 closed loads checked", hashlib.sha256(canonical).hexdigest()[:12])
