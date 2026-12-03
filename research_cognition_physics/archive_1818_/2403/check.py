"""Return the same capsules, balance the stand and blind-test the signed multipole."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import pi, prod, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def tidy(x):
    return round(float(x), 12)


def source_geometry(m, energy_mass, stand_mass):
    total = 2 * m + energy_mass + stand_mass
    offset = energy_mass / total
    x = (1 - offset, -1 - offset, -offset)
    coeff = (m + energy_mass, m, stand_mass)
    moments = [sum(w * point ** n for w, point in zip(coeff, x)) for n in range(6)]
    return x, coeff, moments


def read_at(r, x, weights, moments):
    # Difference of 1/d at the two real outside clocks, divided by 2.
    direct = sum(w * (1 / (r - j) - 1 / (r + j)) / 2 for w, j in zip(weights, x))
    den = prod(r * r - j * j for j in x)
    fit = moments[3] * r * r + moments[5] - moments[3] * sum(j*j for j in x)
    assert direct * den == fit
    return direct, den


def ring_operator(t):
    ident, swap = np.eye(2), np.array([[0., 1.], [1., 0.]])
    h = np.zeros((6, 6))
    for before, after, gate in [(0, 1, ident), (1, 2, ident), (2, 0, swap)]:
        h[2*before:2*before+2, 2*after:2*after+2] = gate
        h[2*after:2*after+2, 2*before:2*before+2] = gate
    e, v = np.linalg.eigh(h)
    evolution = (v * np.exp(-1j*t*e)) @ v.T
    assert abs(evolution[2:, :2]).max() < 1e-13
    return evolution[:2, :2]


def scenarios():
    old = json.loads((HERE / CFG["mech_source_inputs"]).read_bytes())
    match = old["matched_address_2"]
    assert abs(old["return_exchange_Y"] + sqrt(3)/2) < 1e-10
    yvals = [-sqrt(3)/2, match["exchange_Y"], 0.]
    p = old["return_original_full_item_excitation"]
    assert p == match["original_full_item_excitation"] == .25
    ring = [ring_operator(2*pi*j/3) for j in (1,2)]
    rows = {}
    for name, y, accept in zip(("timed","receiver_2","read_before_analysis"), yvals, (1., match["address_probability"],1.)):
        rho = np.array([[p,-.5j*y],[.5j*y,1-p]])
        populations = [float((u @ rho @ u.conj().T)[0,0].real) for u in ring]
        factor = 2 * (populations[0]-populations[1])
        assert abs(factor-sqrt(3)*y) < 1e-13
        rows[name] = {
            "before_analysis_A": p, "A_after_T_and_2T": list(map(tidy,populations)),
            "signed_geometry_difference_over_full_A_calibration": tidy(factor),
            "yield_per_old_ring_ready": accept,
            "signed_geometry_difference_per_old_ring_ready_over_calibration": tidy(factor*accept),
        }
    return rows


def run():
    offset = F(CFG["restored_center_shift_over_a"])
    bare_pair = (1+2*offset**2)/3
    m = (bare_pair - offset)/2
    support = 1-bare_pair
    x, weights, mom = source_geometry(m, offset, support)
    assert mom[0] == 1 and mom[1] == mom[3] == 0
    assert mom[5] == -F(2,3)*offset*(1-offset**2)*(1-4*offset**2)
    rad = [F(j) for j in CFG["external_radii_over_a"]]
    signals = [read_at(r,x,weights,mom)[0] for r in rad]
    # Shift the support, retain the original two capsules and their gap. Recompute the common center.
    xn, wn, mn = source_geometry(m, offset, support/2)
    general = [read_at(r,xn,wn,mn) for r in rad]
    yv = [s*d for s,d in general]
    y0, y1, y2 = yv
    assert (y2-y1)/(rad[2]**2-rad[1]**2) == (y1-y0)/(rad[1]**2-rad[0]**2) == mn[3]
    rows = scenarios()
    tail = CFG["window_tail_fraction"]
    plateau = (1-tail)*CFG["plateau_model_error_over_calibration"] + tail*(1+CFG["maximum_transient_signal_over_calibration"])
    one_error = plateau+CFG["spacing_squared_times_drift_second_derivative_over_calibration"]/2
    smallest = min(abs(r["signed_geometry_difference_over_full_A_calibration"]) for key,r in rows.items() if key!="read_before_analysis")
    return {
        "round":2403, "quantum_preparations":rows,
        "dimensionless_shape_example": {
            "mass_capsule_dry":str(m), "excitation_mass":str(offset), "mass_middle_complete":str(support),
            "coordinates":list(map(str,x)), "M1":str(mom[1]), "M3":str(mom[3]), "M5_over_excitation":tidy(mom[5]/offset),
            "potential_difference_over_minus_2G_e_per_a":list(tidy(s/offset) for s in signals),
            "ratio_w4_over_w3":tidy(signals[1]/signals[0]), "ratio_w5_over_w3":tidy(signals[2]/signals[0]),
            "r2_linear_closure_slope_at_half_ballast":str(mn[3]), "exact_three_radius_closure":True
        },
        "finite_window": {
            "bound_one_four_dwell_contrast_over_calibration":tidy(one_error),
            "bound_T_minus_2T_over_calibration":tidy(2*one_error),
            "smaller_signed_signal_absolute_lower_limit_over_true_calibration":tidy(smallest-2*one_error)
        }
    }


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(run(),allow_nan=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("2403 frozen results mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2403",hashlib.sha256(data).hexdigest()[:12])
