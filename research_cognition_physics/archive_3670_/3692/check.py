"""Full transverse partition function and two independent displacement calibrations."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
F0 = P["f0_Hz"]
LAM = P["lambda"]
L = P["cells_per_axis"]
ELL = P["length_unit_m"]
H = P["Planck_Js"]
KB = P["Boltzmann_J_per_K"]
TC, TH = P["temperatures_K"]


def face_read(j, alpha, beta):
    v = 4 * math.sin(math.pi*j/L)**2
    response = alpha + beta*(v-1)
    x = P["symmetric_displacement_m"] / ELL
    fm, fp = [F0 * math.sqrt(2*v*(1+LAM*v*(1+sign*x*response)**2))
              for sign in (-1, 1)]
    eps = P["frequency_halfwidth_Hz"]
    scale = 8*x*F0**2*LAM*v**2
    lo = ((fp-eps)**2-(fm+eps)**2)/scale
    hi = ((fp+eps)**2-(fm-eps)**2)/scale
    assert lo <= response <= hi
    return [fm, fp], [lo, hi]


def modes(x, alpha, beta):
    freq, slope = [], []
    for m in itertools.product(range(L), repeat=3):
        if m == (0, 0, 0):
            continue
        d = 2*np.sin(math.pi*np.array(m)/L)
        i, j, k = d
        curl = np.array([[0, -k, j], [k, 0, -i], [-j, i, 0]])
        v = d*d
        r = alpha+beta*(v-1)
        tap = 1+x*r
        mag = 1+LAM*v*tap**2
        val, vec = np.linalg.eigh(curl.T @ np.diag(mag) @ curl)
        assert abs(val[0]) < 1e-12 and val[1] > 0.99
        poles = np.sqrt(val[1:])
        dmag_dx = 2*LAM*v*tap*r
        # For a degenerate pair only the sum is needed with equal Bose weights.
        slopes = ((curl @ vec[:, 1:])**2).T @ dmag_dx / (2*poles)
        freq.extend(F0*poles)
        slope.extend(F0*slopes)
    assert len(freq) == 2*(L**3-1)
    return np.array(freq), np.array(slope)


def bose(f, temperature):
    return 1/np.expm1(H*f/(KB*temperature))


def thermal_free_energy(f, temperature):
    return KB*temperature*np.sum(np.log(-np.expm1(-H*f/(KB*temperature))))


def observables(alpha, beta):
    f, df = modes(0, alpha, beta)
    dn = bose(f, TH)-bose(f, TC)
    heat = H*np.dot(f, dn)
    force_aN = -H*np.dot(df, dn)/ELL * 1e18
    free = thermal_free_energy(f, TH)-thermal_free_energy(f, TC)
    step = 1e-5
    thermal_diff = []
    for x in [-step, step]:
        shifted, _ = modes(x, alpha, beta)
        thermal_diff.append(thermal_free_energy(shifted, TH)-thermal_free_energy(shifted, TC))
    difference_force = -(thermal_diff[1]-thermal_diff[0])/(2*step*ELL) * 1e18
    assert abs(difference_force-force_aN) < 1e-5
    return heat, force_aN, free


def calculate():
    static = json.loads((HERE / P["parent_model"]).read_text(encoding="utf8"))
    assert LAM in static["lambda"]
    heat, coeff_a, free = observables(1, 0)
    _, coeff_b, _ = observables(0, 1)
    rows = []
    for a, b in P["candidate_alpha_beta"]:
        f1, r1 = face_read(1, a, b)
        f2, r2 = face_read(2, a, b)
        fit = [(coeff_a-coeff_b/2)*u+coeff_b/2*v for u,v in itertools.product(r1, r2)]
        q, held, w = observables(a, b)
        assert q == heat and w == free
        assert min(fit) <= held <= max(fit)
        eps_force = 1e18*P["force_difference_halfwidth_N"]
        rows.append({"alpha_beta": [a, b], "face1_minus_plus_MHz": np.array(f1).tolist(),
                     "face2_minus_plus_MHz": np.array(f2).tolist(), "alpha_interval": r1,
                     "alpha_plus_two_beta_interval": r2, "thermal_force_aN": held,
                     "calibrated_force_interval_aN": [min(fit), max(fit)],
                     "predicted_readout_interval_aN": [min(fit)-eps_force, max(fit)+eps_force]})
        for label in ("face1_minus_plus_MHz", "face2_minus_plus_MHz"):
            rows[-1][label] = [s/1e6 for s in rows[-1][label]]
    assert rows[0]["face1_minus_plus_MHz"] == rows[1]["face1_minus_plus_MHz"]
    assert rows[1]["predicted_readout_interval_aN"][1] < rows[0]["predicted_readout_interval_aN"][0]
    return {"mode_count": 2*(L**3-1), "Q_clamped_J": heat, "Ffree_hot_minus_cold_J": free,
            "force_per_alpha_aN": coeff_a, "force_per_beta_aN": coeff_b, "rows": rows}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        compare(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3692 transverse heat, two optical calibrations and clamped forces verified")
    else:
        print(json.dumps(result, indent=2))
