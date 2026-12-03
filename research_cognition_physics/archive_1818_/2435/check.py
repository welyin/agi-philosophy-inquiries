"""Finite neutron and magnetic-work holdouts on a bipartite dimer graph."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(items):
    return [round(float(x), 10) for x in items]


def rectangular_work_bounds(fields, fractions, error=0):
    lower = np.maximum(0, np.asarray(fractions) - error)
    upper = np.minimum(1, np.asarray(fractions) + error)
    widths = np.diff(fields)
    return fields[-1] - widths @ upper[1:], fields[-1] - widths @ lower[:-1]


def independently_diagonalize_trimer():
    s = [np.array([[0, 1], [1, 0]]) / 2,
         np.array([[0, -1j], [1j, 0]]) / 2, np.diag([0.5, -0.5])]
    z = np.eye(2)
    h = sum(np.kron(np.kron(o, o), z) + np.kron(np.kron(o, z), o) for o in s)
    assert np.allclose(np.linalg.eigvalsh(h), [-1]*2 + [0]*2 + [0.5]*4)


def alternative_work_upper(j, w, kt):
    entropy_remainder = kt / 4 * math.log(4 + 4*math.exp(-j/kt) + 8*math.exp(-1.5*j/kt))
    return (3*j + 4*w)/8 + entropy_remainder


def band_splits(j, w, shift):
    # Difference of the two eigenfrequencies of the physical one-flip matrix.
    return [abs(j*(1-shift) + w*np.exp(1j*q) + j*shift*np.exp(2j*q))
            for q in (0, math.pi/2, math.pi)]


def compute():
    d = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    fields, f = d["fields_T"], d["nominal_fractions"]
    l, u = rectangular_work_bounds(fields, f)
    assert math.isclose(l, 3.4) and math.isclose(u, 3.745)
    j, w = d["SPINS_7T_fit_meV"]
    dj, dw = d["SPINS_7T_fit_widths_meV"]
    mu = d["mu_B_meV_per_T"]
    ms = d["comparison_g"][0]*mu/2
    kt = d["neutron_temperature_K"] * d["kB_meV_per_K"]
    independently_diagonalize_trimer()
    base, alt = (band_splits(j, w, a) for a in (0, 0.5))
    assert np.allclose(base[::2], alt[::2])
    assert math.isclose(base[1]**2, (base[0]**2 + base[2]**2)/2)
    assert math.isclose(alt[1]**2 - (alt[0]**2 + alt[2]**2)/2, -j*j)
    # Singlet product trial state for the original chain, trimer operator
    # lower bound for the rewired chain. Spectra are in meV per Cu.
    base_w_lower = (4*j+w)/8
    alt_w_upper = (3*j+4*w)/8
    thermal_upper = alternative_work_upper(j+dj, w+dw, kt)
    gap = ms*l - thermal_upper
    epsilon = gap / (ms*fields[-2])
    assert math.isclose(rectangular_work_bounds(fields, f, epsilon)[0]*ms, thermal_upper)
    # Even the conservative lower and upper midpoint band gaps do not overlap.
    mid_base_min = math.hypot(j-dj, w-dw)
    mid_alt_max = w+dw
    return {
        "round": 2435, "normalized_work_T_ideal_quantiles": rounded([l,u]),
        "g_and_work_meV_per_Cu": [[g, *rounded([g*mu*l/2, g*mu*u/2])] for g in d["comparison_g"]],
        "band_splittings_0_halfpi_pi_meV": {"nearest": rounded(base), "rewired": rounded(alt)},
        "midpoint_gap_between_model_intervals_meV": round(mid_base_min-mid_alt_max,10),
        "zero_T_work_nearest_lower": round(base_w_lower,10),
        "zero_T_work_rewired_upper": round(alt_w_upper,10),
        "certified_separation_zero_T_meV_per_Cu": round(base_w_lower-alt_w_upper,10),
        "rewired_224mK_central_work_upper": round(alternative_work_upper(j,w,kt),10),
        "rewired_224mK_work_upper_in_input_widths": round(thermal_upper,10),
        "conditional_energy_gap_at_g_2_33": round(gap,10),
        "minimum_g_at_exact_fraction_labels": round(2*thermal_upper/(mu*l),10),
        "maximum_uniform_fraction_error_at_g_2_33": round(epsilon,10),
        "previous_H_sample_center_min_g_for_overlap_with_nominal_work": round(2*.2465/(mu*u),10)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(compute(), indent=2, ensure_ascii=False)+"\n").encode()
    target = HERE / "results.json"
    if args.check or target.exists():
        assert target.read_bytes() == data
    else:
        target.write_bytes(data)
    print("2435 main", hashlib.sha256(data).hexdigest()[:12])
