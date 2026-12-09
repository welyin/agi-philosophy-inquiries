"""Invert two field features; forecast flux-normalized exchange in a zero-field s wave."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
A0 = 5.29177210544e-11
M = 172.9382151 * 1.66053906892e-27
DISP = H / ((2*math.pi)**2 * M * A0**2)  # E/h in Hz, k in inverse Bohr radii
GAMMA = 5 * 110.72  # threshold frequency separation per gauss
LENGTHS = (1894.0, 219.7)


def invert(pole, zero, gamma=GAMMA):
    x = math.sqrt(zero / pole)
    r = (math.sqrt(x) + math.sqrt(x-1))**2
    maximum = 1 - 1/x
    return [r, maximum, gamma*math.sqrt(pole*zero)]


def zero_field_readout(hz, lengths, ranges=(0.0, 0.0)):
    k = math.sqrt(hz / DISP)
    channels = []
    for a, eff in zip(lengths, ranges):
        kcot = -1/a + eff*k*k/2
        channels.append((kcot+1j*k)/(kcot-1j*k))
    stay = (channels[0]+channels[1])/2
    convert = (channels[0]-channels[1])/2
    assert abs(abs(stay)**2 + abs(convert)**2 - 1) < 2e-14
    return [abs(convert)**2, 2*(stay.conjugate()*convert).imag]


def extrema(values):
    return [min(values), max(values)]


def compute():
    r, prob, optimum = invert(55, 417)
    # Covariances of feature fits not published; use only a simultaneous box.
    boxes = [invert(p, z, g) for p, z, g in itertools.product((47,63),(410,424),
                                                              (5*110.21,5*111.23))]
    inferred_scale = math.sqrt(DISP / optimum)
    inferred_lengths = (inferred_scale*math.sqrt(r), inferred_scale/math.sqrt(r))
    check, y = zero_field_readout(optimum, inferred_lengths)
    assert abs(prob-check) < 1e-12
    assert np.allclose(zero_field_readout(optimum, inferred_lengths[::-1]), (check, -y))
    clock_optimum = DISP / math.prod(LENGTHS)
    clock_ratio = max(LENGTHS) / min(LENGTHS)
    clock_prob = ((clock_ratio-1)/(clock_ratio+1))**2
    assert abs(zero_field_readout(clock_optimum, LENGTHS)[0]-clock_prob)<1e-12
    rows = {}
    for hz in (10000, 20000, clock_optimum, optimum):
        rows[f"{hz:.2f}"] = {
            "thermal_feature_inversion_zero_range_P_and_Y": zero_field_readout(hz, inferred_lengths),
            "clock_zero_range_P_and_Y": zero_field_readout(hz, LENGTHS),
            "clock_leading_range_P_and_Y": zero_field_readout(hz, LENGTHS, (216,126)),
        }
    # k-space scanning independently checks the zero-range maximum.
    probe = [zero_field_readout(x*clock_optimum,LENGTHS)[0]
             for x in np.logspace(-1,1,201)]
    assert int(np.argmax(probe)) == 100
    return {
        "measured_bulk_thermal_feature_fields_G": [[55,8],[417,7]],
        "contact_inversion_if_features_threshold": {
            "length_ratio_or_inverse": r, "max_conditional_swave_swap": prob,
            "peak_incident_energy_h_Hz": optimum, "Y_at_max_assuming_long_plus": y,
            "separate_width_box_ratio_P_energy": [extrema([row[j] for row in boxes]) for j in range(3)],
            "inferred_scattering_lengths_unordered_a0": list(inferred_lengths),
        },
        "clock_input_zero_range": {
            "lengths_a0": list(LENGTHS), "length_ratio": clock_ratio,
            "max_conditional_swave_swap": clock_prob, "peak_incident_energy_h_Hz": clock_optimum,
        },
        "finite_energy_crosscheck": rows,
        "range_to_inverse_a_at_clock_optimal_energy_plus_minus":
            [a*e/(2*math.prod(LENGTHS)) for a,e in zip(LENGTHS,(216,126))],
        "monoenergy_common_field_shift_example_6000_Hz_G": 6000/GAMMA,
    }


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounded(i) for i in x]
    return round(x, 8) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(compute())
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result,indent=2) + "\n", encoding="utf-8")
    print("3219 independent calculation verified")

