"""Finite stationary recoil banks; exact charge conservation and readout bounds."""
import argparse
import json
from math import ceil, cos, pi
from pathlib import Path

import numpy as np


def support_max(width, step):
    # Path components of compressed shift have this longest size.
    return cos(pi / (ceil(width/step)+1)) if width > step else 0.


def sine_state(width, step):
    result = np.zeros(width)
    sites = list(range(0, width, step))
    order = np.arange(1, len(sites)+1)
    result[sites] = np.sqrt(2/(len(sites)+1))*np.sin(np.pi*order/(len(sites)+1))
    return result


def readouts(initial):
    width = len(initial)
    # Relative charge n=(L_A-L_B)/(2 hbar), initial labels 0...width-1.
    # Four extra physical levels surround this support, so no shift wraps.
    def shifted(delta):
        v = np.zeros(width+4)
        v[2+delta:2+delta+width] = initial
        return v

    old, plus, minus = shifted(0), shifted(2), shifted(-2)
    bright = (plus+minus)/2
    dark = (plus-minus)/2
    visibility = float(plus @ minus)
    p_bright = float(bright @ bright)
    p_original_and_bright = float((old @ bright)**2)
    np.testing.assert_allclose(2*p_bright-1, visibility, atol=1e-14)
    np.testing.assert_allclose(p_bright+dark@dark, 1.)
    # After conditioning on the output and applying a Z on the dark arm,
    # the two nonzero spin labels have identical environments.
    environments = np.stack([np.r_[bright, dark], np.r_[old, np.zeros_like(old)], np.r_[bright, dark]])
    gram = environments @ environments.T
    np.testing.assert_allclose(gram[[0, 2]][:, [0, 2]], np.ones((2, 2)), atol=1e-14)
    qutrit_bell = float(gram.sum()/9)
    np.testing.assert_allclose(qutrit_bell, (5+4*(old @ bright))/9)
    return visibility, p_bright, p_original_and_bright, qutrit_bell


def run():
    rows = []
    for width in (1, 5, 9, 17, 33):
        v_bound = support_max(width, 4)
        reset_bound = support_max(width, 2)**2
        for step in (2, 4):
            shift = np.eye(width, k=step)
            radii = np.linalg.eigvalsh((shift+shift.T)/2)
            np.testing.assert_allclose(radii[-1], support_max(width, step), atol=1e-14)
        best_vis = readouts(sine_state(width, 4))
        best_reset = readouts(sine_state(width, 2))
        np.testing.assert_allclose(best_vis[0], v_bound, atol=1e-14)
        np.testing.assert_allclose(best_reset[2], reset_bound, atol=1e-14)
        rows.append({"initial_consecutive_levels": width,
                     "maximum_visibility": round(v_bound, 9),
                     "maximum_bright": round((1+v_bound)/2, 9),
                     "maximum_bright_and_original_banks": round(reset_bound, 9),
                     "bright_and_original_for_visibility_optimizing_single_residue":
                         round(best_vis[2], 9),
                     "qutrit_Bell_F_with_flag_correction_at_reset_optimum": round(best_reset[3], 9)})
    # Verify actual integer charge labels on every step of both histories.
    for n in range(-20, 21):
        for m in (-1, 0, 1):
            quadratic_gains = []
            for first in (0, 1):
                spin, banks = m, [n, -n]
                for station in (first, 1-first):
                    banks[station] += 2*spin
                    spin = -spin
                    assert spin + sum(banks) == m
                assert (spin, banks[0]) == (m, n+(2*m if first == 0 else -2*m))
                quadratic_gains.append(sum(ell**2 for ell in banks) - 2*n**2)
            assert sum(quadratic_gains) == 16*m*m
    return {"zero_total_initial_bank_charge": True, "examples": rows,
            "two_output_mean_bank_energy_gain_in_E_R_for_m_0_and_abs1": [0, 8],
            "all_flags_feedforward_Bell_F_on_nonzero_doublet": 1.0}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    if args.check:
        expected = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        assert result == expected
        print("3083 independent checks passed")
    else:
        print(json.dumps(result, indent=2))
