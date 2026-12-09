"""Independent rotation readout and two-temperature identifiability check."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")


def rotation_experiment():
    # Verheijen et al., Physica B 165/166 (1990) 1181-1182, text near Fig. 1.
    y, dy, pb, dpb = 0.202, 0.007, 0.198, 0.008
    tesla_per_volt = 3.6e-10
    m_e, e = 9.1093837139e-31, 1.602176634e-19
    fit_width = math.hypot(dy, dpb)
    ratio = y / pb
    return {
        "doi": "10.1016/S0921-4526(09)80176-2",
        "inputs_V_s_Y_dY_Pb_dPb": [y, dy, pb, dpb],
        "ratio_Y_over_Pb": ratio,
        "linearized_fit_width_independent": ratio * math.hypot(dy / y, dpb / pb),
        "ratio_marginal_one_width_rectangle": [(y-dy)/(pb+dpb), (y+dy)/(pb-dpb)],
        "difference_V_s": y - pb,
        "combined_fit_width_V_s_if_independent": fit_width,
        "difference_in_fit_widths": (y - pb) / fit_width,
        "source_gain_T_per_V_and_width": [tesla_per_volt, .2e-10],
        "inferred_Y_T_per_Hz_with_source_gain": y * tesla_per_volt,
        "electron_reference_T_per_Hz": 4 * math.pi * m_e / e,
    }


def probe(weights, masses):
    # Each row/column describes a phase. Signed q=-1 in pair-charge units.
    k = np.diag(weights)
    q = -np.ones(len(masses))
    norm = q @ k @ q
    a = -(q @ k @ masses) / norm  # A per imposed v, winding fixed at zero.
    q_current = q * (k @ (-q * a - masses))
    assert abs(sum(q_current)) < 1e-14
    flux_frac = (q @ k) / ((q @ k) @ np.ones(len(q)))
    return {
        "individual_positive_flux_fractions": flux_frac.tolist(),
        "sum_flux_quanta": float(sum(flux_frac)),
        "stiffness_charged": float(norm),
        "rotation_normalized": float(a),
        "component_currents_at_unit_velocity": q_current.tolist(),
    }


def compute():
    fractions = np.array([[.25, .75], [.75, .25]])
    cases = {name: [probe(weights, masses) for weights in fractions]
             for name, masses in {"common": np.array([1., 1.]),
                                  "split": np.array([1.6, .8])}.items()}
    held = np.array([p["rotation_normalized"] for p in cases["split"]])
    recovered = np.linalg.solve(fractions, held)
    assert np.allclose(recovered, [1.6, .8])
    assert np.allclose([p["rotation_normalized"] for p in cases["common"]], [1., 1.])
    # Non-diagonal entrainment: equal charges and equal velocity couplings protect ratio.
    drag = np.array([[1.5, -.23], [-.23, .8]])
    q = -np.ones(2)
    mass = np.ones(2)
    assert np.min(np.linalg.eigvalsh(drag)) > 0
    common_drag = -(q @ drag @ mass) / (q @ drag @ q)
    assert abs(common_drag-1.) < 1e-14
    return {"experiment": rotation_experiment(), "illustration_not_data": cases,
            "reconstructed_split_masses": recovered.tolist(),
            "entrained_common_ratio": common_drag,
            "example_bound_for_.03_normalized_rotation_difference": .03 / .5}


def format_numbers(x):
    if isinstance(x, dict):
        return {k: format_numbers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [format_numbers(v) for v in x]
    return float(f"{x:.12g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checked = parser.parse_args().check
    output = format_numbers(compute())
    if checked:
        assert json.loads(OUT.read_text(encoding="utf-8")) == output
        print("3192 independent check passed")
    else:
        OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
