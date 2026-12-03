"""Compute page-conditioned motion from the original birth/heat circuit and KG branches."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def same(a, b, tol=3e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def pair_energy(strain):
    return 2 * math.sqrt(1 + (1 + strain) ** -2)


def strain_force(strain):
    u = 1 + strain
    return 2 / (u * u * math.sqrt(1 + u * u))


def area(vertices, strain, axis=1):
    points = vertices.copy()
    points[:, axis] *= 1 + strain
    p, q, r = points[[0, 2, 3]]
    return np.linalg.norm(np.cross(q - p, r - p)) / 2


def delivered_table(gate, pa, pb, coincidence, coherence=0.0):
    state = np.array([-0.5j, math.sqrt(0.75)])
    reg = np.outer(state, state.conj())
    heat = np.diag([1-pa-pb+coincidence, pb-coincidence, pa-coincidence, coincidence]).astype(complex)
    heat[1, 2], heat[2, 1] = coherence, np.conj(coherence)
    assert np.linalg.eigvalsh(heat).min() > -1e-13
    post = gate @ np.kron(reg, heat) @ gate.conj().T
    # Remaining axes are ell, B. Exchange rows so rows denote Y=0,1 with Y=1-ell.
    return np.diag(post).real.reshape(2, 2, 2).sum(axis=1)[::-1]


def calculate(spec):
    api = runpy.run_path(str(HERE / spec["birth_and_gate"]))
    setup = read(spec["birth_setup"])
    gate = api["compose"](setup)
    source = read(spec["source"])
    pa, pb = (source["probability_excited_A"], source["probability_excited_B"])
    clock = read(spec["material"])
    vertices = np.array(read(spec["survey"])["survey_vertices"], dtype=float)
    a0 = area(vertices, 0)
    same(a0, 6)
    old = clock["retuned"]
    qa, qb = old["a_strain"], old["b_strain"]
    gaps = [pair_energy(0) - pair_energy(q) for q in (qa, qb)]
    same(gaps, old["proper_gaps_a_b_KG"])
    same(gaps[0] / gaps[1], clock["static"]["K"])
    p0, p0b = old["populations_before_after"]
    same(p0, p0b)
    accept_high = [p * (1-p0) / (p0*(1-p)) for p in (pa, pb)]
    ready = [1-p0 + p0*w for w in accept_high]
    same([p0*w/r for w, r in zip(accept_high, ready)], [pa, pb])
    y = np.diag(np.repeat([1, 0], 4))
    n = np.diag(np.tile([0, 1], 4))
    charge = n-y
    for value in (-1, 0, 1):
        projection = np.diag(np.diag(charge) == value).astype(float)
        same(gate.conj().T @ projection @ gate, projection)
    table = delivered_table(gate, pa, pb, pa*pb)
    same(table, np.array([[50, 21], [21, 20]])/112)
    for c, z in [(0, 0), (pa*pb, 0.15), (pb, 0)]:
        extra = delivered_table(gate, pa, pb, c, z)
        same([extra[1, 0], extra[0, 1]], [3/16, 3/16])
    b = table[:, 1].sum()
    j = b - pb
    conditional = table[:, 1]/table.sum(axis=1)
    ratio = conditional[1] - conditional[0]
    same(ratio, 559/2911)
    same(ratio, 1 - (3/16)/(b*(1-b)))
    force = strain_force(0)
    shape = spec["tangential_stroke"]
    same(area(vertices, shape), a0*(1+shape))
    same(area(vertices, shape, 0), a0)
    w1 = pair_energy(0)-pair_energy(shape)
    assert 0 < shape < qb and gaps[1] > w1 > 0
    time = spec["dimensionless_probe_time"]
    upper = force*time*time/2
    lower = strain_force(upper)*time*time/2
    assert 0 < lower <= upper < qb
    temperature = []
    for new_pa in setup["probe_A_excitation_values"]:
        tab = delivered_table(gate, new_pa, pb, new_pa*pb)
        new_j = tab[:, 1].sum()-pb
        same(new_j, (10*new_pa-1)/16)
        temperature.append([new_pa, new_j, new_j*force])
    return {
        "spectroscopy": {"K": gaps[0]/gaps[1], "KG_local_gaps_A_B": gaps,
                         "original_population": p0, "accepted_high_A_B": accept_high,
                         "acceptance_A_B_given_old_ready": ready,
                         "joint_probability_per_original_pair_if_old_preparation_used":
                             math.prod(ready)*clock["static"]["probability_per_two_independent_44_preparations"]},
        "geometry": {"area0_in_ruler_units_squared": a0, "at_y_stroke": area(vertices,shape),
                     "at_same_x_stroke": area(vertices,shape,0), "KG_force_per_high_at_release": force},
        "heat_and_page": {"table_rows_Y0_Y1_columns_B0_B1": table.tolist(),
                          "heat_in_B_gap_units": j, "B_local_heat_KG": j*gaps[1],
                          "pB_high_given_Y0_Y1": conditional.tolist(), "finite_read_contrast_fraction": ratio,
                          "independent_duplicate_contrast": 0, "unconditional_read_contrast_fraction": j,
                          "acceleration_contrast_in_A0_E_over_I": j*force,
                          "page_accelerations_over_empty_in_A0_E_over_I": (conditional*force).tolist()},
        "checks": {"temperature_scan_pA_J_acceleration": temperature,
                   "adiabatic_stroke_high_branch_work_KG": w1, "stroke_work_contact_minus_blank_KG": j*w1,
                   "stroke_work_Y1_minus_Y0_KG": ratio*w1,
                   "free_guide_high_fractional_area_increase_bounds": [lower, upper],
                   "free_guide_page_difference_over_A0_bounds": [ratio*lower, ratio*upper]}
    }


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 11) or 0.0
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(calculate(read("inputs.json")))
    encoded = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    if args.check:
        assert read("results.json") == result, "Stored results differ"
    else:
        (HERE/"results.json").write_bytes(encoded)
    print("1961", hashlib.sha256(encoded).hexdigest()[:12], "finite page slope", result["heat_and_page"]["finite_read_contrast_fraction"])
