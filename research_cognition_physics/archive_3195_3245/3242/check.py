"""Reproduce conditional Bell-swap tests and measured coincidence denominators."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
PHI = (np.eye(2) / np.sqrt(2)).flatten()
TARGET = np.outer(PHI, PHI)


def product_sources_after_fusion(source_a, source_b):
    """Local axes 1,2 and 3,4; project 2,3; return herald weight and target overlap."""
    whole = np.kron(source_a, source_b).reshape((2,) * 4)
    remote = np.einsum("jk,ijkl->il", PHI.reshape(2, 2), whole).flatten()
    weight = np.vdot(remote, remote).real
    return float(weight), float(abs(np.vdot(PHI, remote)) ** 2 / weight)


def tests(c):
    p, q = c["source_Bell_overlaps"]
    blind, blind_s = c["swap_without_memory"]
    f, sigma = c["swap_with_two_memories"]
    wa, wb = c["source_reported_widths"]
    bell = [np.kron(I, v) @ PHI for v in (I, X, Y, Z)]
    for j in range(4):
        for k in range(4):
            herald, overlap = product_sources_after_fusion(bell[j], bell[k])
            assert np.isclose(herald, 0.25) and np.isclose(overlap, j == k)
    a, b = math.sqrt(p * q), math.sqrt((1-p) * (1-q))
    dot = (a - math.sqrt(blind)) / b
    for axis_dot in (-1.0, dot, 1.0):
        u = math.sqrt(p) * I + 1j * math.sqrt(1-p) * Z
        v = math.sqrt(q) * I + 1j * math.sqrt(1-q) * (
            axis_dot * Z + math.sqrt(max(0, 1-axis_dot**2)) * X)
        state_a = np.kron(u, I) @ PHI
        state_b = np.kron(I, v) @ PHI
        assert np.isclose(abs(PHI @ state_a)**2, p) and np.isclose(abs(PHI @ state_b)**2, q)
        h, overlap = product_sources_after_fusion(state_a, state_b)
        assert np.isclose(h, 0.25) and np.isclose(overlap, (a-b*axis_dot)**2)
    before_floor_3w = (p-3*wa)*(q-3*wb)
    predivided = c["observed_fourfold_per_hour"] / (3600*c["observed_central_herald_per_second"])
    predicted = c["no_storage_fourfold_per_hour"] * math.prod(c["end_to_end_efficiencies"]) * c["common_memory_duty"]
    twirled = f*TARGET + (1-f)*(np.eye(4)-TARGET)/3
    partial_transpose = twirled.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    assert np.isclose(-np.linalg.eigvalsh(partial_transpose)[0], f-0.5)
    tetra_projectors = []
    for nx, ny, nz in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]:
        axis = (nx * X + ny * Y + nz * Z) / np.sqrt(3)
        agree = (np.eye(4) + np.kron(axis, axis.conj())) / 2
        assert np.min(np.linalg.eigvalsh(agree-TARGET)) >= -1e-12
        tetra_projectors.append(agree)
    assert np.allclose(np.mean(tetra_projectors, axis=0), (np.eye(4) + 2*TARGET)/3)
    return {
        "Bell_label_candidate_swap_interval": [p*q, p*q+(1-p)*(1-q)],
        "heldout_pre_memory_overlap": blind,
        "difference_from_candidate_floor": p*q - blind,
        "three_reported_width_envelope_minimum_remaining_gap": before_floor_3w - (blind+3*blind_s),
        "coherent_unitary_same_sources_possible_interval": [(a-b)**2, (a+b)**2],
        "coherent_error_relative_axis_deg_reproducing_heldout_only_as_counterexample": math.degrees(math.acos(dot)),
        "single_node_original_partner_negativity_floor": c["node_A_original_partner_after_echo"][0]-0.5,
        "swapped_negativity_and_real_HH_VV_coherence_each_at_least": f-0.5,
        "postselected_stored_nominal_reported_widths_from_separable_bound": (f-0.5)/sigma,
        "new_matched_basis_agreement_floor": f,
        "four_new_tetrahedral_bases_mean_agreement": (1+2*f)/3,
        "mean_agreement_width_propagated_from_original": 2*sigma/3,
        "four_basis_mean_separable_ceiling": 2/3,
        "fraction_arbitrary_two_qubit_state_needed_in_mixture_with_separable": 2*f-1,
        "detected_fourfold_per_hour_from_separate_rates": predicted,
        "observed_to_predicted_rate_ratio": c["observed_fourfold_per_hour"]/predicted,
        "detected_fourfold_per_herald": predivided,
        "headroom_ns_in_proposed_but_not_executed_herald_feedback": c["echo_ns"]-sum(c["delays_ns"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = tests(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    # Round only at the serialization boundary for platform-stable archival text.
    rounded = {k: [round(x, 12) for x in v] if isinstance(v, list) else round(v, 12)
               for k, v in result.items()}
    target = HERE/"results.json"
    if parser.parse_args().check:
        assert rounded == json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(rounded, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print("3242: independent source swap, conjugate-basis witness and loss budgets verified")
