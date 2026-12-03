"""Blind resetting with the physical seven-state boundary, its weight, and clock shell."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def close(x, y):
    np.testing.assert_allclose(x, y, atol=3e-12, rtol=0)


def experiment():
    source = runpy.run_path(str(STAGE / "1845/independent_check.py"))["run"]()
    laws = source["records_given_two_hits"]
    thermal = runpy.run_path(str(STAGE / "1823/check.py"))
    old_boundary = runpy.run_path(str(thermal["HERE"] / thermal["INPUTS"]["previous_boundary_code"]))
    insertion = thermal["embed_pairs"](old_boundary)[(4, 5)]
    survey = json.loads((STAGE / "1828/results.json").read_bytes())
    four = survey["old_total_area"]
    six = sum(survey["per_label_measured_six_area"])/4
    assert abs(six - 1.5*four) < 2e-10
    reference = np.diag([.25]*2 + [.1]*5)
    up = np.zeros((7, 7), complex)
    up[2:, :2] = insertion
    memory_down = np.array([[0., 1.], [0., 0.]])
    weight_down = np.diag(np.ones(2), 1)
    forward = np.kron(np.kron(up, memory_down), weight_down)
    coupling = forward + forward.conj().T
    charge = np.repeat([0., 1.], [2, 5])[:, None, None] + np.arange(3)[None, None, :]
    total_h = np.broadcast_to(charge, (7, 2, 3)).flatten()
    close(total_h[:, None]*coupling, coupling*total_h[None, :])
    ledger = {}
    for transfer in (0., .25, .5, 1.):
        theta = math.asin(math.sqrt(transfer))
        gate = np.eye(42) - 1j*math.sin(theta)*coupling + (math.cos(theta)-1)*(coupling@coupling)
        close(gate.conj().T @ gate, np.eye(42))
        kraus = gate.reshape(14, 3, 14, 3)[:, :, :, 1]
        close(sum(kraus[:, i] @ kraus[:, i].conj().T for i in range(3)), np.eye(14))
        close(sum(kraus[:, i].conj().T @ kraus[:, i] for i in range(3)), np.eye(14))
        for name, entry in laws.items():
            joint = np.array(entry["frequency_bins"])
            one = joint[0, 1] + joint[1, 0]
            start = np.kron(np.kron(reference, np.diag([1-one, one])), np.diag([0, 1, 0]))
            final = gate @ start @ gate.conj().T
            probabilities = final.diagonal().real.reshape(7, 2, 3)
            error = probabilities[:, 1].sum()
            heat = probabilities[2:].sum() - .5
            energy_outcomes = probabilities.sum(axis=(0, 1))
            close(heat, 1 - energy_outcomes @ np.arange(3))
            close(heat, one-error)
            expected_error = .2*transfer if name=="shared" else .5-.15*transfer
            close(error, expected_error)
            area_shift = (six-four)*heat
            ledger[f"{name}_{transfer}"] = {
                "error": round(float(error), 10),
                "bath_heat_over_gap": round(float(heat), 10),
                "weight_probabilities_0_1_2": np.round(energy_outcomes, 10).tolist(),
                "mean_survey_area_shift": round(float(area_shift), 9)}
    ordered_state = np.repeat(reference.diagonal()/2, 2)
    shell_number = np.repeat([0, 1], [2, 5])
    book_energy = (shell_number[:, None] + np.arange(2)[None, :]).ravel()
    close(ordered_state @ book_energy, np.sort(ordered_state)[::-1] @ np.sort(book_energy))
    close(np.sort(ordered_state)[:7].sum(), .35)
    control_test = []
    for tolerance in (0., .05, .1, .2, .4):
        best = max(.35, .5-.75*tolerance)
        control_test.append([tolerance, round(best, 12)])
    return {"baseline": "two genuine returned records conditioned on two completed readings",
            "bath_shell_sizes": [2, 5], "reservoir_heat_measure": "change of six-leg population times gap",
            "minimal_mismatch_error_at_shared_error_ceiling": control_test,
            "angles_by_transition_probability": ledger}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = HERE / "independent_results.json"
    output = experiment()
    if parser.parse_args().check:
        assert output == json.loads(path.read_bytes())
        print("1847 independent", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
