"""Two opposite signs from the real birth, a finite balanced work store, and a return test."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
HAD = np.array([[1, 1], [1, -1]], complex)/np.sqrt(2)
Z = np.diag([1., -1.])
# The 5-level named meter and 3-level side store both use the low-station unit.
# In the fixed total of 3 their three states are (1,2), (2,1), and (3,0).
LEVELS = 3
START = 1
TICKS = [1, 0]
PHASES = [.13, -.41]
BELL = np.eye(2, dtype=complex)/np.sqrt(2)


def tidy(x):
    return round(float(x), 10)+0.


def apply_on(state, matrix, axis):
    return np.moveaxis(np.tensordot(matrix, state, axes=(1, axis)), 0, axis)


def loop(state, axis, direction, projectors, controls):
    out = np.zeros_like(state)
    for proj, delta, phase, ctrl in zip(projectors, TICKS, PHASES, controls):
        part = apply_on(state, proj, axis)
        part = apply_on(part, ctrl if direction == 1 else ctrl.conj().T, 3)
        step = direction*delta
        occupied = np.where(np.sum(abs(part)**2, axis=(0,1,3,4)) > 1e-12)[0]
        assert all(0 <= n+step < LEVELS for n in occupied)
        out += np.roll(part, step, axis=2)*np.exp(1j*direction*phase)
    return out


def bell_pass(state, birth):
    logical = np.tensordot(birth.conj().T, state.reshape(4,LEVELS,2,2), axes=(1,0))
    assert np.isclose(np.linalg.norm(logical), np.linalg.norm(state))
    overlap = np.einsum("ir,incr->nc", BELL.conj(), logical)
    return np.sum(abs(overlap)**2)


def run_protocol(birth, projectors, second_direction, mode, undo, controls):
    initial = np.zeros((2,2,LEVELS,2,2), dtype=complex)
    initial[:,:,START,0,:] = (birth@BELL).reshape(2,2,2)
    first = loop(initial, 0, 1, projectors, controls)
    final = loop(first, 1, second_direction, projectors, controls)
    charge = np.arange(LEVELS)-START
    record = abs(charge) if mode == "unsigned" else charge
    noncontrol = np.sum(abs(final)**2, axis=(0,1,3,4))
    probabilities, returned, reset = {}, 0., 0.
    for value in np.unique(record):
        mask = record==value
        prob = sum(noncontrol[mask])
        if prob < 1e-12:
            continue
        probabilities[str(value)] = tidy(prob)
        part = final * mask[None,None,:,None,None]
        if undo:
            part = loop(part, 1, -second_direction, projectors, controls)
            part = loop(part, 0, -1, projectors, controls)
        returned += bell_pass(part, birth)
        reset += abs(np.vdot(initial,part))**2
    return {"public_meter_in_ticks": probabilities, "Bell_pass":tidy(returned),
            "full_initial_fidelity_including_work_and_controller":tidy(reset)}


def calculate():
    old = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1824"/"check.py"))
    birth,_ = old["original"]()
    y = old["Y"]
    projectors = [(I+y)/2, (I-y)/2]
    for sign, projector in enumerate(projectors):
        target = np.kron(projector, projectors[1-sign])
        assert np.allclose(birth.conj().T@target@birth, projector)
    cases = {}
    for name,controls in (("I_on_negative",(HAD,I)), ("Z_on_negative",(HAD,Z))):
        # Every signed single loop starts with the very same controller state
        # and gives identical conditional outgoing matter between these models.
        zero = np.array([1,0], complex)
        assert np.allclose(controls[0]@zero, HAD@zero)
        assert np.allclose(controls[1]@zero, zero)
        cases[name] = {
            "same_tours_read_sum_then_undo":run_protocol(birth,projectors,1,"signed",True,controls),
            "opposite_tours_read_magnitude_then_undo":
                run_protocol(birth,projectors,-1,"unsigned",True,controls),
            "opposite_tours_read_sign_then_undo":
                run_protocol(birth,projectors,-1,"signed",True,controls),
            "same_tours_stop_after_sum_no_undo":
                run_protocol(birth,projectors,1,"signed",False,controls)}
        assert cases[name]["opposite_tours_read_sign_then_undo"]["Bell_pass"] == .5
        for key in ("same_tours_read_sum_then_undo","opposite_tours_read_magnitude_then_undo"):
            assert cases[name][key]["full_initial_fidelity_including_work_and_controller"] == 1
    assert cases["I_on_negative"]["same_tours_stop_after_sum_no_undo"]["Bell_pass"] == 1
    assert cases["Z_on_negative"]["same_tours_stop_after_sum_no_undo"]["Bell_pass"] == .5
    original_static = json.loads((HERE.parent/"../archive_1855_1892/1865"/"results.json").read_bytes())["static"]
    ratio = (1/3)**(original_static["K"]-1)
    p_start = ratio**2 / sum(ratio**j for j in range(5))
    return {"one_tour_meter_plus_minus":TICKS,
            "finite_shared_banks_n_and_3_minus_n": {"initial":[2,1], "energy_sum_ticks":3,
                  "occupied_meter_levels_in_this_total_sector":[1,2,3],
                  "probability_of_meter_2_in_original_five_level_Gibbs_recipe":tidy(p_start)},
            "known_sign_single_controller_pure_state_overlap": [1,1], "cases":cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("2007 independent results differ")
    else:
        path.write_bytes(data)
    print("2007 independent",hashlib.sha256(data).hexdigest()[:12])
