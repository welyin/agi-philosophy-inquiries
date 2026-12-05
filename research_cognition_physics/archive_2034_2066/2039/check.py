"""One finite Gauss edge, a selective battery phase, and the two loaded codes."""
import argparse
import hashlib
import json
import runpy
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
MOVE = runpy.run_path(str(HERE / CFG["original_finite_contact"]))["next_state"]
ENERGY = runpy.run_path(str(HERE / CFG["original_flux_and_energy"]))["charges_and_energy"]


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def rounded(x):
    return round(float(x), 12)


def tensor(*ops):
    out = np.ones((1, 1))
    for op in ops:
        out = np.kron(out, op)
    return out


def study_sector(e, j, top, alpha):
    # Gauss, total energy, and two positive marks fix field and bill for every word.
    words, fields, levels = [], [], []
    for pair in combinations(range(4), 2):
        word = tuple(1 if i in pair else -1 for i in range(4))
        change = word[2:].count(1) - 1
        field = e + 2 * change
        level = j - change - (field**2 - e**2) // 4
        if abs(field) <= top+1 and 0 <= level <= top:
            words.append(word)
            fields.append(field)
            levels.append(level)
    W = np.eye(len(words))[:, [words.index(tuple(1 if i in (x,2+y) else -1
                                 for i in range(4))) for x,y in product(range(2), repeat=2)]]
    I = np.eye(len(words))
    P = W @ W.T
    Xb = I[:, [words.index((*word[:2], word[3], word[2])) for word in words]]
    T = np.zeros_like(I, dtype=complex)
    for k, (word, field, level) in enumerate(zip(words, fields, levels)):
        near(ENERGY((word[:2], word[2:], field, level)), (-e, e, 0, 4*j+e**2+4))
        result = MOVE("C", (word[1], word[3], field, level), top, lambda b: -top <= b <= top)
        left, right, new_field, new_level = result
        if field == new_field:
            continue
        out = words.index((word[0], left, word[2], right))
        assert (fields[out], levels[out]) == (new_field, new_level)
        # A dimer phase can depend on its spectator charges; it is reciprocal.
        phase = CFG["test_transfer_phases_in_two_blocks"][int(word[0] == 1)]
        T[out,k] = np.exp(1j * word[1] * phase)
    near(T, T.conj().T)
    active = T @ T
    near(active @ active, active)

    def pulse(angle):
        return I + (np.cos(angle)-1)*active - 1j*np.sin(angle)*T

    full = pulse(np.pi/2)
    half = pulse(np.pi/4)
    D = np.diag(np.exp(-1j * alpha * np.array(levels)))
    echo = D.conj().T @ full.conj().T @ D @ full
    near(full.conj().T @ full, I)
    near((I-P) @ echo @ W, 0)
    dcost = (e+2, -e)
    eligible = tuple(abs(e+2*sign) <= top+1 and abs(e+sign) <= top and 0 <= j-d <= top
                     for sign,d in zip((1,-1), dcost))
    up, down = [np.exp(1j*alpha*d) if ok else 1 for ok,d in zip(eligible, dcost)]
    ideal = np.diag([1,down,up,1])
    near(echo @ W, W @ ideal)
    count = Xb @ P @ half.conj().T @ Xb @ P @ half @ W
    near((I - P) @ count, 0)
    bare = W.T @ count
    if all(eligible):
        near(bare, np.eye(4)/np.sqrt(2))
    if not any(eligible):
        near(bare, np.eye(4))
    # The computed matrix acts on both data and spectators via its Choi state.
    PauliX = np.array([[0,1],[1,0]])
    PauliY = np.array([[0,-1j],[1j,0]])
    PauliZ = np.diag([1,-1])
    checks = (tensor(PauliY, PauliZ, PauliX, np.eye(2)),
              tensor(PauliZ, PauliY, np.eye(2), PauliX))
    gate = W.T @ echo @ W
    vector = gate.reshape(-1)/2
    witnesses = [float(np.vdot(vector, op @ vector).real) for op in checks]
    psi = (gate @ np.full(4,.5)).reshape(2,2)
    local = psi @ psi.conj().T
    swap_minus = float((1-np.trace(local @ local).real)/2)
    if all(eligible):
        near(witnesses, np.ones(2)*np.sin(alpha)*np.cos((e+1)*alpha))
        near(swap_minus, np.sin(alpha)**2/4)
    monitors = {}
    if (e,j) == (CFG["balanced_flux"],3) and alpha == CFG["integrated_ladder_spacing_in_radians"]:
        for name, values in (("field_energy", np.square(fields)), ("battery", levels), ("signed_flux", fields)):
            state = np.zeros((16,16), dtype=complex)
            for value in set(values):
                marker = np.diag(np.equal(values,value).astype(float))
                branch = W.T @ D.conj().T @ full.conj().T @ D @ marker @ full @ W
                vec = branch.reshape(-1)/2
                state += np.outer(vec,vec.conj())
            near(np.trace(state),1)
            measured = [np.vdot(vector,state @ vector).real,
                        *(np.trace(op @ state).real for op in checks)]
            monitors[name] = list(map(rounded,measured))
    return eligible, witnesses, swap_minus, bare @ gate, monitors


def calculate():
    prior = json.loads((HERE / CFG["two_rail_gate"]).read_bytes())
    prior_inputs = json.loads((HERE / CFG["two_rail_inputs"]).read_bytes())
    assert prior_inputs["contact"] == [1,3] and prior_inputs["interchange_B"] == [2,3]
    near(prior["two_ready_inputs_probability"], .5)
    root_ready = 2 * Fraction(prior["one_ready_root_four_C_pairs_both_local_Bell_data_and_gate_success"])
    top = json.loads((HERE / CFG["thermal_inputs"]).read_bytes())["battery_top"]
    clock = json.loads((HERE / CFG["clock_and_ladder"]).read_bytes())
    r = 3**(1-clock["static_clock_ratio"])
    near(r, clock["new_thermal_ladder_ratio"])
    rational = Fraction(CFG["rational_gibbs_ratio"])
    center = CFG["balanced_flux"]
    alpha = CFG["integrated_ladder_spacing_in_radians"]
    assert top == 4 and center == -1 and root_ready == Fraction(1,4)
    allowed = {}
    witness = {}
    amplitudes = {}
    marks = {}
    for e in range(-top-1,top+2):
        allowed[e] = []
        for j in range(top+1):
            ok, flags, two_copy, amplitudes[e,j], records = study_sector(e, j, top, alpha)
            marks.update(records)
            if all(ok):
                allowed[e].append(j)
            if (e,j) in ((center,3),tuple(CFG["independent_flux_and_level"])):
                witness[str((e,j))] = {"intermediate_changes_of_j":[-(e+2), e],
                    "signed_partner_expectations": list(map(rounded,flags)),
                    "two_copy_local_antisymmetric_probability":rounded(two_copy)}
    assert allowed[center] == [1,2,3,4]
    assert all(set(v) < set(allowed[center]) for e,v in allowed.items() if e != center)
    target = np.diag([1,1j,1j,1]).reshape(-1)/2
    conditional = {}
    for name, ratio in (("original_clock", r), ("rational_comparison", rational)):
        weights = [ratio**j / sum(ratio**t for t in range(top+1)) for j in range(top+1)]
        f = sum(weights[j] for j in allowed[center])
        vectors = [amplitudes[center,j].reshape(-1)/2 for j in range(top+1)]
        state = sum(float(w) * np.outer(v,v.conj()) for w,v in zip(weights,vectors))
        prob = np.trace(state).real
        overlap = np.vdot(target, state @ target).real / prob
        near(prob, float(1-f/2))
        near(overlap, 1/(2*prob))
        near(2*overlap-1, (1-prob)/prob)
        conditional[name] = {key:rounded(val) for key,val in {
            "common_ladder_acceptance":f,"source_and_echo_without_screens":root_ready*f,
            "source_and_heralded_screened_gate":root_ready*f/2,
            "unsorted_two_screen_probability":prob,
            "unsorted_accepted_partner_M1_and_M2":2*overlap-1,
            "unsorted_accepted_choi_fidelity":overlap}.items()}
        if isinstance(f, Fraction):
            assert f == Fraction(40,121) and 1-f/2 == Fraction(101,121)
    for angle in (.27,-.83):
        for e,j in ((center,2), (1,3), (0,2)):
            study_sector(e,j,top,angle)
    assert marks == {"field_energy":[.625,.5,.5], "battery":[.5,0,0], "signed_flux":[.375,0,0]}
    return {"both_directions_available_at_levels":allowed, "matched_spectra_examples":witness,
            "midflight_record_choi_M1_M2":marks,"probabilities":conditional,
            "stage_2037_preparation_probability":str(root_ready),
            "transfer_probability_at_half_pulse_if_available":.5}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    filename = HERE / "results.json"
    if args.check:
        if filename.read_bytes() != result:
            raise SystemExit("2039 finite-edge results changed")
    else:
        filename.write_bytes(result)
    print("2039 main", hashlib.sha256(result).hexdigest()[:12])
