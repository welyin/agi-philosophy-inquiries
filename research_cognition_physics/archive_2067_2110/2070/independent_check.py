"""Use the complete thermal contact and the complete three-body relay in two separate steps."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
D = 3
I = np.eye(D)
PHI = I.reshape(-1) / np.sqrt(D)
P = np.outer(PHI, PHI)
Q = np.eye(D**2) - P


def evolution(h, time):
    energies, states = np.linalg.eigh(h)
    return (states * np.exp(-1j * energies * time)) @ states.conj().T


def swap_ends():
    return np.eye(D**3).reshape([D] * 6).transpose(2, 1, 0, 3, 4, 5).reshape(D**3, D**3)


def output_choi(resource, pulse):
    initial = np.kron(P, resource)  # Reference, A, B, C
    full_pulse = np.kron(I, pulse)
    out = (full_pulse @ initial @ full_pulse.conj().T).reshape([D] * 8)
    return np.einsum("rabcsabk->rcsk", out).reshape(D**2, D**2)


def one_heat_contact(density, hot_weight):
    # Order: C (source positive), B (conjugate), fresh template, heat bit.
    # C and template exchange. Recover the original 54-dimensional resonance.
    ps = np.kron(P, I)
    t = (np.eye(D**3) - ps) @ swap_ends() @ ps
    down = np.array([[0, 1], [0, 0]])
    term = np.kron(t, down)
    u = evolution(term + term.conj().T, np.pi / (2*np.sqrt(8/9)))
    rows = {}
    for before, weight in enumerate((1-hot_weight, hot_weight)):
        block_input = weight * np.kron(density, I/D)
        for after in (0, 1):
            v = u[after::2, before::2]
            out = (v @ block_input @ v.conj().T).reshape(9, D, 9, D)
            # Relabel C,B to B,C for the next, independent material contact.
            reduced = np.einsum("itjt->ij", out).reshape([D]*4)
            rows[f"{before}_to_{after}"] = reduced.transpose(1, 0, 3, 2).reshape(9, 9)
    return rows


def overlap(rho):
    x = PHI @ rho @ PHI
    assert abs(x.imag) < 1e-12
    return x.real


def calculate():
    src = json.loads((HERE.parent / "../archive_2034_2066/2062" / "results.json").read_bytes())
    p_star = Fraction(5, 21)
    hot = Fraction(2, 7)
    assert abs(float(p_star) - src["singlet_equilibrium"]) < 1e-10
    p = float(p_star)
    thermal = p*P + (1-p)*Q/8
    pulse = evolution(-np.kron(P, I) - np.kron(I, P), 3*np.pi/2)
    remap = (swap_ends() @ pulse).reshape(3, 9, 3, 9)
    contraction = np.einsum("iaib->ab", remap)/3
    assert np.linalg.norm(contraction - (P + Q/2), 2) < 1e-12
    effect = contraction.conj().T @ contraction
    # The 2057 four conjugate qutrit basis settings, prepared on independent trials.
    same = np.zeros((9, 9), dtype=complex)
    j = np.arange(3)
    bases = [I] + [np.exp(2j*np.pi*(a*j[:, None]**2 + j[:, None]*j)/3)/np.sqrt(3)
                   for a in range(3)]
    for basis in bases:
        for vec in basis.T:
            pair = np.kron(vec.conj(), vec)
            same += np.outer(pair, pair.conj())/4
    assert np.linalg.norm(effect - same, 2) < 1e-12
    eta = Fraction(5, 14)
    thermal_choi = output_choi(thermal, pulse)
    assert np.linalg.norm(thermal_choi - (float(eta)*P + (1-float(eta))*np.eye(9)/9), 2) < 1e-12

    records = {}
    for label, post in one_heat_contact(thermal, float(hot)).items():
        prob = np.trace(post).real
        joint = overlap(output_choi(post, pulse))
        assert abs(joint - np.trace(effect @ post)) < 1e-12
        records[label] = {"rate": prob, "joint_bell": joint, "conditional_bell": joint/prob}
    contrast = records["0_to_1"]["joint_bell"] - records["1_to_0"]["joint_bell"]
    assert abs(contrast - 5/98) < 1e-12
    assert abs(sum(row["joint_bell"] for row in records.values()) - 3/7) < 1e-12
    imperfect = src["physical_partner_error_600"] + src["pulse_half_diamond_upper_bound"]

    loop = json.loads((HERE / "results.json").read_bytes())
    assert abs(loop["loop_partner_singlet_probability"] - 5/9) < 1e-10
    def loop_fidelity(pure):
        return Fraction(1, 9) + eta**4 * (pure - Fraction(1, 9))
    return {
        "thermal_bell_fidelity": 3/7, "thermal_mean_pure_input_fidelity": 4/7,
        "thermal_output_choi_negativity": 1/7, "thermal_depolarizing_weight": float(eta),
        "ideal_thermal_tags": records, "opposite_heat_joint_difference": contrast,
        "preparation_and_last_contact_joint_difference_error_above": 2*imperfect + 1.e-9,
        "four_independent_ready_thermal_bonds": {
            "nontrivial_loop": float(loop_fidelity(Fraction(5, 9))),
            "trivial_loop": float(loop_fidelity(1)),
            "signed_difference_trivial_minus_nontrivial": float(4*eta**4/9)}}


def stable(obj):
    if isinstance(obj, dict):
        return {key: stable(val) for key, val in obj.items()}
    return round(float(obj), 10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = stable(calculate())
    target = HERE / "independent_results.json"
    if args.check:
        assert json.loads(target.read_bytes()) == result
    else:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
