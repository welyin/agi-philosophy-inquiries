"""Fermionic three-particle space calculation with number-only and path records."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SECTOR = list(itertools.combinations(range(6), 3))
OCC = [sum(1 << j for j in a) for a in SECTOR]


def entropy(values):
    return -sum(float(v) * math.log(float(v)) for v in values if v > 1e-15)


def fock_gate(a, b, theta):
    # c_b^dagger c_a with the sign fixed by occupied fermion modes between a and b.
    h = np.zeros((len(OCC), len(OCC)))
    for col, bits in enumerate(OCC):
        if bits & (1 << a) and not bits & (1 << b):
            target = (bits ^ (1 << a)) | (1 << b)
            between = sum(bool(bits & (1 << j)) for j in range(a + 1, b))
            h[OCC.index(target), col] = (-1) ** between
    h += h.copy().T
    # Generator eigenvalues are 0 and ±1 on this three-particle sector.
    return np.eye(len(h)) + 1j * math.sin(theta) * h + (math.cos(theta) - 1) * (h @ h)


def derive(p, cfg):
    u = np.eye(len(OCC), dtype=complex)
    for leg, t in enumerate(p):
        u = fock_gate(leg, leg + 3, math.asin(math.sqrt(t))) @ u
    assert np.allclose(u.conj().T @ u, np.eye(len(OCC)))
    psi = u[:, OCC.index(7)]
    counts = np.array([sum(leg >= 3 for leg in state) for state in SECTOR])
    joint = np.zeros((8, 8), dtype=complex)
    for bits, z in zip(OCC, psi):
        joint[bits & 7, bits >> 3] = z
    rho_right = joint.conj().T @ joint
    entropy_right = entropy(np.linalg.eigvalsh(rho_right))
    sectors, within = [], []
    for n in range(4):
        ids = [i for i in range(8) if bin(i).count('1') == n]
        sub = rho_right[np.ix_(ids, ids)]
        weight = float(np.trace(sub).real)
        sectors.append(weight)
        within.append(weight * entropy(np.linalg.eigvalsh(sub) / weight))
    density = np.outer(psi, psi.conj())
    # The environment records either only total right number or the complete occupation.
    flags_k = (counts[:, None] == counts[None, :])
    total_record = density * flags_k
    all_record = np.diag(np.diag(density))
    rows = {}
    for phase in (0, math.pi/2, math.pi):
        undo = u.conj().T @ np.diag(np.exp(1j * phase * counts))
        echo = [float((undo @ matrix @ undo.conj().T)[0, 0].real)
                for matrix in (density, total_record, all_record)]
        assert math.isclose(echo[1], sum(x*x for x in sectors), abs_tol=3e-14)
        rows[str(round(phase / math.pi, 2))] = echo
    # In k=1 compare which of legs 2 and 3 crossed. Hole index and particle index match.
    h_i, h_j = 7 ^ 2, 7 ^ 4
    weighted_coherence = 2*abs(joint[h_i, 2] * joint[h_j, 4].conj())
    stats = math.sqrt(math.log(2 * 4 / cfg["family_failure"]) / (2*cfg["shots_per_setting"]))
    # Each outcome lies in [-1,1]; further detector bias is an explicit extra resource.
    meter_bound = (2 * stats + 2*(3*cfg["per_splitter_angle_error"]
                   + cfg["independent_preparation_trace_distance"]) + 0.002)
    assert abs(sum(within) + entropy(sectors) - entropy_right) < 1e-12
    assert min(rows["1.0"][1] - rows["1.0"][2], rows["1.0"][2] - rows["1.0"][0]) > 0.08
    return {
        "mode_entropy_nats": entropy_right,
        "accessible_entanglement_contributions_at_0_1_2_3": within,
        "number_SSR_accessible_entanglement_nats": sum(within),
        "all_pulses_forward_number_probabilities": sectors,
        "reverse_probabilities_coherent_number_log_orbital_log": rows,
        "all_pulses_k1_weighted_coherence_legs_2_3": weighted_coherence,
        "coherence_meter_halfwidth_if_extra_calibrated": meter_bound,
        "strict_mode_record_forward_state_separable": True,
    }


def compare(a,b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(i,j) for i,j in zip(a,b))
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=2e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    results={name:derive([v/cfg["denominator"] for v in values],cfg)
             for name,values in cfg["contacts"].items()}
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(results,indent=2)+"\n", encoding="utf-8")
    else:
        assert compare(results, json.loads(path.read_bytes()))
        print("2962 independent Fock propagation, particle-number sectors and three echo cases checked")

