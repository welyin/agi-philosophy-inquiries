"""Rebuild the actual exchange, released numbers, partner and stabilizer readouts."""
import argparse
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-13, rtol=0)


def clean(value):
    return round(float(value), 12)


def permute_word(word, pair):
    i, j = pair
    return tuple(sorted(j if k == i else i if k == j else k for k in word))


def tensor(*factors):
    total = np.ones((1, 1))
    for f in factors:
        total = np.kron(total, f)
    return total


def ch_state(gates):
    vectors = [v.reshape(-1)/2 for v in gates]
    return sum(np.outer(v,v.conj()) for v in vectors)


def metrics(gates, target):
    measured = ch_state(gates)
    ideal = ch_state([target])
    close(np.trace(measured), 1)
    f = np.trace(ideal @ measured).real
    distance = np.sum(abs(np.linalg.eigvalsh(ideal-measured)))/2
    return clean(f), clean(distance)


def calculate():
    basis = list(combinations(range(4), 2))
    identity = np.eye(len(basis))
    encoded = [basis.index((x,2+y)) for x,y in product(range(2), repeat=2)]
    W = identity[:, encoded]
    P = W @ W.T
    no = identity-P

    def swap(edge):
        return identity[:, [basis.index(permute_word(b,edge)) for b in basis]]

    S, Xb = swap(CFG["contact"]), swap(CFG["interchange_B"])
    ang = np.pi*CFG["angle_in_pi"]
    G = np.exp(1j*ang)*(np.cos(ang)*identity-1j*np.sin(ang)*S)
    close(G @ G, S)
    close(np.linalg.matrix_power(G,3), G.conj().T)
    A = P @ G @ W
    F1 = no @ G @ W
    middle = G.conj().T @ Xb @ A
    ok = W.T @ Xb @ P @ middle
    # Observe local counts before undoing the unchanged B labels.
    fail2 = no @ middle
    returned = [W.T @ S @ F1, W.T @ Xb @ S @ fail2]
    even = np.diag([1,0,0,1])
    odd = np.eye(4)-even
    U = even+1j*odd
    a = (1+1j)/2
    close(ok, a.conjugate()*U)
    close(returned[0], a.conjugate()*odd)
    close(returned[1], a*even)
    fine = []
    for count in (0,2):
        number = np.diag([int(sum(k<2 for k in word)==count) for word in basis])
        fine.extend([W.T @ S @ number @ F1, W.T @ Xb @ S @ number @ fail2])
    assert all(np.linalg.matrix_rank(gate, tol=1e-10)==1 for gate in fine)
    for guards in (returned,fine):
        close(sum(gate.conj().T @ gate for gate in [ok,*guards]), np.eye(4))

    # Unresolved/fully resolved collision records and label erasure competitor.
    coarse_m = metrics([ok,*returned], U)
    fine_m = metrics([ok,*fine], U)
    close(coarse_m, [.75,.25])
    close(fine_m, [.625,.375])
    I = np.eye(2)
    X = np.array([[0,1],[1,0]])
    Y = np.array([[0,-1j],[1j,0]])
    Z = np.diag([1,-1])
    # Vectorization order D_A,D_B,R_A,R_B.
    checks = [tensor(Y,Z,X,I), tensor(Z,Y,I,X), tensor(Z,I,Z,I), tensor(I,Z,I,Z)]
    vector = U.reshape(-1)/2
    ideal = np.outer(vector,vector.conj())
    deph = ch_state([U @ even,U @ odd])
    probes = [tensor(X,X,X,X), *checks[:2]]
    observed = [[clean(np.trace(h @ state).real) for h in checks] for state in [ideal,deph]]
    close(observed, [[1,1,1,1],[0,0,1,1]])
    misset = CFG["opposite_angle_error_rad"]
    split = [np.cos(ang-sign*misset)**2 for sign in (1,-1)]
    close(sum(split)/2, 0.5)
    return {
        "two_ready_inputs_probability": clean(np.trace(ok.conj().T @ ok).real/4),
        "first_screen_min_singular_value_squared": clean(min(np.linalg.svd(A, compute_uv=False))**2),
        "outcome_probabilities_on_two_local_Bell_probes":
            [clean(np.trace(g.conj().T @ g).real/4) for g in [ok,*returned]],
        "optimal_all_returns_entanglement_fidelity_and_half_diamond_coarse": coarse_m,
        "optimal_all_returns_entanglement_fidelity_and_half_diamond_local_fine": fine_m,
        "heralded_stabilizers_coherent_or_parity_leak": observed,
        "opposite_angle_error_even_odd_success_and_normalized_Choi_fidelity":
            [clean(x) for x in [*split, np.cos(misset)**2]],
        "all_return_XXXX_and_two_directed_checks_coarse_or_fine":
            [[clean(np.trace(h @ ch_state([ok,*fs])).real) for h in probes]
             for fs in (returned,fine)],
        "one_ready_root_four_C_pairs_both_local_Bell_data_and_gate_success": "1/8",
        "fixed_local_half_pulses_plus_contact_half_pulses_on_success": [4,4]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2)+"\n").encode()
    dest = HERE/"results.json"
    if args.check:
        if data != dest.read_bytes():
            raise SystemExit("The physical exchange results changed")
    else:
        dest.write_bytes(data)
    print("2037 main",sha256(data).hexdigest()[:12])
