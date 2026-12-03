"""Physical swaps on six named spins, an echo, and a three-port interference test."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def tensor(states):
    result = np.array([1])
    for state in states:
        result = np.kron(result, state)
    return result


def physical_basis():
    s = np.array([0, 1, -1, 0]) / np.sqrt(2.)
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    t = [(np.kron(p, np.eye(2)) - np.kron(np.eye(2), p)) @ s / 2 for p in paulis]
    cols = [tensor([s]*3)]
    for k in range(3):
        cols.append(sum(tensor([s if j == k else a for j in range(3)]) for a in t) / np.sqrt(3.))
    def parity(word):
        return (-1)**sum(word[i] > word[j] for i in range(3) for j in range(i+1, 3))
    cols.append(sum(parity(w)*tensor([t[i] for i in w]) for w in permutations(range(3))) / np.sqrt(6.))
    code = np.column_stack(cols)
    np.testing.assert_allclose(code.conj().T @ code, np.eye(5), atol=2e-14)
    for p in paulis:
        total = sum(tensor([p if i == j else np.eye(2) for j in range(6)]) for i in range(6))/2
        np.testing.assert_allclose(total @ code, 0., atol=1e-14)
    return code


def unitary(h, t):
    vals, basis = np.linalg.eigh(h)
    return (basis*np.exp(-1j*t*vals)) @ basis.conj().T


def traceless_lie_dimension(controls):
    """Real span of Hermitian controls and i times their commutators."""
    n = len(controls[0])
    span = []
    def add(h):
        h = h - np.trace(h)*np.eye(n)/n
        for old in span:
            h = h - np.vdot(old, h).real*old
        norm = np.linalg.norm(h)
        if norm > 1e-9:
            span.append(h/norm)
    for h in controls:
        add(h)
    for left, h in enumerate(span):
        for j in range(left):
            other = span[j]
            add(1j*(h@other-other@h))
    return len(span)


def run():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    code = physical_basis()
    pairs = [[v-1 for v in pair] for pair in cfg["active_pairs"]]
    def restricted_swap(a, b):
        permutation = np.eye(64).reshape((2,)*6+(64,)).swapaxes(a, b).reshape(64, 64)
        small = code.conj().T @ permutation @ code
        np.testing.assert_allclose(permutation @ code, code @ small, atol=1e-14)
        return small
    singlet = [(np.eye(5)-restricted_swap(a, b))/2 for a, b in pairs]
    def contact(i, j):
        return [((-1)**(u+v))*restricted_swap(a, b)/2
                for u, a in enumerate(pairs[i]) for v, b in enumerate(pairs[j])]
    def mix(i, j, t, slices=None):
        terms = contact(i, j)
        half = unitary(sum(terms), t/2)
        if slices:
            step = np.eye(5, dtype=complex)
            for h in terms:
                step = unitary(h, t/(2*slices)) @ step
            half = np.linalg.matrix_power(step, slices)
        d = unitary(singlet[i]+singlet[j], -np.pi/2)
        return d @ half @ d.conj().T @ half
    vac = np.eye(5)[:, 0]
    basis = np.eye(5)[:, 1:4]
    for i, j in ((0, 1), (1, 2), (0, 2)):
        k = 3-i-j
        target = np.outer(basis[:, i], basis[:, j])
        side = np.outer(basis[:, k], vac)
        np.testing.assert_allclose(sum(contact(i, j)),
                                   target+target.T+np.sqrt(3)*(side+side.T), atol=2e-14)
        for t in (.19, cfg["control_angle"], 1.23):
            np.testing.assert_allclose(mix(i, j, t), unitary(target+target.T, t), atol=3e-14)
    init = unitary(sum(contact(1, 2)), np.pi/(2*np.sqrt(3)))
    np.testing.assert_allclose(init @ vac, -1j*basis[:, 0], atol=3e-14)
    three = mix(1, 2, np.pi/4) @ mix(0, 1, np.arccos(1/np.sqrt(3)))
    psi = three @ basis[:, 0]
    np.testing.assert_allclose(abs(psi[1:4])**2, np.ones(3)/3, atol=1e-14)
    phase = 2*np.pi/3
    twist = unitary(singlet[1]-singlet[2], -phase)
    center = unitary(singlet[0]+singlet[1]-2*singlet[2], -phase)
    np.testing.assert_allclose(center @ basis, np.exp(1j*phase)*basis, atol=2e-14)
    np.testing.assert_allclose(center @ vac, vac, atol=2e-14)
    ref = unitary(sum(contact(1, 2)), np.pi/(4*np.sqrt(3))) @ vac
    vals = [abs(np.vdot(psi, op@psi))**2 for op in (np.eye(5), twist, center)]
    dephased = np.diag(abs(psi)**2)
    mix_prob = float(np.vdot(psi, twist@dephased@twist.conj().T@psi).real)
    np.testing.assert_allclose([*vals, mix_prob, abs(np.vdot(ref, center@ref))**2],
                               [1, 0, 1, 1/3, 1/4], atol=2e-14)
    angle = cfg["control_angle"]
    exact = mix(0, 1, angle)
    tests = []
    for m in cfg["sequential_half_pulse_slices"]:
        product = mix(0, 1, angle, m)
        error = np.linalg.norm(product-exact, 2)
        leak = np.linalg.norm((np.eye(5)-basis@basis.T) @ product @ basis, 2)**2
        bound = angle**2/(2*m)
        assert error <= bound+1e-12 and leak <= bound**2+1e-12
        tests.append({"slices": m, "operator_error": round(float(error), 11),
                      "worst_code_leakage": round(float(leak), 11), "bound": round(float(bound), 11)})
    # Old four-leaf odd complement word, in its registered sign basis; add two real spins.
    old = np.column_stack([(np.eye(16)[:, j]-np.eye(16)[:, 15-j])/np.sqrt(2)
                           for j in (12, 10, 9)])
    small_s = np.array([0, 1, -1, 0])/np.sqrt(2)
    triplets = [np.array([1, 0, 0, 0]), np.array([0, 1, 1, 0])/np.sqrt(2), np.array([0, 0, 0, 1])]
    old_map = [code.conj().T @ np.kron(old, z[:, None]) for z in [small_s, *triplets]]
    np.testing.assert_allclose([a.conj().T@a for a in old_map],
                               [np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3)/3, np.zeros((3, 3))],
                               atol=2e-14)
    old_m = np.array([2-int(w//4).bit_count() for w in range(64)])
    m2 = code.conj().T @ ((old_m**2)[:, None]*code)
    np.testing.assert_allclose(np.linalg.eigvalsh(m2), [0, 0, 2/3, 2/3, 2/3], atol=2e-14)
    admissible_dimensions = [5-np.linalg.matrix_rank((old_m-m)[:, None]*code, tol=1e-10)
                             for m in (-2, -1, 0, 1, 2)]
    assert admissible_dimensions == [0, 0, 2, 0, 0]
    # (s_1+s_2).(s_5-s_6), written entirely as physical two-site exchanges.
    bridge = sum(((-1)**v)*restricted_swap(a, b)/2 for a in pairs[0] for v, b in enumerate(pairs[2]))
    np.testing.assert_allclose(abs(bridge[3, 4]), np.sqrt(2), atol=2e-14)
    recode = unitary(bridge, np.pi/(2*np.sqrt(2)))
    received = np.sqrt(3)*basis.conj().T @ recode @ old_map[2]
    np.testing.assert_allclose(received.conj().T@received, np.eye(3), atol=2e-14)
    # Two ancillary triplets prepared in a true joint singlet. The remote pair is kept.
    tt = (np.kron(triplets[0], triplets[2])-np.kron(triplets[1], triplets[1])
          +np.kron(triplets[2], triplets[0]))/np.sqrt(3)
    raw = np.kron(old, tt[:, None]).reshape(64, 4, 3)
    remote = np.einsum("sc,sri->cri", code.conj(), raw)
    after = np.einsum("dc,cri->dri", basis.conj().T @ recode, remote)
    np.testing.assert_allclose(after, -np.einsum("ai,r->ari", received, triplets[1])/3, atol=2e-14)
    raw_controls = [sum(contact(i, j)) for i, j in ((0, 1), (1, 2), (0, 2))]
    dim3 = traceless_lie_dimension([basis.T @ h @ basis for h in [*singlet, *raw_controls]])
    dim5 = traceless_lie_dimension([*singlet, *raw_controls, bridge])
    assert (dim3, dim5) == (8, 24)
    return {"physical_dimension": 64, "singlet_dimension": 5, "encoded_dimension": 3,
            "one_material_supply": cfg["one_ready_set_probability"],
            "blind_return_probabilities_identity_twist_center": [round(float(p), 12) for p in vals],
            "dephased_three_path_twist_return": round(mix_prob, 12),
            "interference_with_three_singlets_center_return": round(float(abs(np.vdot(ref, center@ref))**2), 12),
            "sequential_control": tests, "old_code_to_new_success": {"extra_singlet_only": 0,
                "direct_aligned_triplet": round(1/3, 12), "one_of_two_entangled_triplets": round(1/9, 12)},
            "old_code_port_overlap_after_verified_recode": np.round(abs(received)**2, 12).tolist(),
            "traceless_control_dimensions_three_port_and_complete_singlet": [dim3, dim5],
            "six_singlet_dimensions_with_old_charge_fixed_at_m_minus_two_to_two":
                [int(d) for d in admissible_dimensions]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if parser.parse_args().check:
        if data != path.read_bytes():
            raise SystemExit("Six-spin interference or control budget changed")
    else:
        path.write_bytes(data)
    print("2283", sha256(data).hexdigest()[:12])
