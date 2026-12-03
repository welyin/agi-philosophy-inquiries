"""Trace a pair of physically returned records through the two-root parity meter."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)


def rounded(number):
    return round(float(number), 12)


def calculate():
    old = runpy.run_path(str(HERE.parent / "2009" / "independent_check.py"))
    leaf, _, _ = old["prepared_leaf_pairs"](1)
    one = old["block"](leaf, 1)
    prep = np.kron(one, one)
    q = 3 / 8
    equal(np.linalg.norm(prep)**2, q*q)
    omega = np.exp(2j*np.pi/3)
    address = np.diag([1, omega, omega**2])
    twist = np.kron(address, address)
    swap = np.eye(9).reshape(3, 3, 3, 3).transpose(1, 0, 2, 3).reshape(9, 9)
    sectors = [(np.eye(9) + sign*swap)/2 for sign in (1, -1)]
    x = np.array([[0., 1.], [1., 0.]])
    z1 = np.kron(np.diag([1., -1.]), np.eye(2))
    xx = np.kron(x, x)
    pm = [(np.eye(4) + sign*xx)/2 for sign in (1, -1)]
    bell = [np.array([1., 0., 0., sign])/np.sqrt(2) for sign in (1, -1)]
    code = sum(np.outer(b, b) for b in bell)
    for b in bell:
        t = b.reshape(2, 2)
        equal(t @ t.T, np.eye(2)/2)
        equal(t.T @ t, np.eye(2)/2)
    equal(z1 @ bell[0], bell[1])
    for i in range(2):
        for j in range(2):
            probe = np.eye(2)[:, i, None] @ np.eye(2)[j, None, :]
            for product in (np.kron(probe, np.eye(2)/2), np.kron(np.eye(2)/2, probe)):
                equal(np.trace(pm[1] @ product), np.trace(probe)/2)
    interaction = np.kron(pm[0], np.eye(9)) + np.kron(pm[1], twist)
    equal(interaction.conj().T @ interaction, np.eye(36))
    equal(np.linalg.matrix_power(interaction, 3), np.eye(36))
    rotate = (np.eye(4)-1j*z1)/np.sqrt(2)
    program = rotate.conj().T @ bell[0]
    equal(rotate @ program, bell[0])
    equal(code @ rotate, rotate @ code)
    equal(np.kron(code, np.eye(9)) @ interaction, interaction @ np.kron(code, np.eye(9)))

    def send(page, business, calls):
        # Last index holds the two untouched original partners.
        current = np.einsum("m,ar->mar", page, business).reshape(36, 9)
        for _ in range(calls):
            current = interaction @ current
        return current.reshape(4, 9, 9)

    def clicks(after):
        # Actual inverse word returns on the original two source packets.
        overlaps = np.einsum("ar,mar->m", prep.conj(), after)
        return np.linalg.norm(overlaps)**2

    result = {}
    for label, sector in zip(("symmetric", "antisymmetric"), sectors):
        business = sector @ prep
        ps = np.trace(sector)/9
        equal(twist @ sector, sector @ twist)
        equal(np.trace(twist @ sector), 0)
        equal(np.vdot(business, twist @ business), 0)
        full = q**4*ps**2
        single = [clicks(send(b, business, 1)) for b in bell]
        equal(single, [full, 0])
        # One real unread duplicate made after the first device call. Since W
        # and its spectral flag commute, project each branch at the entrance.
        programs = ([program], [p @ program for p in pm])
        returns = []
        for pages in programs:
            prob = 0.
            for page in pages:
                first = send(page, business, 3)
                rotated = np.einsum("ij,jar->iar", rotate, first).reshape(36, 9)
                final = (interaction @ rotated).reshape(4, 9, 9)
                prob += clicks(final)
            returns.append(prob)
        equal(returns, [full, full/2])
        # With an imperfect unread record the real part of the memory
        # coherence controls this particular fourth-call count.
        partial_visibility = []
        for eta in (0., .4, 1.):
            hidden = [np.array([1., 0.]), np.array([eta, np.sqrt(1-eta**2)])]
            amp = np.zeros((2, 4), complex)
            for proj, mark in zip(pm, hidden):
                after = send(proj @ program, business, 3)
                rotated = np.einsum("ij,jar->iar", rotate, after).reshape(36, 9)
                final = (interaction @ rotated).reshape(4, 9, 9)
                amp += np.outer(mark, np.einsum("ar,mar->m", prep.conj(), final))
            actual = np.linalg.norm(amp)**2
            equal(actual, full*(1+eta)/2)
            partial_visibility.append(rounded(actual))
        result[label] = {
            "raw_static_bell_plus_minus": [rounded(y) for y in single],
            "raw_four_contacts_coherent_and_copied": [rounded(y) for y in returns],
            "raw_four_contacts_marker_overlap_0_04_1": partial_visibility,
        }
    return {"one_root_full_acceptance": q, "two_root_entry": q*q,
            "two_equal_sign_labels_work_pairs_per_four_calls": [[2, 0], [0, 2]],
            "measurement_calls_without_new_root": 4,
            "independent_replacement_with_other_port_mixed_p_minus": .5,
            "faithful_full_four_states_min_weight": .25,
            "faithful_verified_repetition_code_min_weight": .5,
            "worst_error_bound_ratio_code_to_full_fixed_loss": rounded(1/np.sqrt(2)),
            "per_two_ready_roots": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate()
    path = HERE / "independent_results.json"
    payload = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == results
    else:
        path.write_text(payload, encoding="utf-8")
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
