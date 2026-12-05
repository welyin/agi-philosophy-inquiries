"""Independent Bell-branch effects, alternate common probe menus and docking tests."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
SIGMA = np.array([X, Y, Z])
SINGLET = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2)
BELL = I.reshape(-1) / np.sqrt(2)


def born(effect, state):
    return float(np.trace(effect @ state).real)


def su2(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return q[0] * I + 1j * np.einsum("k,kij->ij", q[1:], SIGMA)


def teleport(flag, gate):
    bra = (np.kron(I, flag) @ BELL).reshape(2, 2).conj()
    prep = (np.kron(I, gate) @ BELL).reshape(2, 2)
    return (bra @ prep).T


def local_address_effect(axis, outcome):
    return (I + outcome * np.einsum("k,kij->ij", axis, SIGMA)) / 2


def meeting(u, v, axes, weights, visibility):
    rho = visibility*np.outer(SINGLET, SINGLET.conj())+(1-visibility)*np.eye(4)/4
    joint = np.kron(teleport(I, u), teleport(I, v))
    arrived = joint @ rho @ joint.conj().T
    fine = np.zeros((2, 2))
    for n, weight in zip(axes, weights):
        for j, x in enumerate([1, -1]):
            for k, y in enumerate([1, -1]):
                projector = np.kron(local_address_effect(n, x), local_address_effect(n, y))
                fine[j, k] += weight * born(projector, arrived)
    return float(fine[0, 1]+fine[1, 0]), fine


def compute():
    rng = np.random.default_rng(4972)
    tetra = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(3)
    menus = [(np.eye(3), np.full(3, 1/3)), (tetra, np.full(4, 1/4))]
    max_probability = max_flag = max_distance = 0.
    min_event = 1.
    for _ in range(17):
        u, v = su2(rng), su2(rng)
        c = abs(np.trace(u.conj().T @ v))/2
        for flag in [I, X, Y, Z]:
            k = teleport(flag, u)
            max_flag = max(max_flag, np.linalg.norm(k.conj().T@k-I/4))
        for vis in [0., .38, 1.]:
            predicted = (1+vis*(4*c*c-1)/3)/32
            for axes, weights in menus:
                actual, fine = meeting(u, v, axes, weights, vis)
                assert np.allclose(fine.sum(axis=0), np.full(2, 1/32))
                max_probability = max(max_probability, abs(predicted-actual))
                min_event = min(min_event, actual)
                if vis == 1:
                    max_distance = max(max_distance, abs((1-c*c)/16 - 1.5*(1/16-actual)))

    # A common but anisotropic menu preserves every identity calibration.
    anis = ([np.array([0, 0, 1])], [1.])
    zz, _ = meeting(I, 1j*Z, *anis, 1.)
    xx, _ = meeting(I, 1j*X, *anis, 1.)
    uu, _ = meeting(I, I, *anis, 1.)
    assert np.allclose((zz, xx, uu), (1/16, 0, 1/16))

    # Implementation: downstream stationary occupied cells trigger only on both
    # occupations in the same cell; a fair hidden bit fixes one-body marginals.
    _, station = meeting(su2(rng), su2(rng), *menus[0], 1.)
    joint_slots = np.zeros((2, 4, 4))
    for mode in range(2):
        for s1 in range(2):
            for s2 in range(2):
                for bit in range(2):
                    joint_slots[mode, 2*s1+bit, 2*(1-s2)+(bit ^ mode)] += station[s1, s2]/2
    aligned, offset = map(np.trace, joint_slots)
    assert aligned > 0 and offset == 0
    assert np.allclose(joint_slots[0].sum(0), joint_slots[1].sum(0))
    assert np.allclose(joint_slots[0].sum(1), joint_slots[1].sum(1))
    assert np.allclose(joint_slots[0].reshape(2,2,2,2).sum((1,3)),
                       joint_slots[1].reshape(2,2,2,2).sum((1,3)))

    # The event Kraus performs the identity on the entire unknown material and
    # its passive entangled partners. The scalar weight remains measurable.
    data = rng.normal(size=16)+1j*rng.normal(size=16)
    data /= np.linalg.norm(data)
    old = np.outer(data, data.conj())
    marked = np.zeros((16,16), dtype=complex)
    for weight in np.diag(joint_slots[0]):
        marked += np.sqrt(max(weight,0))*np.eye(16) @ old @ (np.sqrt(max(weight,0))*np.eye(16))
    partner_error = np.linalg.norm(marked/aligned - old)
    assert max(max_probability, max_flag, max_distance, partner_error) < 1e-12
    return {"round":2697,"independent_pairs":17,"address_visibility":[0,.38,1],
            "isotropic_menus":["orthogonal triad","regular tetrahedral frame"],
            "max_born_error_12dp":round(float(max_probability),12),
            "max_teleport_flag_effect_error_12dp":round(float(max_flag),12),
            "max_distance_square_error_12dp":round(float(max_distance),12),
            "nonisotropic_same_single_axis_pi_gates":{"Z":round(zz,8),"X":round(xx,8),"anchor":round(uu,8)},
            "aligned_contact":round(float(aligned),10),"opposite_slot_contact":float(offset),
            "partner_error_12dp":round(float(partner_error),12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    path = Path(__file__).with_name("independent_results.json")
    result = compute()
    if check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("2697 independent PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
