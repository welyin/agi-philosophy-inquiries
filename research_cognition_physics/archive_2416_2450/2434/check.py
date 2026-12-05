"""Track four spin addresses and the same paid quantum in two relative mechanical modes."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def swap(i, j):
    out = np.zeros((16, 16))
    for n in range(16):
        bits = list(f"{n:04b}")
        bits[i], bits[j] = bits[j], bits[i]
        out[int("".join(bits), 2), n] = 1
    return out


def pulse(permutation, angle):
    return np.cos(angle)*np.eye(len(permutation)) - 1j*np.sin(angle)*permutation


def marginal(vector, pair):
    rest = [i for i in range(4) if i not in pair]
    block = vector.reshape(2, 2, 2, 2).transpose(*pair, *rest).reshape(4, 4)
    return block @ block.conj().T


def read_rulers(psi, r):
    # Modes a,c use levels 0,1,2; level 2 is needed for the second moment of position.
    joint = np.zeros((3, 3, 16), dtype=complex)
    joint[1, 0] = r @ psi / np.sqrt(2)
    joint[0, 1] = psi / np.sqrt(2)
    position = np.diag(np.sqrt([1., 2.]), 1)
    position += position.T.copy()
    xa = np.einsum("il,ljk->ijk", position, joint)
    xc = np.einsum("jl,ilk->ijk", position, joint)
    prob = np.sum(abs(joint)**2, axis=2)
    assert np.allclose(prob[[1, 0], [0, 1]], 0.5)
    assert np.isclose(prob.sum(), 1)
    assert abs(np.vdot(joint, xa)) < 1e-12 and abs(np.vdot(joint, xc)) < 1e-12
    return np.vdot(xa, xc).real, np.vdot(xa-xc, xa-xc).real


def compute():
    pairs = list(combinations(range(4), 2))
    swaps = {pair:swap(*pair) for pair in pairs}
    p, r = swaps[0,1], swaps[1,2]
    h = sum(np.eye(16)-s for s in swaps.values()) / 2
    energy, basis = np.linalg.eigh(h)
    singlet_basis = basis[:, np.isclose(energy, 3)]
    assert singlet_basis.shape[1] == 2
    singlet = np.array([0.,1.,-1.,0.]) / np.sqrt(2)
    seed = np.kron(singlet, singlet)
    preps = [pulse(r, sign*np.pi/4) @ seed for sign in (1,-1)]
    assert all(np.allclose(marginal(preps[0], pair), marginal(preps[1], pair)) for pair in pairs)
    rows = []
    for sign, psi in zip((1,-1), preps):
        assert np.allclose(h@psi, 3*psi)
        challenged = pulse(p, np.pi/4) @ psi
        correlation, variance = read_rulers(challenged, r)
        assert np.isclose(correlation, 1/8-sign*3/4)
        assert np.isclose(variance, 4-2*correlation)
        rows.append({"preparation_sign":sign, "spin_energy_in_gaps":3,
                     "each_ruler_one_quantum_probability":"1/2",
                     "displacement_correlation":round(correlation,6),
                     "relative_displacement_second_moment":round(variance,6)})
    def project(op):
        return singlet_basis.conj().T @ op @ singlet_basis
    z_op = project(p)
    r_op = project(r)
    x_op = (2*r_op + z_op)/np.sqrt(3)
    y_op = 1j*(z_op@r_op - r_op@z_op)/np.sqrt(3)
    assert np.allclose(z_op@r_op@z_op, -z_op-r_op)
    trajectory = pulse(r_op, .61) @ pulse(z_op, -.23) @ pulse(r_op, .37)
    rng = np.random.default_rng(2434)
    for _ in range(32):
        m = rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2))
        rho = m @ m.conj().T
        rho /= rho.trace()
        def expect(op):
            return np.trace(rho @ op).real
        z = expect(z_op)
        x = (2*expect(r_op) + z)/np.sqrt(3)
        trial = pulse(z_op, np.pi/4)
        y = (2*expect(trial.conj().T @ r_op @ trial) + z)/np.sqrt(3)
        inferred = (np.eye(2) + x*x_op + y*y_op + z*z_op)/2
        assert np.allclose(rho, inferred)
        holdout = trajectory.conj().T @ z_op @ trajectory
        assert np.isclose(expect(holdout), np.trace(inferred @ holdout).real)
    return {"round":2434,"static_pair_matrices_compared":len(pairs),
            "fixed_total_ruler_excitation":1,"two_cases":rows,
            "independent_mixed_states_for_tomography_identity":32}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("results.json")
    data = (json.dumps(compute(), ensure_ascii=False, indent=2) + "\n").encode()
    if args.check or target.exists():
        assert target.read_bytes() == data
    else:
        target.write_bytes(data)
    print("2434 primary", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
