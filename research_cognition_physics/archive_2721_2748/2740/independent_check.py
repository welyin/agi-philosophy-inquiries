"""Independent product-basis and projector tests of the two-end transfer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 3
W = np.exp(2j*np.pi/D)
I = np.eye(D)
Z = np.diag(W**np.arange(D))
X = np.roll(I, 1, axis=0)


def tensor(*operators):
    out = np.array([1.])
    for operator in operators:
        out = np.kron(out, operator)
    return out


def failures(psi):
    checks = [(X.conj(), I, X, I), (Z.conj(), I, Z, I),
              (I, X, I, X.conj()), (I, Z, I, Z.conj())]
    rates = []
    for terms in checks:
        op = tensor(*terms)
        success = (np.eye(D**4) + op + op @ op)/3
        assert np.allclose(success, success.conj().T)
        rates.append(float(1-np.vdot(psi, success @ psi).real))
    return np.maximum(rates, 0)


def run():
    psi = np.zeros((D,D,D,D), complex)  # partner, arrived cargo, left edge, right edge
    bare = np.zeros_like(psi)
    for a in range(D):
        for b in range(D):
            psi[a,b,a,b] = 1/D
        bare[a,a,0,0] = 1/np.sqrt(D)
    matrix = psi.reshape(D**2, -1)
    assert np.allclose(matrix @ matrix.conj().T, np.eye(9)/9)
    good = failures(psi.ravel())
    bad = failures(bare.ravel())
    assert max(good)<1e-12 and np.allclose(bad, 2/3)

    # Decode an unknown complex old-partner state by contracting the receiving Bell pair.
    rng = np.random.default_rng(82740)
    old = rng.normal(size=(5, D))+1j*rng.normal(size=(5, D))
    old /= np.linalg.norm(old)
    encoded = np.einsum("ai,bj->abij", old, I/np.sqrt(D))
    decoded = np.einsum("abij,bj->ai", encoded, I/np.sqrt(D))
    assert np.allclose(decoded, old)
    # Complementary guesses: enumerate all nine guesses by an eigensolver.
    fourier = (W**np.outer(np.arange(D), np.arange(D)))/np.sqrt(D)
    best = []
    for z in I.T:
        for x in fourier.T:
            best.append(np.linalg.eigvalsh(np.outer(z,z)+np.outer(x,x.conj()))[-1])
    assert np.allclose(best, 1+1/np.sqrt(3))

    # Rank-r uniform subspaces saturate the lower distance to the nine-level uniform state.
    rank_floor = []
    for r in range(1,10):
        dist = sum(abs(np.array([1/r]*r + [0.]*(9-r))-1/9))/2
        assert np.isclose(dist, 1-r/9)
        rank_floor.append(round(float(dist), 8))
    error = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))["error_per_setting"]
    certified = (8/3)*np.sqrt(3*error)
    assert certified < 1/9 and np.isclose((8/3)*np.sqrt(3/1728),1/9)
    return {"round":2740, "gauss_failure_encoded":np.round(good,8).tolist(),
            "gauss_failure_bare":np.round(bad,8).tolist(),
            "bare_partner_state_rank":int(np.linalg.matrix_rank(matrix)),
            "old_partner_fidelity_after_inverse":round(float(abs(np.vdot(old,decoded))**2),8),
            "two_basis_classical_min_error_sum":round(float(2-max(best)),8),
            "rank_r_trace_distance_floor":rank_floor, "tested_error":error,
            "worst_trace_distance_upper":round(float(certified),8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        assert target.read_bytes()==payload
    else:
        target.write_bytes(payload)
    print("2740 independent",hashlib.sha256(payload).hexdigest()[:12])
