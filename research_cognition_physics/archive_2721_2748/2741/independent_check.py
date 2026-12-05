"""Check the binary-ensemble obstruction and recoverable public sectors."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def entropy(rho):
    eig = np.linalg.eigvalsh(rho)
    pos = eig[eig > 1e-13]
    return float(-pos @ np.log(pos))


def hbin(x):
    return entropy(np.diag([x, 1-x]))


def projector(x):
    return np.outer(x, x.conj())


def sqrt_psd(matrix):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.conj().T


def trace_norm(matrix):
    return float(sum(np.linalg.svd(matrix, compute_uv=False)))


def evaluate():
    rng = np.random.default_rng(2741)
    eta = 0.6
    flip = (1 - math.sqrt(1-eta**2))/2
    z = np.diag([1.0,-1.0])

    def defect(rho):
        return entropy((1-flip)*rho + flip*z@rho@z) - entropy(rho)

    sigma = [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), z]
    extremes = [defect(projector(np.array([1,0]))),
                defect(projector(np.ones(2)/math.sqrt(2)))]
    assert np.allclose(extremes, [0,hbin(flip)])
    affine_error = hbin(flip)/2
    for _ in range(150):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        radius = rng.random()
        rho = (np.eye(2) + radius * sum(q*p for q,p in zip(n,sigma)))/2
        assert abs(defect(rho)-affine_error) <= affine_error + 1e-12
        assert abs(defect(rho)-defect(np.eye(2)-rho)) < 1e-12

    for _ in range(64):
        matrix = rng.normal(size=(6,2)) + 1j*rng.normal(size=(6,2))
        isometry, _ = np.linalg.qr(matrix)
        u = rng.normal(size=2) + 1j*rng.normal(size=2)
        u /= np.linalg.norm(u)
        v = np.array([-np.conj(u[1]),np.conj(u[0])])
        row_u = (isometry@u).reshape(3,2)
        row_v = (isometry@v).reshape(3,2)
        out_u, out_v = row_u @ row_u.conj().T, row_v @ row_v.conj().T
        f_root = trace_norm(sqrt_psd(out_u) @ sqrt_psd(out_v))
        env_cross = row_u.T @ row_v.conj()
        assert abs(f_root-trace_norm(env_cross)) < 1e-7
        chi = entropy((out_u+out_v)/2) - (entropy(out_u)+entropy(out_v))/2
        assert math.log(2)-chi + 1e-7 >= f_root**2/2
    # A single public sector bit, dephased toward a real record.
    public_mix = np.eye(2)/2
    coherent = projector(np.ones(2)/math.sqrt(2))
    assert np.allclose(np.diag(public_mix),np.diag(coherent))
    assert abs(entropy(np.diag(np.diag(coherent)))-entropy(coherent)-math.log(2)) < 1e-12
    erasure = 0.3
    # qutrit output block = input with probability 1-p, orthogonal flag otherwise.
    erasure_values = []
    for rho in [coherent,public_mix]:
        out = np.zeros((3,3), complex)
        out[:2,:2] = (1-erasure)*rho
        out[2,2] = erasure
        d = entropy(out)-entropy(rho)
        assert abs(d-hbin(erasure)+erasure*entropy(rho)) < 1e-12
        erasure_values.append(d)
    return {"round":2741,"orthogonal_pairs_with_random_Stinespring":64,
            "full_qubit_dephasing_eta":eta,
            "optimal_uniform_affine_error_nats":round(affine_error,10),
            "public_sector_coherence_loss_nats":round(math.log(2),10),
            "erasure_probability":erasure,
            "erasure_uniform_optimal_error_nats":round((max(erasure_values)-min(erasure_values))/2,10),
            "affine_error_implies_environment_cross_trace_norm_at_most": "2 sqrt(epsilon) [nats]"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if args.check:
        assert file.read_bytes()==raw
    else:
        file.write_bytes(raw)
    print("2741 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
