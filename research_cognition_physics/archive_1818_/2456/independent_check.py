"""Reconstruct squared minors using one-body marginals on the pair graph."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def geometry(n):
    if n == 5:
        pivot = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    else:
        pivot = [(0, 1), (1, 2), (0, 2)] + [(j-1, j) for j in range(3, n)]
    edges = pivot + [pair for pair in itertools.combinations(range(n), 2) if pair not in pivot]
    B = np.array([[int(i in pair) for pair in edges] for i in range(n)], dtype=float)
    m, f = len(edges), len(edges)-n
    L = np.vstack((np.linalg.inv(B[:, :n]), np.zeros((f, n))))
    H = (np.eye(m)-L @ B)[:, n:]
    assert np.allclose(B @ L, np.eye(n)) and np.allclose(B @ H, 0)
    return edges, B, L, H


def pair_tables(U, edges):
    Q = np.zeros((len(edges), len(edges)))
    C = np.zeros_like(Q)
    for i, (x, y) in enumerate(edges):
        for j, (a, b) in enumerate(edges):
            direct, exchange = U[x,a]*U[y,b], U[x,b]*U[y,a]
            Q[i,j] = abs(direct-exchange)**2
            C[i,j] = abs(direct+exchange)**2
    return Q, C


def rebuild(P, block, edges, B, L, H):
    n = len(P)
    Qff = np.zeros_like(block)
    for i, (x, y) in enumerate(edges[n:]):
        for j, (a, b) in enumerate(edges[n:]):
            Qff[i,j] = 2*(P[x,a]*P[y,b]+P[x,b]*P[y,a])-block[i,j]
    A = np.eye(len(edges))-L @ B
    return L @ P @ B + A @ B.T @ P @ L.T + H @ Qff @ H.T


def infinity(A):
    return float(np.max(np.sum(abs(A), axis=1)))


def hadamard(phase):
    z = np.exp(1j*phase)
    U = np.eye(5, dtype=complex)
    U[:4,:4] = .5*np.array([[1,1,1,1],[1,z,-1,-z],[1,-1,1,-1],[1,-z,-1,z]])
    return U


def run():
    rng = np.random.default_rng(2456)
    rows = []
    for n in (3, 4, 5):
        edges, B, L, H = geometry(n)
        f, m = len(edges)-n, len(edges)
        for _ in range(20):
            U, _ = np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
            P = abs(U)**2
            Q, C = pair_tables(U, edges)
            assert np.allclose(B @ Q, P @ B, atol=2e-14, rtol=0)
            assert np.allclose(Q @ B.T, B.T @ P, atol=2e-14, rtol=0)
            found = rebuild(P, C[n:,n:], edges, B, L, H)
            assert np.max(abs(found-Q)) < 2e-14
            # Bound for separate errors in single-particle and coincidence probabilities.
            dP, dC = rng.uniform(-1,1,(n,n))*1e-4, rng.uniform(-1,1,(f,f))*1e-4
            clippedP = np.clip(P+dP,0,1)
            err = np.max(abs(rebuild(clippedP, C[n:,n:]+dC, edges, B, L, H)-Q))
            h, ell = infinity(H), infinity(L)
            coefP, coefC = 2*ell*(1+h)+8*h*h, h*h
            assert err <= 1e-4*(coefP+coefC)+1e-14
        rows.append(dict(n=n, all_pair_probabilities=m*m, measured_pair_probabilities=f*f,
                         tagged_two_particle_inputs=f, measured_pairs=[list(edge) for edge in edges[n:]],
                         pivot_determinant=round(np.linalg.det(B[:,:n])),
                         supnorm_error_for_singles=coefP, supnorm_error_for_coincidences=coefC))
    n, occupation = 5, 2/5
    single = occupation/(1+occupation)**(n+1)
    pair = occupation**2/(1+occupation)**(n+2)
    alpha, eps = .05, .001
    Lmin = math.ceil(math.log(200/alpha)/(2*eps*eps))
    Mmin = math.ceil(max(2*Lmin/pair, 8*math.log(20/alpha)/pair))
    p, c = rows[-1]["supnorm_error_for_singles"], rows[-1]["supnorm_error_for_coincidences"]
    U1, U2 = hadamard(0), hadamard(np.pi)
    assert np.allclose(abs(U1)**2, abs(U2)**2)
    Q1, C1 = pair_tables(U1, edges)
    Q2, C2 = pair_tables(U2, edges)
    k = edges.index((0,3))
    assert k >= n and np.allclose([C1[k,k], C2[k,k], Q1[k,k], Q2[k,k]], [.25,0,0,.25])
    r = occupation/(1+occupation)
    tighter = 1e-5
    eta = 25*(r+r**4)*tighter+100*(r**2+r**3)*(p+c)*tighter
    numerator = (1-r)**5
    assert 0 < eta < numerator
    return dict(order="zero-based ports; rows output pairs, columns input pairs", fits=rows,
                equal_thermal_occupations=occupation, probability_per_single_tag=round(single,12),
                probability_per_pair_tag=round(pair,12), retained_pair_frequency=round(5*pair,12),
                all_startups_bound=dict(alpha=alpha, eps=eps, min_tag_count=Lmin,
                                        launches=Mmin, all_squared_minor_error=round((p+c)*eps,8)),
                uniform_characteristic_bound=dict(single_and_pair_tolerance=tighter,
                    vacuum_probability=round(numerator,12), absolute_determinant_error=round(eta,12),
                    absolute_characteristic_error=round(eta/(numerator-eta),12)),
                same_singles_different_pair=dict(pair=[0,3], probabilities=[.25,0.],
                                               squared_minors=[0.,.25]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    path = Path(__file__).with_name("independent_results.json")
    raw = (json.dumps(result,indent=2)+"\n").encode()
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
