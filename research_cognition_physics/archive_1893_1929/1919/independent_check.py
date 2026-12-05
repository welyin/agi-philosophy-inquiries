"""Recover populations of a bounded stationary cavity using both directions of one birth sideband."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def laguerre(n, alpha, x):
    return sum(math.comb(n+alpha, n-j)*(-x)**j/math.factorial(j) for j in range(n+1))


def kernel(n, k, x):
    return math.exp(-x) * x**k * math.factorial(n)/math.factorial(n+k)*laguerre(n,k,x)**2


def compute():
    cutoff, r, x = 4, 0.5, 2.5
    levels = np.arange(cutoff+1)
    p = r**levels
    p /= p.sum()
    w = np.array([kernel(n,1,x) for n in range(cutoff)])
    omega = np.sqrt(w)
    tau = math.pi/(2*max(omega))
    M = np.sin(np.outer(np.arange(1,cutoff+1)*tau, omega))**2
    up = M @ p[:-1]
    down = M @ p[1:]
    assert np.allclose(down, r*up)
    cosines = np.cos(2*omega*tau)
    # j=1..N: (1-T_j(x))/(2(1-x)) has degree j-1, leading coeff 2^(j-2).
    vandermonde = math.prod(abs(a-b) for i,a in enumerate(cosines) for b in cosines[i+1:])
    det = 2**(cutoff*(cutoff-3)/2)*np.prod(1-cosines)*vandermonde
    assert np.isclose(abs(np.linalg.det(M)), det)
    # Positive population deformation invisible to even absolute up/down counts at the first time.
    first_bin = np.vstack([np.ones(cutoff+1), np.r_[M[0],0], np.r_[0,M[0]]])
    projected = np.eye(cutoff+1) - first_bin.T @ np.linalg.solve(first_bin@first_bin.T,first_bin)
    direction = projected[:, 0]
    direction /= max(abs(direction))
    alternative = p + direction/50
    assert min(alternative) > 0 and np.allclose(first_bin @ alternative,first_bin @ p)
    d = alternative[1:] - r*alternative[:-1]
    assert np.allclose(M@d, M@alternative[1:] - r*(M@alternative[:-1]))
    assert max(abs(M@d))>0.01 and np.allclose(np.linalg.solve(M,M@d),d)
    # Inf-norm error in p reconstructed from recurrence and normalization at fixed r.
    propagation = np.array([[r**(n-j-1) if n>j else 0 for j in range(cutoff)] for n in levels])
    normalized = propagation - np.outer(p,np.ones(cutoff+1))@propagation
    amplification = np.linalg.norm(normalized @ np.linalg.inv(M),ord=np.inf)
    up2 = sum(p[n]*kernel(n,2,x) for n in range(cutoff-1))
    down2 = sum(p[n+2]*kernel(n,2,x) for n in range(cutoff-1))
    assert math.isclose(down2/up2, r*r)
    # A coherent pure preparation with these populations has identical sideband intensities.
    psi = np.sqrt(p)
    coherence = np.outer(psi,psi)-np.diag(p)
    for j in range(cutoff):
        forward = np.diag(np.sqrt(M[j]),-1)
        assert abs(np.trace(forward @ coherence @ forward.T)) < 1e-14
        assert abs(np.trace(forward.T @ coherence @ forward)) < 1e-14
    return {"steady_occupation": p.tolist(), "x": x, "time_step_in_inverse_bare_coupling": tau,
            "rabi_omega": omega.tolist(), "abs_time_matrix_determinant": det,
            "matrix_condition_2": np.linalg.cond(M), "population_error_multiplier_inf": amplification,
            "one_time_same_absolute_rates_countermodel": alternative.tolist(),
            "countermodel_down_minus_r_up": (M@d).tolist(), "second_order_heldout_ratio": down2/up2,
            "outside_window_and_acceptance": "Only paired in-window finals are scored per initial trial."}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 10) if isinstance(value,(float,np.floating)) else value


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data=rounded(compute())
    wire=json.dumps(data,indent=2)+"\n"
    path=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8"))==data
    else:
        path.write_text(wire,encoding="utf8")
    print("1919 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
