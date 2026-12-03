"""Short-window terminal current versus a distributed pickup in a three-step carrier."""
import argparse
from hashlib import sha256
import json
from math import cos, exp, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def poisson_weights(mean):
    weights = [exp(-mean)]
    for k in range(1, 96):
        weights.append(weights[-1]*mean/k)
    assert abs(sum(weights)-1) < 1e-14
    return weights


def finite_counts(u, v, t):
    plus, minus = poisson_weights(u*t), poisson_weights(v*t)
    stats = np.zeros(5)
    for p, a in enumerate(plus):
        for m, b in enumerate(minus):
            k = p-m
            for j in range(3):
                terminal, stage = divmod(j+k, 3)
                assert 3*terminal+stage-j == k
                stats += a*b/3*np.array([terminal, terminal**2, (k/3)**2,
                                          np.cos(2*pi*k/3), np.sin(2*pi*k/3)])
    mu = (u-v)*t/3
    frac_var = (u+v)*t/9
    angle = sqrt(3)*(u-v)*t/2
    decay = exp(-1.5*(u+v)*t)
    extra = (4/27)*(1-decay*cos(angle))
    np.testing.assert_allclose(stats, [mu, mu**2+frac_var+extra, mu**2+frac_var,
                                        decay*cos(angle), decay*sin(angle)], atol=1e-13)
    return {"net_mean_in_e": round(mu, 12), "terminal_variance_in_e2": round(frac_var+extra, 12),
            "distributed_variance_in_e2": round(frac_var, 12), "excess_in_e2": round(extra, 12),
            "fractional_probe_2pi_characteristic_real_imag": np.round(stats[3:], 12).tolist()}


def long_count(u, v, z):
    # Column generator, counting only an actual traversal across the chosen end.
    matrix = -(u+v)*np.eye(3)
    for old in range(3):
        matrix[(old+1)%3, old] += u*exp(z*int(old==2))
        matrix[(old-1)%3, old] += v*exp(-z*int(old==0))
    exact = u*np.expm1(z/3)+v*np.expm1(-z/3)
    leading = max(np.linalg.eigvals(matrix).real)
    np.testing.assert_allclose(leading, exact, atol=2e-14)
    return round(float(leading), 12)


def run():
    u, v = 1.2, .3  # Choose the time unit; the rate ratio is independently registerable.
    out = {str(t): finite_counts(u, v, t) for t in (.15, .8, 3.)}
    # Verify finite bandwidth benchmark independently by the renewal characteristic function.
    single_link = (1/(1-1j))**3
    fano = (1-abs(single_link)**2)/abs(1-single_link)**2
    np.testing.assert_allclose(fano, 7/13)
    return {"dimensionless_rates": [u, v], "whole_gate": out,
            "long_real_tilt_z_and_rates": [[z, long_count(u, v, z)] for z in (-1.6, -.3, .4, 1.2)],
            "unidirectional_terminal_Fano_at_omega_equal_step_rate": round(fano, 12),
            "unidirectional_distributed_Fano": round(1/3, 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=payload:
            raise SystemExit("Stage-resolved finite-window result changed")
    else:
        path.write_bytes(payload)
    print("2285 independent", sha256(payload).hexdigest()[:12])
