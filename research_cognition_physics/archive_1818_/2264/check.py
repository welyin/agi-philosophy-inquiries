"""Check sharp two-moment bounds against independent equilibrium perturbations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0., 1.], [1., 0.]])
R = np.diag([1., 0.])


def filter_value(x):
    return 1.0 if x == 0 else math.tanh(math.sqrt(x)) / math.sqrt(x)


def thermal(hamiltonian, beta):
    energy, vectors = np.linalg.eigh(hamiltonian)
    probability = np.exp(-beta * (energy - energy.min()))
    probability /= probability.sum()
    return (vectors * probability) @ vectors.T.conj()


def average(h, obs, beta, bias):
    return float(np.trace(thermal(h - bias * obs, beta) @ obs).real)


def spectral(h, obs, beta):
    energy, vectors = np.linalg.eigh(h)
    probability = np.exp(-beta * (energy - energy.min()))
    probability /= probability.sum()
    op = vectors.T.conj() @ obs @ vectors
    op -= np.eye(len(h)) * (probability @ op.diagonal())
    weights = abs(op)**2 * (probability[:, None] + probability[None, :]) / 2
    x = (beta * (energy[:, None] - energy[None, :]) / 2)**2
    variance = weights.sum()
    return (variance, (weights*x).sum()/variance,
            sum(m*filter_value(a) for m, a in zip(weights.flat, x.flat))/variance)


def run():
    inputs = json.loads((HERE / "inputs.json").read_bytes())
    beta, gap = inputs["beta"], inputs["single_gap"]
    mean = inputs["mean_squared_energy_gap"] * (beta / 2)**2
    cap = (inputs["known_energy_gap_cap"] * beta/2)**2
    lower = filter_value(mean)
    upper = 1 - mean/cap + mean/cap * filter_value(cap)
    mix = mean/cap
    # A real Gibbs preparation of the extremal mixture: offset the split block
    # so its partition function is mix/(1-mix) times the unsplit block's.
    high_gap = inputs["known_energy_gap_cap"]
    offset = math.log(math.cosh(beta*high_gap/2) * (1-mix)/mix) / beta
    upper_h = np.zeros((4, 4))
    upper_h[2:, 2:] = offset*np.eye(2) - high_gap*X/2
    upper_obs = np.kron(np.eye(2), R)
    rows = {}
    for name, h, obs, expected in [
        ("single_gap", -gap*X/2, R, lower),
        ("zero_and_edge", upper_h, upper_obs, upper),
    ]:
        variance, measured_mean, ratio = spectral(h, obs, beta)
        step = 1.e-5
        derivative = (average(h, obs, beta, step) - average(h, obs, beta, -step))/(2*step)
        assert abs(average(h, obs, beta, 0)-.5) < 1.e-12
        assert abs(variance-.25) < 1.e-12 and abs(measured_mean-mean) < 1.e-12
        assert abs(ratio-expected) < 1.e-12 and abs(derivative-beta*variance*ratio) < 1.e-9
        rows[name] = {"probability": .5, "variance": .25, "scaled_second_moment": round(float(measured_mean), 10),
                      "static_susceptibility": round(float(beta*variance*ratio), 10)}
    lam = inputs["single_gap_bias_holdout"]
    omega = math.hypot(gap, lam)
    prediction = (1+lam/omega*math.tanh(beta*omega/2))/2
    assert abs(prediction-average(-gap*X/2, R, beta, lam)) < 1.e-13
    # Distinct Gibbs models with degeneracies and mixed transition lines.
    rng = np.random.default_rng(2264)
    for _ in range(30):
        h = np.diag(np.round(rng.uniform(-1, 1, size=5), 1))
        z = rng.normal(size=(5,5)) + 1j*rng.normal(size=(5,5))
        obs = (z + z.T.conj())/2
        variance, m, r = spectral(h, obs, beta)
        M = ((h.max()-h.min()) * beta/2)**2
        assert filter_value(m)-1.e-13 <= r <= 1+m/M*(filter_value(M)-1)+1.e-13
        eps = 1.e-5
        slope = (average(h, obs, beta, eps)-average(h, obs, beta, -eps))/(2*eps)
        assert abs(slope-beta*variance*r) < 1.e-7
    return {"extremal_encodings": rows, "ratio_interval": [round(lower, 10), round(upper, 10)],
            "finite_bias_holdout": round(prediction, 10),
            "naive_beta_times_variance": .5, "random_finite_models_tested": 30}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    path = HERE / "results.json"
    if parser.parse_args().check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("2264 thermal response differs from the saved results")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("2264 canonical response and sharp bounds checked")
