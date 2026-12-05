"""Independent four-anchor cap conditioning and noisy holdout check."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
TETRA = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)


def one_cap(rng, radius):
    anchors = np.c_[np.full(4, np.cos(radius)), np.sin(radius)*TETRA]
    gram = anchors @ anchors.T
    frame_lower = 4*np.sin(radius)**2/3
    discrepancy = abs(np.linalg.eigvalsh(gram)[0] - frame_lower)
    largest_leverage = 0.
    biggest_overshoot = 0.
    angles = np.r_[radius, rng.uniform(0, radius, 30)]
    for angle in angles:
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        new = np.r_[np.cos(angle), np.sin(angle)*direction]
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        target = np.r_[np.cos(angle), np.sin(angle)*direction]
        u, v = anchors @ new, anchors @ target
        left, right = np.linalg.solve(gram, u), np.linalg.solve(gram, v)
        leverage = np.linalg.norm(right)
        closed_form = np.sqrt(((np.cos(angle)/np.cos(radius))**2
                              + 3*(np.sin(angle)/np.sin(radius))**2) / 4)
        largest_leverage = max(largest_leverage, leverage)
        discrepancy = max(discrepancy, abs(leverage - closed_form),
                          abs(right @ u - new @ target))
        seed = rng.normal(size=(4, 4))
        error = (seed + seed.T) / 2
        np.fill_diagonal(error, 0)
        error *= frame_lower*0.08/np.linalg.norm(error, 2)
        perturb_u = rng.normal(size=4)*frame_lower/50
        perturb_v = rng.normal(size=4)*frame_lower/50
        guess = (v+perturb_v) @ np.linalg.solve(gram+error, u+perturb_u)
        actual = guess - new @ target
        correction = ((perturb_v - error @ right)
                      @ np.linalg.solve(gram + error, perturb_u - error @ left))
        identity = right @ perturb_u + perturb_v @ left - right @ error @ left + correction
        discrepancy = max(discrepancy, abs(actual - identity))
        e, a, b = np.linalg.norm(error, 2), np.linalg.norm(perturb_u), np.linalg.norm(perturb_v)
        bound = a+b+e+(a+e)*(b+e)/(frame_lower-e)
        biggest_overshoot = max(biggest_overshoot, abs(actual)-bound)
    assert largest_leverage < 1+1e-10
    assert discrepancy < 1e-10 and biggest_overshoot < 1e-10
    return {"cap_radians":radius, "frame_min_eigenvalue":round(frame_lower,9),
            "largest_prediction_coefficient_norm":round(largest_leverage,8),
            "perturbation_checks":len(angles), "excess_over_stated_bound":0}


def verify():
    rng = np.random.default_rng(2700)
    rows = [one_cap(rng, radius) for radius in (0.03, 0.15, 0.42)]
    return {"round":2700, "held_out_calculation": "paired encounter with a common old station",
            "caps":rows}


if __name__ == "__main__":
    data = (json.dumps(verify(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2700 independent PASS", hashlib.sha256(data).hexdigest()[:12])
