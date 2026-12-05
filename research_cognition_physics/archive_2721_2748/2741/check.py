"""Exact minimax witnesses and an independent transverse tile register (nats)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def entropy(rho):
    eig = np.linalg.eigvalsh(rho)
    assert min(eig) > -1e-10
    positive = eig[eig > 1e-13]
    return float(-positive @ np.log(positive))


def reduced_inside(vector, inner_dim):
    matrix = vector.reshape(inner_dim, -1)
    return matrix @ matrix.conj().T


def random_state(dim, rng):
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    matrix = matrix @ matrix.conj().T
    return matrix / np.trace(matrix)


def block_diagonal(blocks):
    total = sum(len(block) for block in blocks)
    output = np.zeros((total, total), complex)
    start = 0
    for block in blocks:
        stop = start + len(block)
        output[start:stop, start:stop] = block
        start = stop
    return output


def run():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    eta = inputs["eta"]
    gain = np.sqrt(1 - eta**2)
    h = entropy(np.diag([(1 + gain)/2, (1 - gain)/2]))
    plus = np.array([[.5, .5], [.5, .5]])
    minus = np.array([[.5, -.5], [-.5, .5]])
    mixed = (plus + minus)/2
    rng = np.random.default_rng(inputs["seed"])

    def excess(state):
        out = state * np.array([[1, gain], [gain, 1]])
        return entropy(out) - entropy(state)

    excesses = [excess(state) for state in (plus, minus, mixed)]
    samples = [excess(random_state(2, rng)) for _ in range(inputs["random_states"])]
    assert np.allclose(excesses, [h, h, 0])
    assert all(-1e-11 <= val <= h + 1e-11 for val in samples)
    area = inputs["tile_area"]
    weights = inputs["sector_weights"]
    assert np.isclose(sum(weights), 1)
    code_blocks = []
    tiled_blocks = []
    ghz_blocks = []
    sector_entropy = []
    ghz_entropy = []
    for k, weight in enumerate(weights):
        d = 2**k
        independent = (np.eye(d)/np.sqrt(d)).ravel()
        cat = np.zeros((d, d))
        cat[0, 0] = 1 if k == 0 else 1/np.sqrt(2)
        if k:
            cat[-1, -1] = 1/np.sqrt(2)
        local = reduced_inside(independent, d)
        alternate = reduced_inside(cat.ravel(), d)
        sector_entropy.append(entropy(local))
        ghz_entropy.append(entropy(alternate))
        for bit in range(k):
            probabilities = [sum(local[j, j] for j in range(d) if (j >> bit) & 1 == b)
                             for b in (0, 1)]
            other = [sum(alternate[j, j] for j in range(d) if (j >> bit) & 1 == b)
                     for b in (0, 1)]
            assert np.allclose(probabilities, other)
        old = random_state(2, rng)
        code_blocks.append(weight*old)
        tiled_blocks.append(weight*np.kron(old, local))
        ghz_blocks.append(weight*np.kron(old, alternate))
    baseline = entropy(block_diagonal(code_blocks))
    areas = np.arange(len(weights))*area
    plus_excess = entropy(block_diagonal(tiled_blocks)) - baseline
    cat_excess = entropy(block_diagonal(ghz_blocks)) - baseline
    slope = np.log(2)/area
    assert np.isclose(plus_excess, slope * (weights @ areas))
    assert np.isclose(plus_excess-cat_excess, weights[2]*np.log(2))
    return {
        "round": 2741, "eta": eta, "lambda": round(float(gain), 9),
        "nats": {"orthogonal_pair_and_mixture": np.round(excesses, 9).tolist(),
                 "best_uniform_affine_error": round(h/2, 9),
                 "maximum_sampled_error_about_optimal_constant":
                     round(max(abs(v-h/2) for v in samples+excesses), 9)},
        "tile_area": area, "entropy_per_area": round(float(slope), 9),
        "independent_tile_sector_entropies": np.round(sector_entropy, 9).tolist(),
        "cat_sector_entropies": np.round(ghz_entropy, 9).tolist(),
        "mean_physical_extra_area": round(float(weights @ areas), 9),
        "mean_excess_independent": round(plus_excess, 9),
        "mean_excess_cat": round(cat_excess, 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode()
    target = HERE / "results.json"
    if args.check:
        assert target.read_bytes() == payload
    else:
        target.write_bytes(payload)
    print("2741 main", hashlib.sha256(payload).hexdigest()[:12])
