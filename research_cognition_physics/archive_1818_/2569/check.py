"""Read a co-located thermal exchange using the archived six-store gates."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_machine():
    path = HERE.parent / "2566/check.py"
    spec = importlib.util.spec_from_file_location("material_2566", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.native()


def exchange(state, edge, theta):
    left, right = edge
    result = state.copy()
    c, s = math.cos(theta), -1j * math.sin(theta)
    result[left] = c * state[left] + s * state[right]
    result[right] = c * state[right] + s * state[left]
    return result


def routed_record(state, edge, total_at_first_site, sign):
    moved = exchange(state, edge, math.pi / 2)
    counted = np.zeros_like(moved)
    for n in range(5):
        mask = total_at_first_site == n
        counted[mask] = np.roll(moved[mask], sign * (n - 2), axis=1)
    return exchange(counted, edge, -math.pi / 2)


def thermal(r):
    weights = r ** np.arange(3, dtype=float)
    return weights / sum(weights)


def population_mean(r):
    return float(thermal(r) @ np.arange(3))


def infer_ratios(odds, mean):
    # Strict monotonicity in log r, without a positive-temperature branch prior.
    low, high = -35., 35.
    for _ in range(120):
        mid = (low + high) / 2
        r = math.exp(mid)
        if population_mean(r) + population_mean(odds*r) < mean:
            low = mid
        else:
            high = mid
    u = math.exp((low+high)/2)
    return u, odds*u


def rounded(x):
    return round(float(x), 11)


def calculate(cfg):
    machine, edges = load_machine()
    states = np.asarray(machine.basis)
    totals = states[:, :3] + states[:, 3:]
    site0 = totals[:, 0]
    route, contact = edges[0], edges[3]
    assert np.array_equal(totals[contact[0]], totals[contact[1]])
    ids = [machine.index[(a, 0, 2, b, 2, 0)] for a in range(3) for b in range(3)]
    launched = np.zeros((len(states), 3, len(ids)), dtype=complex)
    launched[ids, 0, np.arange(9)] = 1
    r_a, r_b = cfg["occupation_ratios"]
    weights = np.kron(thermal(r_a), thermal(r_b))
    rho = np.diag(weights)
    x, y = weights[2], weights[4]
    n_a = np.repeat(np.arange(3), 3)
    read_before = routed_record(launched, route, site0, 1)
    routed_cols = exchange(launched, route, math.pi / 2)
    routed_words = abs(routed_cols[:, 0, :]).argmax(axis=0)
    observed_shapes = totals[routed_words]
    assert np.array_equal(site0[ids] - site0[routed_words], (n_a == 1).astype(int))
    signed_shape = np.array([-1, 2, -1])
    assert np.array_equal(observed_shapes[4] - observed_shapes[2], signed_shape)
    kernel = 1./(4-np.arange(3)) - 1./(5-np.arange(3))
    assert np.isclose(-kernel @ signed_shape, 1/20)
    # Spatial energy bins with and without a full exchange distinguish all diagonal inputs.
    def read_matrix(post_swap):
        permutation = np.arange(9)
        if post_swap:
            permutation[[2, 4]] = [4, 2]
        bins = np.stack([site0[ids], (n_a[permutation] == 1).astype(int)], axis=1)
        return np.array([np.all(bins == key, axis=1) for key in np.unique(bins, axis=0)], float)
    native_rank = np.linalg.matrix_rank(np.vstack([read_matrix(False), read_matrix(True)]))
    assert native_rank == 9
    silent = ids[6]  # positive 202, negative 020: none of the original five gates has an edge here.
    assert all(silent not in left and silent not in right for left, right in edges)
    hidden = rho.copy()
    hidden[2, 6] = hidden[6, 2] = 4./147
    assert np.linalg.eigvalsh(hidden).min() >= 0
    assert np.isclose(np.linalg.svd(hidden-rho, compute_uv=False).sum()/2, 4./147)
    runs = []
    for angle in cfg["angles_rad"]:
        middle = exchange(read_before, contact, angle)
        final = routed_record(middle, route, site0, -1)
        ideal = exchange(launched, contact, angle)[ids, 0, :]
        ks = []
        for q in [0, 1, -1]:
            expected = ideal * ((n_a[:, None] - n_a[None, :]) == q)
            actual = final[ids, q % 3, :]
            assert np.allclose(expected, actual, atol=1e-13)
            ks.append(actual)
        assert np.isclose(np.sum(abs(final[ids])**2), np.sum(abs(final)**2))
        assert np.allclose(sum(k.conj().T @ k for k in ks), np.eye(9))
        probs = np.array([np.trace(k @ rho @ k.conj().T).real for k in ks])
        c, s = math.cos(angle), math.sin(angle)
        assert np.allclose(probs, [1-(x+y)*s*s, x*s*s, y*s*s])
        best_return = sum(np.linalg.svd(k @ rho, compute_uv=False).sum()**2 for k in ks)
        direct = (1-x-y+abs(c)*(x+y))**2 + (x*x+y*y)*s*s
        assert np.isclose(best_return, direct)
        undo_only = sum(abs(np.trace(rho @ ideal.conj().T @ k))**2 for k in ks)
        assert np.isclose(undo_only, probs @ probs)
        runs.append({"gate_angle_rad": rounded(angle), "zero_gain_loss": list(map(rounded, probs)),
                     "mean_heat_into_A_over_gap": rounded(probs[1]-probs[2]),
                     "optimal_original_partner_return_with_record": rounded(best_return),
                     "partner_return_with_only_inverse_contact": rounded(undo_only)})
    odds = runs[0]["zero_gain_loss"][1] / runs[0]["zero_gain_loss"][2]
    mean = weights @ site0[ids]
    reconstruction = infer_ratios(odds, mean)
    assert np.allclose(reconstruction, [r_a, r_b])
    mirror = np.kron(thermal(1/r_b), thermal(1/r_a))
    assert np.allclose(mirror[[2, 4]], weights[[2, 4]])
    assert np.isclose(mirror @ site0[ids], 4-mean)
    assert np.isclose(runs[1]["zero_gain_loss"][1] / runs[0]["zero_gain_loss"][1],
                      4*math.cos(cfg["angles_rad"][0])**2)
    return {"bare_site_populations_commute_with_contact_on_all_words": len(states),
            "tested_input_columns_with_full_qutrits": len(ids),
            "spatial_bin_calibration_rank_on_nine_populations": int(native_rank),
            "one_step_geometry_profile_for_positive_heat": signed_shape.tolist(),
            "two_clock_dimensionless_kernel_magnitude": rounded(abs(kernel @ signed_shape)),
            "indistinguishable_preparation_trace_distance": rounded(4./147),
            "source_mean_site0": rounded(mean), "same_heat_rates_mirror_site0": rounded(4-mean),
            "recovered_A_B_population_ratios": list(map(rounded, reconstruction)),
            "odds_positive_over_negative": rounded(x/y), "windows": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate(json.loads((HERE / "inputs.json").read_bytes()))
    encoded = (json.dumps(data, indent=2) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        assert path.read_bytes() == encoded
    else:
        path.write_bytes(encoded)
    print("2569 main", hashlib.sha256(encoded).hexdigest()[:12])
