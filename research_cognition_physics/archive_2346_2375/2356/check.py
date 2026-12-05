"""Six recorded real axes, optimal guessing and exact-return finite-bath reset."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def number(x):
    return round(float(x), 10)


def six_axes():
    phi = (1 + np.sqrt(5)) / 2
    return np.array([[0, 1, phi], [0, 1, -phi], [1, phi, 0], [1, -phi, 0],
                     [phi, 0, 1], [-phi, 0, 1]], dtype=float) / np.sqrt(1 + phi**2)


def inspect_copies(axes, copies):
    labels = len(axes)
    vectors = np.ones((labels, 1))
    for _ in range(copies):
        vectors = np.einsum("ij,ik->ijk", vectors, axes).reshape(labels, -1)
    gram = vectors @ vectors.T
    eigenvals, eigvecs = np.linalg.eigh(gram)
    usable = eigenvals > 1e-10
    eigenvals, eigvecs = eigenvals[usable], eigvecs[:, usable]
    roots = np.sqrt(eigenvals)
    measurement = vectors.T @ (eigvecs / roots) @ eigvecs.T
    assert np.allclose(measurement @ measurement.T @ vectors.T, vectors.T)
    amplitudes = measurement.T @ vectors.T
    correct_per_input = np.diag(amplitudes)**2
    success = (np.sum(roots) / labels) ** 2
    assert np.allclose(correct_per_input, success)
    # Feasible dual for minimum-error guessing on the material support.
    density_root = vectors.T @ (eigvecs / roots) @ eigvecs.T @ vectors
    dual = np.sqrt(success) * density_root / labels
    for state in vectors:
        assert np.min(np.linalg.eigvalsh(dual - np.outer(state, state) / labels)) > -1e-10
    assert np.isclose(np.trace(dual), success)
    probabilities = eigenvals / labels
    entropy = -np.sum(probabilities * np.log2(probabilities))
    return {"copies": copies, "support_dimension": len(eigenvals),
            "nonzero_eigenvalues_of_average_state": [number(p) for p in probabilities],
            "H_flag_given_material_bits": number(np.log2(labels) - entropy),
            "min_error_success": number(success),
            "all_branch_preserved_guess_baseline": number(1 / labels),
            "orthogonal_recode_branch_fidelity": number(success) if len(eigenvals) == labels else None}


def finite_reset(parameters):
    levels = parameters["bath_levels"]
    labels = parameters["flag_dimension"]
    ratio = Fraction(parameters["bath_gibbs_ratio"])
    unnorm = [ratio**i for i in range(levels)]
    probabilities = [w / sum(unnorm) for w in unnorm]
    eligible = sorted([p / labels for p in probabilities for _ in range(labels)], reverse=True)
    cap = sum(eligible[:levels])
    mean_energy_change = Fraction()
    success = Fraction()
    for h, ph in enumerate(probabilities):
        for j in range(labels):
            new_flag, new_h = divmod(labels * h + j, levels)
            mean_energy_change += (new_h - h) * ph / labels
            if new_flag == 0:
                success += ph / labels
    assert cap == success and cap == sum(probabilities[:5]) + probabilities[5] / 2
    return {"bath_levels": levels, "bath_ratio": str(ratio),
            "exact_capacity_upper": str(cap), "capacity_upper": number(cap),
            "example_permutation_bath_energy_gain_in_gaps": number(mean_energy_change),
            "strict_no_work_degenerate_label_success": number(1 / labels)}


def compute():
    parameters = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    return {"round": 2356, "data": "specified finite model; no experimental temperatures fitted",
            "conditioned_on_accepted_instrument": [
                inspect_copies(six_axes(), k) for k in parameters["material_copies"]],
            "one_shot_exact_conditional_material_return": finite_reset(parameters)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    verify = parser.parse_args().check
    data = (json.dumps(compute(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    output = HERE / "results.json"
    if verify:
        if data != output.read_bytes():
            raise SystemExit("2356 result mismatch")
    else:
        with output.open("xb") as stream:
            stream.write(data)
    print("2356", sha256(data).hexdigest()[:12])
