"""Two steering menus, a phase record, and the entropy capacity of unresolved blocks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def distance(a, b):
    return np.linalg.svd(a - b, compute_uv=False).sum() / 2


def entropy(density):
    eigenvalues = np.linalg.eigvalsh(density)
    positive = eigenvalues[eigenvalues > 1.e-14]
    return -np.dot(positive, np.log(positive))


def marginal(ket, axes):
    remaining = [i for i in range(ket.ndim) if i not in axes]
    size = int(np.prod([ket.shape[i] for i in axes]))
    matrix = ket.transpose(list(axes) + remaining).reshape(size, -1)
    return matrix @ matrix.conj().T


def fourier(size):
    roots = np.arange(size)
    return np.exp(2j * np.pi * np.outer(roots, roots) / size) / np.sqrt(size)


def total_menu_error(ket, square_root, white_columns):
    """Apply the conjugate column effects to B. B's extra factor is ignored."""
    assert np.allclose(white_columns @ white_columns.conj().T, np.eye(len(square_root)))
    error = 0.
    for column in white_columns.T:
        conditional = np.einsum('abk,b->ak', ket, column)
        actual = conditional @ conditional.conj().T
        target = square_root @ column
        error += distance(actual, np.outer(target, target.conj()))
    return error


def tidy(value):
    return round(float(value), 10)


def phase_record(population):
    root = np.diag(np.sqrt(population))
    local = np.diag(population)
    # Subsystems A, B_data, flag copy F, public record E, mathematical purifier R.
    with_copy = np.zeros((2, 2, 2, 2, 2))
    no_copy = np.zeros((2, 2, 2, 2))
    for i in range(2):
        for e in range(2):
            amplitude = (-1) ** (e * i) * root[i, i] / np.sqrt(2)
            with_copy[i, i, e, e, e] = amplitude
            no_copy[i, i, e, e] = amplitude
    # Re-use the born Bell pair and the two-outcome spectrum instrument.
    # The outcome of that instrument itself supplies the equiprobable phase flag.
    bell = np.eye(2) / np.sqrt(2)
    swap = np.array([[0., 1.], [1., 0.]])
    for flag, flip in enumerate((np.eye(2), swap)):
        outcome = flip @ root @ flip
        aligned = flip @ outcome @ bell @ flip
        signed = aligned @ np.diag([1., (-1.) ** flag])
        assert np.allclose(signed, no_copy[:, :, flag, flag])
    public = np.kron(local, np.eye(2) / 2)
    assert distance(marginal(with_copy, (0, 3)), public) < 1.e-13
    assert distance(marginal(no_copy, (0, 2)), public) < 1.e-13
    assert distance(marginal(with_copy, (0, 1, 3)), marginal(no_copy, (0, 1, 2))) < 1.e-13
    corr_without = distance(marginal(no_copy, (0, 2, 3)), np.kron(local, marginal(no_copy, (2, 3))))
    corr_with = distance(marginal(with_copy, (0, 3, 4)), np.kron(local, marginal(with_copy, (3, 4))))
    corrected = with_copy.copy()
    corrected[:, 1, 1] *= -1
    pair = root.ravel()
    extracted = marginal(corrected, (0, 1))
    assert distance(extracted, np.outer(pair, pair)) < 1.e-13
    third = fourier(3)[:2, :]
    settings = [np.eye(2), fourier(2), third]
    without = [total_menu_error(no_copy.reshape(2, 2, -1), root, basis) for basis in settings]
    with_flag = [total_menu_error(corrected.reshape(2, 2, -1), root, basis) for basis in settings]
    best = np.sqrt(np.prod(population))
    assert abs(corr_without - 2 * np.prod(population)) < 1.e-13
    assert corr_with < 1.e-13 and max(with_flag) < 1.e-13
    assert without[0] < 1.e-13 and abs(without[1] - best) < 1.e-13
    return {"same_A_Bdata_E_classical_reduction": True, "A_public_distance_both": 0,
            "A_Epurifier_distance_without_copy": tidy(corr_without),
            "A_Epurifier_distance_with_copy": tidy(corr_with),
            "menu_names": ["spectral", "white_Fourier", "three_outcome_complex"],
            "fixed_readout_error_without_copy": [tidy(x) for x in without],
            "readout_error_with_copy_then_correction": [tidy(x) for x in with_flag],
            "optimal_white_Fourier_error_without_copy": tidy(best)}


def block_record(eigenvalues):
    rotation = fourier(4)
    root = rotation @ np.diag(np.sqrt(eigenvalues)) @ rotation.conj().T
    rho = root @ root
    probe = np.kron(np.eye(2), np.diag([1, 1j]) @ fourier(2))
    ket = np.zeros((4, 4, 2), dtype=complex)
    for i in range(4):
        ket[:, i, i // 2] = root[:, i]
    cap = entropy(rho)
    weights = []
    for component in range(2):
        columns = root[:, 2 * component:2 * component + 2]
        unnormalized = columns @ columns.conj().T
        prob = np.trace(unnormalized).real
        weights.append(tidy(prob))
        cap -= prob * entropy(unnormalized / prob)
    mutual = entropy(marginal(ket, (0,))) + entropy(marginal(ket, (2,))) - entropy(marginal(ket, (0, 2)))
    errors = [total_menu_error(ket, root, b) for b in (np.eye(4), probe, rotation)]
    assert errors[0] < 1.e-13 and errors[1] < 1.e-13 and errors[2] > 0.1
    assert 0 < cap < np.log(2) and abs(cap - mutual) < 1.e-12
    return {"component_sizes": [2, 2], "probabilities": weights,
            "tight_A_record_information_bound_nats": tidy(cap),
            "actual_mutual_information_nats": tidy(mutual),
            "first_second_third_fixed_readout_errors": [tidy(x) for x in errors],
            "third_error_is_optimum_claim": False}


def main():
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    options = parser.parse_args()
    cfg = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    result = {"phase_records":phase_record(cfg["qubit_populations"]),
              "disconnected_graph":block_record(cfg["block_example_eigenvalues"])}
    target = ROOT / "results.json"
    if options.write:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if json.loads(target.read_text(encoding="utf-8")) != result:
        raise SystemExit("2668 source or output mismatch")
    print("2668 main", hashlib.sha256(target.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
