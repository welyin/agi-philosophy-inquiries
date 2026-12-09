"""Independent all-start, two-basis audit on the registered single-excitation rails."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clock_and_shift(d, phase_index=1):
    phase = np.exp(2j * np.pi * phase_index / d)
    return np.diag(phase ** np.arange(d)), np.roll(np.eye(d), 1, axis=0)


def commutator(z, x):
    return z @ x @ z.conj().T @ x.conj().T


def word(z, x, a, b):
    return np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(z, b)


def real_value(value):
    return round(float(np.real(value)), 12)


def kraus_on_rails(joint, initial_env):
    d = len(initial_env)
    joint = joint.reshape(d, d, d, d)
    return [np.sqrt(p) * joint[:, output, :, initial]
            for initial, p in enumerate(initial_env) for output in range(d)]


def compare_word(kraus, target, bases):
    d = target.shape[0]
    fidelities = []
    for basis in bases:
        amplitudes = [np.diag(basis.conj().T @ target.conj().T @ k @ basis)
                      for k in kraus]
        fidelities.append(real_value(np.sum(np.abs(amplitudes) ** 2) / d))
    entangled = sum(abs(np.trace(target.conj().T @ k)) ** 2 for k in kraus) / d ** 2
    return dict(population=fidelities[0], fourier=fidelities[1], original_partner=real_value(entangled))


def calculate(data):
    source = read(HERE / data["rail_source"])
    assert source["single_particle_basis"] == data["rail_order"]
    n = len(source["single_particle_basis"])
    z, x = clock_and_shift(n)
    omega = np.exp(2j*np.pi/n)
    ident = np.eye(n)
    fourier = omega ** np.outer(np.arange(n), np.arange(n)) / np.sqrt(n)
    fake_z, fake_x = np.kron(ident, z), np.kron(x, x)
    env = data["fake_spectator_initial_probabilities"]
    assert min(env) >= 0 and np.isclose(sum(env), 1)
    groups = {}
    for name, (actual_z, actual_x) in {"honest": (z, x), "fixed_hidden_control": (fake_z, fake_x)}.items():
        size = len(actual_x)
        identity = np.eye(size)
        closed = [commutator(actual_z, actual_x) / omega,
                  np.linalg.matrix_power(actual_x, 3), np.linalg.matrix_power(actual_z, 3)]
        error = max(np.linalg.norm(matrix - identity, ord=2) for matrix in closed)
        rows = {}
        for a in data["word_exponents"]:
            for b in data["word_exponents"]:
                target = word(z, x, a, b)
                implemented = word(actual_z, actual_x, a, b)
                k = [implemented] if size == n else kraus_on_rails(implemented, env)
                assert np.allclose(sum(op.conj().T @ op for op in k), ident)
                fidelity = compare_word(k, target, [ident, fourier])
                assert fidelity["original_partner"] + 1e-10 >= fidelity["population"] + fidelity["fourier"] - 1
                rows[f"{a},{b}"] = fidelity
        groups[name] = {"closed_words_max_operator_error":real_value(error), "open_words":rows,
                        "average":{key:real_value(np.mean([r[key] for r in rows.values()])) for key in fidelity}}
    dim_bounds = {}
    for d in data["determinant_dimensions"]:
        nearest = round(d / 3)
        zd, xd = clock_and_shift(d, nearest)
        op_error = np.linalg.norm(commutator(zd, xd) - omega*np.eye(d), ord=2)
        lower = 0 if d % 3 == 0 else 2*math.sin(math.pi/(3*d))
        assert abs(lower-op_error) < 1e-12
        dim_bounds[str(d)] = real_value(lower)
    setting_count = 2 * len(data["word_exponents"]) ** 2
    delta = data["statistical_halfwidth"]
    runs = math.ceil(math.log(setting_count/data["confidence_failure"]) / (2*delta**2))
    lower = data["design_observed_floor"] - delta - data["new_basis_preparation_and_readout_total_probability_bias"]
    assert 2*lower-1 > 2/3
    assert math.isclose(groups["fixed_hidden_control"]["average"]["fourier"], 1/3, abs_tol=1e-12)
    return {"ideal_and_counterexample":groups, "minimal_operator_error_for_commutator_at_fixed_dimension":dim_bounds,
            "prospective_trial_budget":{"settings":setting_count, "starts_per_setting":runs,
                "total_starts":runs*setting_count,"single_basis_fidelity_floor":real_value(lower),
                "each_of_nine_partner_fidelity_floor":real_value(2*lower-1),
                "schmidt_number_two_ceiling":real_value(2/3)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read(HERE / "independent_inputs.json"))
    path = HERE / "independent_results.json"
    if args.check:
        assert result == read(path)
        print("3826 independent: verified")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
