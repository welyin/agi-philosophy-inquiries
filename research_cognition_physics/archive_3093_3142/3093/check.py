"""Massless-pole projectors, calibrated massive-probe residue and Cassini transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def polarization_projectors():
    forms = [
        np.array([[1., 0.], [0., -1.]]),
        np.array([[0., 1.], [1., 0.]]),
        np.eye(2),
        np.array([[0., 1.], [-1., 0.]]),
    ]
    basis = np.vstack([form.ravel() / math.sqrt(2) for form in forms])
    channels = [basis[:2], basis[2:3], basis[3:]]
    projs = [channel.T @ channel for channel in channels]
    assert np.allclose(sum(projs), np.eye(4))
    for i, projector in enumerate(projs):
        assert np.allclose(projector @ projector, projector)
        for other in projs[i+1:]:
            assert np.allclose(projector @ other, 0)
    return projs


def run():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    params, data = inputs["candidate"], inputs["cassini"]
    assert params["spacetime_dimension"] == 4
    projections = polarization_projectors()
    metric = np.diag([1., -1., -1., -1.])
    source = np.array([1., 0., 0., 0.])
    v = params["relative_speed_example_over_c"]
    boost = 1 / math.sqrt(1 - v*v)
    probes = {"slow": source, "moving": np.array([boost, boost*v, 0., 0.]),
              "light": np.array([1., 0., 0., 1.])}

    def contract(probe):
        stress = np.outer(probe, probe)
        src = np.outer(source, source)
        all_symmetric = float(np.einsum("ij,ij", src, metric @ stress @ metric))
        scalar = float(np.trace(metric @ src) * np.trace(metric @ stress)) / 2
        assert math.isclose(all_symmetric, (source @ metric @ probe)**2)
        return all_symmetric - scalar, scalar

    raw = {key: contract(value) for key, value in probes.items()}
    fit = {}
    for scalar_weight in params["scalar_pole_weights_for_comparison"]:
        amplitudes = {channel: tensor + scalar_weight * scalar for channel, (tensor, scalar) in raw.items()}
        fit[str(scalar_weight)] = {name: val / amplitudes["slow"] for name, val in amplitudes.items()}
    ratio = fit["1.0"]["light"] / fit["0.0"]["light"]
    candidate_gamma = 2 * ratio - 1
    assert math.isclose(ratio, 0.5) and candidate_gamma == 0.0
    gamma_low_minus_one = data["gamma_minus_one"] - data["central_band_width_multiplier"] * data["quoted_width"]
    upper_scalar_weight = -gamma_low_minus_one / (2 + gamma_low_minus_one)
    assert math.isclose((1 - upper_scalar_weight) / (1 + upper_scalar_weight) - 1,
                        gamma_low_minus_one, abs_tol=1e-14)
    # A change of basis among the helicity-zero states preserves the total residue.
    phase, mixing = 0.37, 0.71
    rotation = np.array([[np.cos(mixing), np.exp(1j*phase)*np.sin(mixing)],
                         [-np.exp(-1j*phase)*np.sin(mixing), np.cos(mixing)]])
    trace_charge = np.array([math.sqrt(0.5), 0.])
    assert np.allclose(rotation.conj().T @ rotation, np.eye(2))
    rotated = abs(rotation @ trace_charge)**2
    assert math.isclose(float(sum(rotated)), 0.5)
    return {
        "ranks_tensor_trace_antisymmetric": [int(np.linalg.matrix_rank(p)) for p in projections],
        "raw_tensor_and_trace_pole_residues": {key: list(vals) for key, vals in raw.items()},
        "slow_force_normalized_pole_residues_by_scalar_weight": fit,
        "moving_amplitude_ratio_full_over_tensor": fit["1.0"]["moving"] / fit["0.0"]["moving"],
        "light_amplitude_ratio_full_over_tensor": ratio,
        "gamma_unscreened_equal_weight_extension": candidate_gamma,
        "cassini_light_response_relative_to_tensor_only": 1 + data["gamma_minus_one"]/2,
        "cassini_response_quoted_width": data["quoted_width"]/2,
        "cassini_lower_gamma_minus_one_at_registered_band": gamma_low_minus_one,
        "positive_universal_trace_weight_upper_at_registered_band": upper_scalar_weight,
        "universal_scalar_charge_to_tensor_normalization_upper": math.sqrt(upper_scalar_weight),
        "rotated_zero_helicity_residues_of_the_same_slow_source": list(rotated),
    }


def close(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(close(a, b) for a, b in zip(x, y))
    return math.isclose(x, y, rel_tol=1e-11, abs_tol=5e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif args.check:
        assert close(result, json.loads(path.read_text(encoding="utf-8")))
        print("3093: helicity split, calibrated pole transfer, zero-sector basis and Cassini band verified")
    else:
        print(json.dumps(result, indent=2))
