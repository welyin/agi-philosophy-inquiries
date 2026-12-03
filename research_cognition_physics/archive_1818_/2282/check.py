"""Six physical addresses from two pairs on the same prepared tree."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def material(path):
    spec = spec_from_file_location("inherited_material", HERE / path)
    original = module_from_spec(spec)
    spec.loader.exec_module(original)
    return original.material()


def evolution(swap, t):
    return np.cos(t)*np.eye(len(swap)) - 1j*np.sin(t)*swap


def address_effects(code, ports):
    effects = []
    for edge in combinations(ports, 2):
        word = sum(2**(len(ports)-1-pos) for pos, port in enumerate(ports) if port in edge)
        row = code[word]
        effects.append((edge, np.outer(row.conj(), row)))
    return effects


def square_root(effect):
    values, basis = np.linalg.eigh(effect)
    return (basis*np.sqrt(np.maximum(values, 0))) @ basis.conj().T


def expectation(state, op):
    return float(np.trace(state @ op).real)


def rounded(numbers):
    return (np.round(numbers, 12) + 0.).tolist()


def run():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    code, (_, swap23) = material(cfg["material"])
    ports = cfg["spin_order"]
    edges, sharp = zip(*address_effects(code, ports))
    sharp = np.array(sharp)
    eye = np.eye(2)
    zero = np.zeros((2, 2))
    np.testing.assert_allclose(sharp.sum(axis=0), eye, atol=2e-14)
    for k in range(3):
        np.testing.assert_allclose(sharp[k], sharp[-1-k], atol=2e-14)
        np.testing.assert_allclose(np.linalg.eigvalsh(sharp[k]), [0, 1/3], atol=2e-14)
    axes = 6*sharp[:3]-eye
    gram = [[np.trace(a@b)/2 for a in axes] for b in axes]
    np.testing.assert_allclose(gram, 1.5*np.eye(3)-.5, atol=2e-14)
    for i in ports:
        np.testing.assert_allclose(sum(e for a, e in zip(edges, sharp) if i in a), eye/2, atol=2e-14)
    t = np.pi*cfg["selector_pulse_over_pi"]
    native = evolution(swap23, t)
    cut = set(cfg["cut_moved_ports"])
    crossing = np.array([len(cut.intersection(e)) == 1 for e in edges])
    pe = cfg["excited_thermal_probability"]
    angle = np.pi*cfg["crossing_exchange_angle_over_pi"]
    calibration = json.loads((HERE.parent / "2280/inputs.json").read_bytes())
    p, d = calibration["initial_thermal_excited"]
    k, l = calibration["angle_at_one_step_over_pi"]
    np.testing.assert_allclose([pe, angle], [p/d, np.pi*k/l])
    arrived = pe + (1-2*pe)*np.sin(angle/2)**2*crossing
    heat_rates = np.stack([pe*(1-arrived), (1-pe)*(1-arrived)+pe*arrived, (1-pe)*arrived], axis=1)
    np.testing.assert_allclose(heat_rates.sum(axis=1), 1.)
    h = (heat_rates[:, 2]-heat_rates[:, 0])[crossing][0]
    assert abs(h-1/8) < 1e-14
    table = {}
    for sign in (-1, 1):
        prepared = evolution(swap23, sign*t) @ code[:, 0]
        for extra in (0, 1):
            state = native @ prepared if extra else prepared
            logical = code.T @ state
            prob = np.array([expectation(np.outer(logical, logical.conj()), e) for e in sharp])
            np.testing.assert_allclose(prob.sum(), 1.)
            # The laboratory selector simply counts the 6 physical words of weight two.
            np.testing.assert_allclose(np.abs(state[np.array([12, 10, 9, 6, 5, 3])])**2, prob, atol=2e-14)
            table[f"first_sign_{sign}_extra_pulse_{extra}"] = {
                "addresses": rounded(prob), "cut_heat_in_gap_units": round(float(h*prob@crossing), 12)}
    np.testing.assert_allclose(table["first_sign_-1_extra_pulse_0"]["addresses"],
                               table["first_sign_1_extra_pulse_0"]["addresses"])
    assert abs(table["first_sign_-1_extra_pulse_1"]["cut_heat_in_gap_units"]-h) < 1e-13
    assert abs(table["first_sign_1_extra_pulse_1"]["cut_heat_in_gap_units"]-h/2) < 1e-13

    eta = cfg["strength"]
    effects = eta*sharp + (1-eta)*eye/6
    instruments = [square_root(e) for e in effects]
    np.testing.assert_allclose(sum(k.conj().T@k for k in instruments), eye, atol=2e-14)
    bell = np.array([1, 0, 0, 1])/np.sqrt(2)
    reference_fidelity = sum(abs(bell @ np.kron(k, eye) @ bell)**2 for k in instruments)
    retention = (1+np.sqrt(1-eta**2))/2
    np.testing.assert_allclose(reference_fidelity, retention)
    def forget(state):
        return sum(k @ state @ k.conj().T for k in instruments)

    # Carry the signed heat record as an unnormalized density, with all no-clicks included.
    equilibrium = eye/2
    heat_after = sum(h*c*k @ equilibrium @ k.conj().T for c, k in zip(crossing, instruments))
    mean_heat = np.trace(heat_after).real
    centered = heat_after-mean_heat*equilibrium
    lag = {}
    for order in range(1, max(cfg["lag_orders"])+1):
        if order in cfg["lag_orders"]:
            cov = sum(h*c*expectation(centered, e) for c, e in zip(crossing, effects))
            np.testing.assert_allclose(cov, h*h*eta**2*retention**(order-1)/9, atol=2e-14)
            lag[str(order)] = round(float(cov), 12)
        centered = forget(centered)

    # Real heat-receiver rise sends a permutation to the *same* selector, before its next read.
    small_swap = code.T @ swap23 @ code
    flagged = sum(p*k@equilibrium@k.conj().T for p, k in zip(heat_rates[:, 2], instruments))
    next_state = equilibrium-flagged+small_swap@flagged@small_swap.T
    replay = equilibrium.copy()
    actual = sum(h*c*expectation(next_state, e) for c, e in zip(crossing, effects))
    independent_replay = sum(h*c*expectation(replay, e) for c, e in zip(crossing, effects))
    rising_contrast = heat_rates[crossing][0, 2]-heat_rates[~crossing][0, 2]
    np.testing.assert_allclose(independent_replay-actual, h*eta**2*rising_contrast/6, atol=2e-14)
    np.testing.assert_allclose(axes.sum(axis=0), zero, atol=2e-14)
    supply = cfg["supply_numerator"] / cfg["supply_denominator"]
    return {"edge_order": [list(e) for e in edges], "single_material_preparation": table,
            "sharp_edge_region_max_probability": 1/3,
            "partner_fidelity_at_strength": round(float(reference_fidelity), 12),
            "direct_heat_difference_per_loaded_sixteen_leaves": round(supply*h/2, 12),
            "lag_covariances_in_squared_gap_units": lag,
            "first_rise_probability": round(float(np.trace(flagged)), 12),
            "second_heat_with_own_rise": round(float(actual), 12),
            "second_heat_with_independently_replayed_rise": round(float(independent_replay), 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2)+"\n").encode()
    target = HERE / "results.json"
    if parser.parse_args().check:
        if data != target.read_bytes():
            raise SystemExit("Address, partner or feedback prediction changed")
    else:
        target.write_bytes(data)
    print("2282", sha256(data).hexdigest()[:12])
