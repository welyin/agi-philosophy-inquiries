"""Test a spin-only twirl on actual emissions and predict the separate loaded force."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def exchange_operators():
    eye = np.eye(16)
    basis = eye.reshape(2, 2, 2, 2, 16)
    return eye, basis.transpose(2, 1, 0, 3, 4).reshape(16, 16), basis.transpose(0, 3, 2, 1, 4).reshape(16, 16)


def setup():
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    paulis = [eye, x, 1j * x @ z, z]
    physical = [np.kron(np.kron(p, eye), np.eye(4)) for p in paulis]
    encoded = [np.kron(np.kron(p, hidden), np.eye(4)) for p, hidden in zip(paulis, [eye, x, x, eye])]
    return physical, encoded


def expectation(operator, state):
    return float(np.trace(operator @ state).real)


def average(gates, state):
    return sum(gate @ state @ gate.conj().T for gate in gates) / len(gates)


def trial(state, gates, operators):
    eye, spin, hidden = operators
    odd = (eye - spin @ hidden) / 2
    fraction = expectation(odd, state)
    accepted = odd @ state @ odd / fraction
    return {
        "initial_fraction": fraction,
        "pre_twirl_fraction": expectation(odd, average(gates, state)),
        "post_spin_singlet": expectation((eye-spin)/2, accepted),
        "post_twirl_fraction": expectation(odd, average(gates, accepted)),
    }


def check_channels(seed):
    rng = np.random.default_rng(seed)
    operators = exchange_operators()
    eye, spin, hidden = operators
    physical, encoded = setup()
    residual = 0.
    for _ in range(20):
        amplitudes = rng.normal(size=(16, 9)) + 1j * rng.normal(size=(16, 9))
        joint = amplitudes @ amplitudes.conj().T
        joint /= np.trace(joint)
        vals = trial(joint, physical, operators)
        direct = .5 - expectation(hidden, joint)/4
        label_from_post = 1.5-2*vals["post_twirl_fraction"]
        residual = max(residual, abs(vals["pre_twirl_fraction"]-direct), abs(vals["post_spin_singlet"]-label_from_post))
    assert residual < 1e-12
    cases = {}
    for name, one, pulses in [
            ("spin_only_clean", [.5, 0, .5, 0], physical),
            ("spin_only_hidden_copy", [.5, 0, 0, .5], physical),
            ("encoded_control_hidden_copy", [.5, 0, 0, .5], encoded)]:
        cases[name] = trial(np.kron(np.diag(one), np.diag(one)), pulses, operators)
    return cases


def forces(x0, xm, halfwidth, fs, fractions):
    vals = [x + a/f*(y-x) for x,y,f,a in itertools.product(
        [x0-halfwidth,x0+halfwidth], [xm-halfwidth,xm+halfwidth], fs, fractions)]
    return [min(vals),max(vals)]


def calculate(cfg):
    raw = cfg["twirled_raw_same_port_center"]
    margin = cfg["raw_stat_halfwidth"] + cfg["raw_systematic_halfwidth"]
    gamma_min = min(4*t*(1-t) for t in cfg["splitter_T"])
    gate_error = cfg["twirl_trace_error"]
    state_error = cfg["herald_output_trace_distance_to_true_filter"]
    original = cfg["corrected_original_odd"]
    hidden_bad = min(1., max(0., 2*((raw+margin)/gamma_min + gate_error) - .5))
    post_bad = min(1., hidden_bad/original[0] + state_error)
    # True collected output before the second twirl is within state_error of the ideal herald.
    fractions = [max(0., .25-gate_error), min(1., .25+post_bad/2+gate_error)]
    separable = [max(0., .5-state_error/2-gate_error), 1.]
    sheet = read(cfg["sheet"])["settings"]
    rows = {}
    for k in cfg["temperature_and_position"]:
        x0, xm = sheet[k]["calibration_zero_mix"]
        target = forces(x0, xm, cfg["force_reference_halfwidth_aN"], original, fractions)
        rival = forces(x0, xm, cfg["force_reference_halfwidth_aN"], original, separable)
        # Use conservative outer boxes so the same calibration cannot overstate a separation.
        gap = max(0., target[0]-rival[1], rival[0]-target[1])
        rows[k] = {"predicted_true_force_aN": target, "separable_spin_true_force_aN": rival,
                   "clearance_after_two_meter_margins_aN": max(0., gap-2*cfg["force_holdout_halfwidth_aN"])}
    n = math.ceil(math.log(2/cfg["independent_samples_failure"])/(2*cfg["raw_stat_halfwidth"]**2))
    return {"initial_hidden_odd_upper": hidden_bad, "actual_heralded_singlet_lower": 1-post_bad,
            "post_twirl_odd_interval": fractions, "spin_separable_odd_floor": separable[0],
            "starts_for_one_twirl_calibration": n, "settings": rows,
            "matrix_cases": check_channels(cfg["seed"])}


def agrees(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(agrees(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate(read("inputs.json"))
    if parser.parse_args().check:
        assert agrees(result,read("results.json"))
        print("3799 spin twirl, two reference forces and encoded-pulse counterexample verified")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
