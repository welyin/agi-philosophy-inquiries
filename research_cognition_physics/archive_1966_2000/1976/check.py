"""Null stress and its finite-window variance on the genuine two-address optical code."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def optical_cell(levels, low, high):
    destroy = np.diag(np.sqrt(np.arange(1, levels)), 1)
    identity = np.eye(levels)
    # The other low-frequency rail is never merged into either local mode.
    electric = low*np.kron(destroy+destroy.T, identity) + high*np.kron(identity, destroy+destroy.T)
    normal_square = electric @ electric - (low*low+high*high)*np.eye(levels**2)
    energies = np.array([a+2*h for a in range(levels) for h in range(levels)])
    parity = np.diag([(-1)**(a+h) for a in range(levels) for h in range(levels)])
    assert np.allclose(parity @ normal_square @ parity, normal_square)
    vac, one_high, two_here = np.eye(levels**2)[[0,1,2*levels]]
    return electric, normal_square, energies, vac, one_high, two_here


def row(cell, period, bias, low, high):
    electric, normal_square, energies, vac, high_ray, low_pair = cell
    # Integration at fixed retarded-time window centred at zero. sinc(0)=1.
    frequency = energies[:,None] - energies[None,:]
    window = np.sinc(period*frequency)
    # Each column has a fixed spectator-rail count (0 or 2); all products retain it.
    double = np.column_stack([low_pair, vac])/math.sqrt(2)
    single = np.column_stack([high_ray, np.zeros_like(vac)])
    assert np.isclose(np.vdot(single,single),1) and np.isclose(np.vdot(double,double),1)
    means, variances, bell, no_bias_cross = [], [], [], None
    for b in (bias, -bias, 0.):
        stress = (4*normal_square+4*b*electric)*window + b*b*np.eye(len(vac))
        np.testing.assert_allclose(np.vdot(single, stress @ double), 0, atol=1e-12)
        grouped_means, grouped_vars = [], []
        for phase in (1., -1., 1j):
            state = (double+phase*single)/math.sqrt(2)
            acted = stress @ state
            mean = np.vdot(state,acted).real
            grouped_means.append(mean)
            grouped_vars.append(np.vdot(acted,acted).real-mean**2)
        np.testing.assert_allclose(grouped_means,grouped_means[0],atol=1e-11)
        means.append(grouped_means[0])
        variances.append(grouped_vars)
        crossed = np.vdot(stress @ single,stress @ double).real
        bell.append(crossed)
        if b == 0:
            no_bias_cross = crossed
        assert np.isclose(grouped_vars[2],(grouped_vars[0]+grouped_vars[1])/2)
    assert abs(no_bias_cross) < 1e-12
    witness = (variances[0][0]-variances[0][1]-variances[1][0]+variances[1][1])/4
    c1, c2 = np.sinc(period), np.sinc(2*period)
    expected = 32*bias*low**2*high*(c2**2+2*c1**2)
    np.testing.assert_allclose(witness, expected, atol=2e-11)
    np.testing.assert_allclose((bell[0]-bell[1])/2, expected, atol=2e-11)
    return dict(window_periods=period, mean_positive_bias_both_phases=means[0],
                positive_bias_variance_phase_plus_minus=variances[0][:2],
                signed_variance_contrast=witness, unreferenced_phase_contrast=no_bias_cross,
                fraction_of_short_window=(c2**2+2*c1**2)/3)


def normalize(value):
    if isinstance(value, dict):
        return {k: normalize(v) for k,v in value.items()}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return round(float(value), 10) or 0.


def calculate(cfg):
    old = json.loads((HERE / cfg["output_code"]).read_bytes())
    assert old["equal_energy_pump_and_single_output_in_half_quantum_units"] == [2, 2]
    assert old["whole_map_max_residual_rounded_12_places"] == 0
    detector = HERE.parent/"1972"/"check.py"
    channels = runpy.run_path(str(detector))["from_old_chain"](
        json.loads(detector.with_name("inputs.json").read_bytes()))
    recovered = channels.copy()
    recovered[1] = np.diag([1.,-1.]) @ channels[1]
    for s in (0, 1):
        for q in (0, 1):
            expected = [0.5, (-1)**q/math.sqrt(2), 0.5]
            np.testing.assert_allclose(recovered[:,s,2*s+q], expected, atol=1e-12)
            np.testing.assert_allclose(recovered[:,1-s,2*s+q], 0, atol=1e-12)
    low = cfg["low_mode_field_unit"]
    high = low*cfg["high_to_low_field_amplitude"]
    bias = low*cfg["signed_static_field_in_low_units"]
    tables = []
    for levels in (6, 7):
        cell = optical_cell(levels,low,high)
        tables.append(normalize([row(cell, t, bias, low, high) for t in cfg["window_lengths_in_retarded_periods"]]))
    assert tables[0] == tables[1]
    return tables[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    table = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    wire = (json.dumps(table,indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes()) != table:
            raise ValueError("Finite-window stress readings changed")
    else:
        path.write_bytes(wire)
    print("1976 verified",hashlib.sha256(wire).hexdigest()[:12])
