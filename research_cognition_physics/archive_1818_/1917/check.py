"""Classify ordered birth rules and run a finite co-located exchange/return probe."""

import argparse
import hashlib
import importlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"


def determinant(matrix):
    return matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]


def enumerate_rules():
    tables = []
    for rule in itertools.product(itertools.product((0, 1), repeat=2), repeat=2):
        if not all(1-t in row for t, row in enumerate(rule)):
            continue
        slopes, scalar_phases = [], []
        for t, (l, r) in enumerate(rule):
            slopes.append([int(t == j)-int(l == j)+int(r == j) for j in (0, 1)])
            scalar_phases.append([int(t == j)-int(l == j)-int(r == j) for j in (0, 1)])
        assert determinant(scalar_phases) != 0
        tables.append({"rule": [list(pair) for pair in rule], "slope_determinant": determinant(slopes),
                       "common_phase_determinant": determinant(scalar_phases)})
    surviving = [entry["rule"] for entry in tables if entry["slope_determinant"] == 0]
    assert surviving == [[[0, 1], [0, 0]], [[1, 1], [1, 0]]]
    return tables


def verify_exact_group(config):
    sys.path.insert(0, str(SEEDS))
    try:
        encoder = importlib.import_module(Path(config["seed"]).stem).ENCODE
    finally:
        sys.path.pop(0)
    basis = np.array([[1, 1], [1j, -1j]])/math.sqrt(2)
    flip = np.array([[0, 1], [1, 0]])
    for angle, swap in itertools.product((0, 0.197, math.pi/2, 2.8), (False, True)):
        perm = flip if swap else np.eye(2)
        charge = perm @ np.diag([np.exp(1j*angle), np.exp(-1j*angle)])
        neutral = basis @ perm @ basis.conj().T
        charged = basis @ charge @ basis.conj().T
        for parent, left, right in ((neutral, charged, charged), (charged, charged, neutral)):
            assert np.allclose(np.kron(left, right) @ encoder, encoder @ parent, atol=1e-13, rtol=0)
    return encoder, basis


def return_test(program, encoder, basis):
    r = program["polarization_of_independent_neutral_feeds"]
    theta = program["requested_angle_over_pi"]*math.pi
    sigma = np.diag([(1+r)/2, (1-r)/2])
    # Prepare the two real program legs by the seed itself and trace its unused partner.
    prepared = encoder @ basis @ sigma @ basis.conj().T @ encoder.conj().T
    recovered_sigma = basis.conj().T @ np.trace(prepared.reshape(2,2,2,2), axis1=1, axis2=3) @ basis
    assert np.allclose(recovered_sigma, sigma)
    swap = np.eye(4).reshape(2,2,2,2).swapaxes(0,1).reshape(4,4)
    bell = np.array([0,1,1,0])/math.sqrt(2)
    target = np.outer(bell, bell)
    rows = []
    for n in program["program_counts"]:
        delta = 2*theta/(n*r)
        c, s = math.cos(delta), math.sin(delta)
        gate = c*np.eye(4)-1j*s*swap
        # Order is fresh program, target C, untouched conjugate witness.
        joint_gate = np.kron(gate, np.eye(2))
        rho = target.copy()
        for _ in range(n):
            evolved = joint_gate @ np.kron(sigma,rho) @ joint_gate.conj().T
            rho = np.trace(evolved.reshape(2,4,2,4), axis1=0, axis2=2)
        returned = np.trace(target @ rho).real
        fail = rho[0,0].real+rho[3,3].real
        assert abs(fail-(1-c**(2*n))/2) < 1e-12
        assert abs(returned-(1+c**(2*n))/4-((c*c-1j*r*c*s)**n).real/2) < 1e-12
        rows.append([n, round(float(returned),10), round(float(fail),10)])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    encoder, basis = verify_exact_group(config)
    data = {"strongly_connected_ordered_rules": enumerate_rules(),
            "samples_return_to_same_neutral_fringe_and_off_code_probability": return_test(
                config["phase_implementation_example"], encoder, basis)}
    wire = json.dumps(data, indent=2) + "\n"
    output = HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(output.read_text(encoding="utf8")) == data
    else:
        output.write_text(wire, encoding="utf8")
    print("1917 main", hashlib.sha256(wire.encode()).hexdigest()[:12])
