"""Fixed pulses, local retiming, and a fixed source with three-outcome steering."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

source = Path(__file__).resolve().parents[1] / "2670" / "check.py"
spec = importlib.util.spec_from_file_location("chain", source)
chain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chain)
pi = np.pi
h = chain.h
eye = np.eye(2)
X = eye[::-1]


def rx(a):
    return np.cos(a)*eye-1j*np.sin(a)*X


def execute(v, pulses):
    v = v.copy()
    for a, b, t in pulses:
        if abs(t/h-round(t/h)) > 1e-12:
            assert (a, b) in [(0, 1), (3, 4)]
        i, j = chain.pairs(a, b)
        p, q = v[i], v[j]
        c, s = np.cos(t), -1j*np.sin(t)
        v[i], v[j] = c*p+s*q, c*q+s*p
    return v


def flip(block):
    return [(3*block+1, 3*block+2, pi)]


def slot(block, phase):
    # The two stations have different repeatable local clock profiles.
    exponent = (1.3, 2.7)[block]
    stop = (phase/pi)**(1/exponent)
    active = pi*stop**exponent
    q = flip(block)
    return chain.x(block, active)+q+chain.x(block, pi-active)+q


def variable(block, angle):
    if block == 2:
        travel = chain.swap(2, 1)
        return travel+variable(1, angle)+chain.dagger(travel)
    assert abs(angle) <= pi
    first, second = pi/2+angle/4, pi/2-angle/4
    return slot(block, first)+flip(block)+slot(block, second)+flip(block)


def turn_y(block, angle):
    return chain.z(block, -h)+variable(block, angle)+chain.z(block, h)


def readout(angle, phase):
    # B local laboratory includes C, initially zero. Rotate C iff B is zero.
    gate = chain.cx(1, 2)
    arm = turn_y(2, angle/2)
    filter_steps = arm+gate+arm+chain.dagger(gate)
    rz = chain.y(1, h)+variable(1, phase)+chain.y(1, -h)
    hadamard = flip(1)+chain.y(1, h)
    return filter_steps+rz+hadamard


def collect(v):
    coeff = v[chain.logical].reshape(2, 2, 2, 2)
    parts = [coeff[:, :, 1].reshape(2, -1), coeff[:, 0, 0], coeff[:, 1, 0]]
    return [a @ a.conj().T for a in parts]


def check(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=0)


def cantor_pair(angle, depth):
    # A grid of two-fragment differences, using balanced ternary.
    unit = 4*pi*3.**(-depth)
    count = round(angle/unit)
    left = right = 0.
    for j in range(depth, 0, -1):
        digit = (count+1) % 3 - 1
        count = (count-digit)//3
        if digit == 1:
            left += 2*pi*3.**(-j)
        elif digit == -1:
            right += 2*pi*3.**(-j)
    assert count == 0
    return left, right


def run():
    columns = chain.embed(np.eye(16))
    a, b = -.47, .91
    independent = variable(0, a)+variable(1, b)
    tensor = np.kron(np.kron(rx(a), rx(b)), np.eye(4))
    check(execute(columns, independent), columns @ tensor)
    p = .64
    prep = turn_y(1, np.arccos(np.sqrt(p)))+chain.cx(1, 0)
    mother = execute(columns[:, 0], prep)
    settings = [(0., .39, .21), (.53, .76, -.91), (-1.11, 1.17, 1.02)]
    probabilities = []
    for own, angle, phase in settings:
        target = rx(own)
        steps = readout(angle, phase)
        assert all(a >= 3 and b >= 3 for a, b, _ in steps)
        data = collect(execute(mother, variable(0, own)+steps))
        expected = [target @ [np.sqrt(p)*np.sin(angle), 0]]
        for k in [1, -1]:
            expected.append(target @ [np.sqrt(p/2)*np.cos(angle),
                                      k*np.exp(2j*phase)*np.sqrt((1-p)/2)])
        for member, vector in zip(data, expected):
            check(member, np.outer(vector, vector.conj()))
        check(sum(data), target @ np.diag([p, 1-p]) @ target.conj().T)
        probabilities.append([round(float(np.trace(m).real), 10) for m in data])
    rows = []
    for depth in [3, 6, 9, 12]:
        actual = 0.
        for angle in np.linspace(-pi, pi, 121):
            s, t = cantor_pair(angle, depth)
            actual = max(actual, abs(2*(s-t)-angle))
        bound = 2*pi*3.**(-depth)
        assert actual <= bound+2e-14
        rows.append([depth, round(actual, 11), round(bound, 11)])
    return dict(round=2679, columns=16, physical_words=len(columns),
                outcome_probabilities=probabilities, ternary_angle_errors_and_bounds=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    result = run()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(2679, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
