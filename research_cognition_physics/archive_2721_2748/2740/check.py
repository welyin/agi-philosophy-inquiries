"""Test a one-edge qutrit transport isometry, endpoint flux, and old partners."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def tens(*factors):
    result = np.ones((1, 1), complex)
    for matrix in factors:
        result = np.kron(result, matrix)
    return result


def projector(vec):
    return np.outer(vec, vec.conj())


def traced_edge(pure):
    flat = pure.reshape(9, -1)
    return flat @ flat.conj().T


def trace_dist(a, b):
    return sum(abs(np.linalg.eigvalsh(a-b))) / 2


def evaluate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    d = cfg["d"]
    eye = np.eye(d, dtype=complex)
    x = np.roll(eye, 1, axis=0)
    z = np.diag(np.exp(2j*np.pi*np.arange(d)/d))
    omega = eye.flatten() / math.sqrt(d)
    # Output factors B, left edge and right edge, applied to any S input.
    arm = np.zeros((d**3, d), complex)
    for i in range(d):
        for j in range(d):
            arm[np.ravel_multi_index((j,i,j),(d,d,d)),i] = 1 / math.sqrt(d)
    assert np.allclose(arm.conj().T @ arm, eye)
    contact = np.zeros((d+d**3, d+d**3), complex)
    contact[d:,:d] = arm
    contact[:d,d:] = arm.conj().T
    energy, basis = np.linalg.eigh(cfg["contact_rate"] * contact)
    tau = math.pi / (2 * cfg["contact_rate"])
    u = (basis * np.exp(-1j*tau*energy)) @ basis.conj().T
    assert np.allclose(u[d:,:d], -1j*arm)
    for w in (x,z):
        assert np.allclose(tens(eye,w,eye) @ arm, arm @ w)
        assert np.allclose(tens(w,eye,w.conj()) @ arm, arm)
    actual = np.kron(eye, arm) @ omega
    assert np.allclose(traced_edge(actual), np.eye(d*d)/(d*d))
    assert np.allclose(np.kron(eye, arm.conj().T) @ actual, omega)
    tests = [tens(w.conj(),eye,w,eye) for w in (x,z)]
    tests += [tens(eye,w,eye,w.conj()) for w in (x,z)]
    direct = np.kron(omega, np.eye(d*d, dtype=complex)[:,0])
    direct_fails = []
    for gate in tests:
        assert np.linalg.norm(gate @ actual - actual) < 1e-12
        fails = np.linalg.norm(gate @ direct - direct)**2 / 3
        direct_fails.append(round(float(fails),10))
    assert np.allclose(direct_fails,2/3)

    rng = np.random.default_rng(cfg["seed"])
    for weight in [0.0,0.001,0.13,0.95]:
        other = rng.normal(size=d**4) + 1j*rng.normal(size=d**4)
        other -= actual * np.vdot(actual,other)
        other /= np.linalg.norm(other)
        near = math.sqrt(1-weight)*actual + math.sqrt(weight)*other
        errors = [np.linalg.norm(g @ near - near)**2 / 3 for g in tests]
        bound = 2/3 * sum(math.sqrt(3*e) for e in errors)
        assert trace_dist(traced_edge(near),np.eye(9)/9) <= bound+1e-12

    plus = np.ones(d)/math.sqrt(d)
    zero = np.eye(d)[:,0]
    max_success_sum = np.linalg.eigvalsh(projector(plus)+projector(zero))[-1]
    assert abs(max_success_sum - (1+1/math.sqrt(d)))<1e-12
    budget = cfg["error_per_setting"]
    delta = 8/3*math.sqrt(3*budget)
    return {"round":2740,"endpoint_material_settings":4,
            "active_link_dimension":d**2,"sufficient_link_with_separate_vacuum":d**2+1,
            "joint_return_on_bare_old_and_new_material":round(float(np.vdot(omega,traced_edge(actual)@omega).real),10),
            "return_after_edge_assisted_inverse":1.0,
            "ordinary_bare_identity_endpoint_failure_rates":direct_fails,
            "minimum_sum_of_two_classical_flux_errors":round(2-max_success_sum,10),
            "sufficient_uniform_failure_limit_for_active_dimension_nine":round(1/1728,10),
            "per_setting_example":budget,"bound_from_example":round(delta,10),
            "lower_bound_dimension_example":math.ceil(9*(1-delta)),
            "contact_duration":round(tau,10)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==raw
    else:
        path.write_bytes(raw)
    print("2740 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
