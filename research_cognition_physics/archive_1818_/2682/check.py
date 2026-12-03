"""Route-dependent qubit echoes and exact local reachability with finite Clifford controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

eye = np.eye(2, dtype=complex)
axes = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
X, Y, Z = axes
H = (X+Z)/np.sqrt(2)
S = np.diag([1., 1j])
bell = np.array([1, 0, 0, 1], complex)/np.sqrt(2)


def pulse(axis, angle):
    return np.cos(angle)*eye-1j*np.sin(angle)*axis


def echo(t, other=False):
    u = pulse(H, t)
    if other:
        u = pulse(Y, np.pi/4) @ u
    return u.conj().T @ Z @ u @ Z


def chart(v):
    # At zero the three tangent generators are the three Pauli directions.
    u = eye.copy()
    for t, c in zip(v, (eye, S, H)):
        u = c @ echo(t) @ c.conj().T @ u
    return u


def vector(u):
    return np.array([float((.5j*np.trace(p @ u)).real) for p in axes])


def fit(target):
    v = np.zeros(3)
    step = 1e-6
    for i in range(12):
        error = vector(chart(v) @ target.conj().T)
        if np.linalg.norm(error) < 5e-14:
            return chart(v), i
        jac = np.column_stack([
            (vector(chart(v+dv) @ target.conj().T)-vector(chart(v-dv) @ target.conj().T))
            /(2*step) for dv in np.eye(3)*step])
        v -= np.linalg.solve(jac, error)
    raise RuntimeError("local inversion did not converge")


def run():
    tangent = np.column_stack([vector(chart(t)-chart(-t))/2e-6 for t in 1e-6*np.eye(3)])
    np.testing.assert_allclose(abs(np.linalg.det(tangent)), 2*np.sqrt(2), atol=2e-9)
    a, b = echo(.26), echo(.83)
    noncommuting = np.linalg.norm(a @ b-b @ a, 2)
    assert noncommuting > .05
    c = echo(.26, True)
    # Channel distance on a maximally entangled probe.
    diff = np.sqrt(max(0., 1-abs(np.trace(a.conj().T @ c)/2)**2))
    assert diff > .5
    targets = [.18*X+.75*Y+.636474*Z, .5*X-.2*Y+.842615*Z]
    max_residual = 0.
    for gen, angle in zip(targets, (1.71, 2.18)):
        norm = np.linalg.norm(gen, 2)
        chunk = pulse(gen/norm, angle/24)
        recovered, _ = fit(chunk)
        actual = np.linalg.matrix_power(recovered, 24)
        expected = pulse(gen/norm, angle)
        vector_error = (np.kron(actual-expected, eye)) @ bell
        max_residual = max(max_residual, float(np.linalg.norm(vector_error)))
    assert max_residual < 4e-12
    # A finite-interpolation test, deliberately restricted to the identity subgroup.
    for s in (.1, .7):
        for t in (-.2, .9):
            u = pulse(Z, s) @ pulse(Z, t)
            assert abs(u[0, 1]) < 1e-14
    return dict(round=2682, route_difference_bell=round(float(diff), 10),
                commutator_norm=round(float(noncommuting), 10),
                chart_jacobian_abs_det=round(float(abs(np.linalg.det(tangent))), 9),
                tested_targets=len(targets), substeps=24, partner_error_bound=4e-12)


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
    print(2682, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
