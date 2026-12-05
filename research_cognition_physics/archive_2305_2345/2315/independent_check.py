"""Verify physical carrier identity on a heralded ancestral emission, including failures."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def read_old_code():
    path = STAGE / "../archive_2268_2304/2283/check.py"
    spec = importlib.util.spec_from_file_location("original_six_spin_basis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.physical_basis()[:, 1:4]


def summaries(kraus, target, fourier):
    """Success and overlap probabilities per attempted preparation; do not renormalize each letter."""
    def success_in_basis(basis):
        return sum(np.sum(np.abs(np.diag((target @ basis).conj().T @ k @ basis))**2)
                   for k in kraus)/3
    s = sum(np.vdot(k, k).real for k in kraus)/3
    ent = sum(abs(np.trace(target.conj().T @ k))**2 for k in kraus)/9
    a, b = success_in_basis(np.eye(3)), success_in_basis(fourier)
    assert max(0, a+b-s)-1e-13 <= ent <= min(a, b)+1e-13
    return [round(float(x), 11) for x in (s, a, b, ent)]


def projector(basis, target):
    paths = [np.kron(v.conj(), target @ v) for v in basis.T]
    return sum(np.outer(v, v.conj()) for v in paths)


def calculate():
    code = read_old_code()
    eye = np.eye(3)
    identity64 = np.eye(64).reshape((2,)*6+(64,))
    cycle = identity64.transpose((4, 5, 0, 1, 2, 3, 6)).reshape(64, 64)
    phase = np.exp(2j*np.pi/3)
    internal_parity = [(np.eye(64)-identity64.swapaxes(i, i+1).reshape(64, 64))/2
                       for i in (0, 2, 4)]
    vals, vectors = np.linalg.eigh(internal_parity[1]-internal_parity[2])
    twist = (vectors*np.exp(2j*np.pi*vals/3)) @ vectors.conj().T
    x, z = np.roll(eye, 1, axis=0), np.diag(phase**np.arange(3))
    np.testing.assert_allclose(cycle @ code, code @ x, atol=2e-13)
    np.testing.assert_allclose(twist @ code, code @ z, atol=2e-13)
    fourier = phase**np.outer(np.arange(3), np.arange(3))/np.sqrt(3)
    weights = json.loads((STAGE/"2314/independent_results.json").read_bytes())[
        "isolated_loop_5_and_7_conditional_probabilities"]

    cases = {"actual_carrier": ((x, z), (eye, eye)),
             "sidecar_only": ((eye, eye), (x, z)),
             "opposite_sidecar": ((x, z), (x, z.conj()))}
    result = {}
    for name, (actions, side) in cases.items():
        joints = [np.kron(u, v) for u, v in zip(actions, side)]
        l_order, r_order = joints[1] @ joints[0], joints[0] @ joints[1]
        overlap = np.trace(l_order.conj().T @ r_order)/9
        tests = [summaries([np.sqrt(p)*u], target, fourier)
                 for p, u, target in zip(weights, actions, (x, z))]
        result[name] = {"tests_s_address_fourier_partner": tests,
                        "order_real_imag": [round(float(a), 11) for a in (overlap.real, overlap.imag)]}
    assert result["actual_carrier"]["order_real_imag"] == result["sidecar_only"]["order_real_imag"]
    assert result["opposite_sidecar"]["order_real_imag"] == [1, 0]
    for u in (x, z):
        a, b = projector(eye, u), projector(fourier, u)
        phi = u.T.reshape(-1)/np.sqrt(3)
        goal = np.outer(phi, phi.conj())
        np.testing.assert_allclose(a@b, goal, atol=3e-13)
        np.testing.assert_allclose(b@a, goal, atol=3e-13)
    lower_upper = {}
    for f in (.85, .91):
        # Errors I, Z, X, XZ implement all four correct/incorrect patterns.
        mass = [f, .94-f, .91-f, max(0, 1-.94-.91+f)]
        ks = [np.sqrt(p)*x @ w for p, w in zip(mass, (eye, z, x, x@z))]
        s, a, b, ent = summaries(ks, x, fourier)
        assert (s, a, b, ent) == (1, .94, .91, f)
        lower_upper[str(f)] = [s, a, b, ent]
    nonuniform = summaries([x @ np.diag([1, 2**-.5, 0])], x, fourier)
    return {"round": 2315, "loop_success_given_ready_clip_from_archive": weights,
            "tested_physical_pairs": [[1, 2], [3, 4], [5, 6]],
            "carrier_models": result, "both_sharp_examples_per_unit_s": lower_upper,
            "state_dependent_herald_example": nonuniform, "experimental": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    raw = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    path = HERE / "independent_results.json"
    if cli.parse_args().check:
        if path.read_bytes() != raw:
            raise SystemExit("2315 independent result mismatch")
    else:
        with path.open("xb") as file:
            file.write(raw)
    print("2315 independent", hashlib.sha256(raw).hexdigest()[:12])
