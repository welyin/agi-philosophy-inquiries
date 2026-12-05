"""Same receiver, retained physical flag, and independently surveyed shutter."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def entropy(state):
    eig = np.linalg.eigvalsh(state)
    assert eig[0] > -1e-11
    positive = eig[eig > 1e-14]
    return -positive @ np.log(positive)


def bloch(x, y, z):
    return np.array([[1+z, x-1j*y], [x+1j*y, 1-z]], complex)/2


def receiving_isometry(contrast):
    # Axes are the transferred unknown material, its flag, the physical shutter.
    V = np.zeros((2, 2, 2, 2), complex)
    for level, z in enumerate((1, -1)):
        for flag, sign in enumerate((-1, 1)):
            V[level, flag, flag, level] = np.sqrt((1+sign*contrast*z)/2)
    return V.reshape(8, 2)


def receive(rho, V):
    out = (V @ rho @ V.conj().T).reshape(2, 2, 2, 2, 2, 2)
    reduced = np.einsum("aijbij->ab", out)
    opened = np.trace(
        out[:, :, 1, :, :, 1].reshape(4, 4)).real
    return reduced, opened


def thermal_run(gap, contrast, data, rng):
    beta = data["beta"]
    area = data["area"]
    p0 = 1/(1+np.exp(beta*gap))
    ref = np.diag([p0, 1-p0])
    V = receiving_isometry(contrast)
    assert np.allclose(V.conj().T @ V, np.eye(2))
    _, start = receive(ref, V)
    p = p0 + data["matched_energy"]/gap
    rho = np.diag([p, 1-p])
    endstate, opened = receive(rho, V)
    heat = gap*(endstate[0,0].real-p0)
    deltaA = area*(opened-start)
    residual = beta*heat - (entropy(endstate)-entropy(ref))
    lam = np.sqrt(1-contrast**2)
    worst_error = 0.
    for _ in range(data["random_states"]):
        xyz = rng.normal(size=3)
        xyz *= rng.uniform(0, .96)/np.linalg.norm(xyz)
        state = bloch(*xyz)
        out, flag = receive(state, V)
        formula = state * np.array([[1, lam], [lam, 1]])
        assert np.allclose(formula, out)
        q = gap*(state[0,0].real-p0)
        rel = -entropy(out)-sum(out.diagonal().real*np.log(ref.diagonal()))
        quadratic = np.linalg.norm(out-ref, "fro")**2/min(ref.diagonal())
        assert -1e-11 <= rel <= quadratic+1e-11
        errors = [abs(beta*q-rel-entropy(out)+entropy(ref)),
                  abs(area*(flag-start)-area*contrast*q/gap)]
        worst_error = max(worst_error, *errors)
    assert worst_error < 1e-12
    return {"gap": gap, "contrast": contrast, "p_ref": round(float(p0), 9),
            "heat": round(float(heat), 9), "area_change": round(float(deltaA), 9),
            "relative_entropy_remainder": round(float(residual), 9)}


def check_gradient(contrast):
    V = receiving_isometry(contrast)
    lam = np.sqrt(1-contrast**2)

    def excess(coords):
        state = bloch(*coords)
        return entropy(receive(state, V)[0])-entropy(state)

    def f(length):
        return 1. if length == 0 else np.arctanh(length)/length

    out = []
    step = 1e-5
    for xyz in (np.array([.4, 0., -.2]), np.array([0., 0., -1/3])):
        shrunk = xyz * [lam, lam, 1]
        grad = f(np.linalg.norm(xyz))*xyz - f(np.linalg.norm(shrunk))*shrunk*[lam, lam, 1]
        numerical = [(excess(xyz+step*axis)-excess(xyz-step*axis))/(2*step)
                     for axis in np.eye(3)]
        assert np.allclose(numerical, grad, atol=1e-9)
        out.append(np.round(grad, 8).tolist())
    assert out[0][0] > 0 and not any(out[1])
    return out


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(data["seed"])
    gaps, contrasts = data["energy_gaps"], data["contrasts"]
    results = [thermal_run(gap, eta, data, rng) for gap, eta in zip(gaps, contrasts)]
    other = thermal_run(gaps[1], data["alternative_second_contrast"], data, rng)
    assert results[0]["area_change"] == results[1]["area_change"] == 2*other["area_change"]
    return {"round": 2742, "frozen_s": round(data["beta"]*gaps[0]/(data["area"]*contrasts[0]), 9),
            "qualified_gains": results, "alternate_second_receiver": other,
            "excess_gradient_at_coherent_and_thermal_reference": check_gradient(contrasts[0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode()
    path = HERE/"results.json"
    if args.check:
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    print("2742 main", hashlib.sha256(payload).hexdigest()[:12])
