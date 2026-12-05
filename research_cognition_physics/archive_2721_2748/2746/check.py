"""Heat stored in the actual boundary cell and an independently surveyed area."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def equilibrium(log_weights):
    eig, basis = np.linalg.eigh(log_weights)
    weights = np.exp(eig - max(eig))
    return (basis * (weights/sum(weights))) @ basis.conj().T


def log_state(rho):
    eig, basis = np.linalg.eigh(rho)
    assert min(eig) > 0
    return (basis*np.log(eig)) @ basis.conj().T


def mean(operator, rho):
    return float(np.trace(operator @ rho).real)


def entropy(rho):
    return -mean(log_state(rho), rho)


def span(operator):
    eig = np.linalg.eigvalsh(operator)
    return float(eig[-1] - eig[0])


def evaluate(H, area, data, t, rng):
    heat = data["beta"]*H
    scaled_area = data["frozen_s"]*area
    R = heat-scaled_area
    tau = equilibrium(-heat)
    first = equilibrium(-heat+t*heat)
    second = equilibrium(-heat+t*scaled_area)
    J = mean(R, first-second)
    symmetric_relative_entropy = mean(log_state(first)-log_state(second), first-second)
    assert abs(t*J-symmetric_relative_entropy) < 1e-12
    spread = span(R)
    # A lower bound for the least eigenvalue along the whole interpolation.
    lower = np.exp(-max(span(-heat+t*heat), span(-heat+t*scaled_area)))/len(H)
    certified = np.sqrt(2*max(J, 0)/(t*lower))
    assert spread <= certified+1e-10
    errors = []
    for _ in range(data["held_out_states"]):
        draw = rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2))
        rho = draw @ draw.conj().T
        rho = rho/np.trace(rho)
        # The cargo is physically swapped onto a fresh cell prepared in tau.
        delta = rho-tau
        half_trace = sum(abs(np.linalg.eigvalsh(delta)))/2
        energy = mean(heat, delta)
        relative = mean(log_state(rho)-log_state(tau), rho)
        assert abs(energy-relative-entropy(rho)+entropy(tau)) < 1e-11
        error = abs(mean(R, delta))
        assert error <= half_trace*certified+1e-10
        errors.append(error)
    if t == 1:
        assert abs(J-spread*np.tanh(spread/2)/2) < 1e-12
    values = {"t":t, "J":J, "symmetrized_relative_entropy":symmetric_relative_entropy,
              "spectral_spread":spread, "certified_upper":certified,
              "greatest_sampled_future_residual":max(errors)}
    return {k:round(float(v),9) for k,v in values.items()}


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    # Open/closed areas in energy-diagonal order, measured by a separate screen.
    area = np.diag(data["surveyed_areas"][::-1])
    diagonal = np.diag(data["energy_levels_diagonal"])
    mixing = data["transverse_hopping"]*np.array([[0.,1.],[1.,0.]])
    rng = np.random.default_rng(data["random_seed"])
    return {"round":2746, "matched":[evaluate(diagonal,area,data,t,rng) for t in data["tilts"]],
            "tunnelling":[evaluate(diagonal+mixing,area,data,t,rng) for t in data["tilts"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert target.read_bytes()==payload
    else:
        target.write_bytes(payload)
    print("2746 main",hashlib.sha256(payload).hexdigest()[:12])
