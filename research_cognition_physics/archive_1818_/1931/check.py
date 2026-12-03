"""Reciprocal material reader on one fixed total-energy shell; rates include reverse heralds."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANGLES = np.pi * np.arange(4) / 2


def make_state(diagonal, coherence):
    return np.array([[diagonal[0], coherence], [coherence.conjugate(), diagonal[1]]], complex)


def positive_root(matrix):
    eig, vectors = np.linalg.eigh(matrix)
    assert min(eig) >= -1e-13
    return (vectors*np.sqrt(np.maximum(eig, 0))) @ vectors.conj().T


def physical_scan(config, visibility, reader_cross, source_flip=1, reader_flip=1):
    p = config["source_A_weight"]
    x = source_flip * visibility * math.sqrt(p*(1-p)) * np.exp(1j*config["source_phase"])
    rho = make_state([p, 1-p], x)
    e = reader_flip * reader_cross * np.exp(1j*config["receiver_phase"])
    effect = make_state(config["receiver_acceptance_on_basis"], e)
    root, reject = positive_root(effect), positive_root(np.eye(2)-effect)
    unitary = np.block([[reject, -root], [root, reject]])
    assert np.allclose(unitary.conj().T @ unitary, np.eye(4))
    bank_n = config["bank_incoming_bin"]
    budget = np.array(config["pair_energies"]) + config["bank_quantum"]*np.array([bank_n+1, bank_n])
    energies = np.r_[budget, config["neutral_detector_mode_energies_including_bank"]]
    assert np.allclose((energies[:,None]-energies[None,:])*unitary, 0)
    proj, line = np.diag([1.,1.,0.,0.]), np.diag([0.,0.,1.,1.])
    zero = np.zeros((2,2))
    source = np.block([[rho,zero],[zero,zero]])
    reverse = proj @ unitary.conj().T @ (line/2) @ unitary @ proj
    assert np.allclose(reverse[:2,:2], effect/2)
    rates = []
    for angle in ANGLES:
        delay = np.diag([1, np.exp(1j*angle), 1, 1])
        up = unitary @ delay
        rates.append([np.trace(line @ up @ state @ up.conj().T).real for state in [source, reverse]])
    out = np.array(rates)
    assert np.logical_and(out >= -1e-12, out <= 1+1e-12).all()
    return out, np.trace(reverse).real


def fringe(readout):
    return (readout[0]-readout[2] + 1j*(readout[3]-readout[1]))/4


def bounds(p, rates, eps):
    # Input and four forward/reverse probabilities each have simultaneous absolute bounds.
    interval = np.array([p-eps,p+eps])
    assert np.all(interval > .5) and np.all(interval < 1)
    m2 = (rates[0,1] - rates[2,1])/2
    lower_m, upper_m = np.sqrt([m2-eps, m2+eps])
    q_hi, q_lo = np.sqrt(interval*(1-interval))
    z = abs(fringe(rates[:,0]))
    delta_z = eps/math.sqrt(2)
    return [(z-delta_z)/(upper_m*q_hi), min(1., (z+delta_z)/(lower_m*q_lo))]


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    v, m = cfg["source_visibility"], cfg["receiver_cross_amplitude"]
    p = cfg["source_A_weight"]
    rates, herald = physical_scan(cfg, v, m)
    alt_v = cfg["alternative_source_visibility"]
    alt, _ = physical_scan(cfg, alt_v, m*v/alt_v)
    assert np.allclose(rates[:,0], alt[:,0]) and not np.allclose(rates[:,1], alt[:,1])
    estimate = math.sqrt((rates[0,1]-rates[2,1])/2)
    recovered = abs(fringe(rates[:,0])) / (estimate*math.sqrt(p*(1-p)))
    assert np.isclose(estimate, m) and np.isclose(recovered, v)
    # Same hidden sign in the source and the receiver, compared with independent reassignment.
    all_signs = [physical_scan(cfg,v,m,fs,fd)[0] for fs in (-1,1) for fd in (-1,1)]
    assert np.allclose((all_signs[0]+all_signs[-1])/2, rates)
    blinded = np.mean(all_signs, axis=0)
    assert abs(fringe(blinded[:,0])) < 1e-13 and np.allclose(blinded[:,1], rates[:,1])
    low, high = bounds(p, rates, cfg["absolute_frequency_error"])
    assert low < recovered < high and high < alt_v
    def listed(x):
        return np.round(x,10).tolist()
    return {"forward_probabilities_both_models": listed(rates[:,0]), "unconditional_reverse_return": listed(rates[:,1]),
            "alternative_unconditional_reverse_return": listed(alt[:,1]), "reverse_signal_herald": round(herald,10),
            "recovered_source_visibility": round(recovered,10), "visibility_interval": listed([low,high]),
            "optimal_phase_joint_partner_fidelity": round((1+recovered)/2,10),
            "independent_reassignment_forward_probabilities": listed(blinded[:,0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    out = json.dumps(result, indent=2) + "\n"
    target = HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf8")) == result
    else:
        target.write_text(out, encoding="utf8")
    print("1931 main", hashlib.sha256(out.encode()).hexdigest()[:12])
