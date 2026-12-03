"""Replay the endpoint interferometer and a proposed phase-cycled spin input."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


I2 = np.eye(2)
Z = np.diag([1, -1])
D_R = np.kron(Z, I2)
P = 3 / 4
J_RS_HZ = 47.65


def density(ket):
    return np.outer(ket, ket.conj())


def exchange(phi):
    """Ordered basis R,S = 00,01,10,11; Kraus-on-kets convention."""
    unitary = np.eye(4, dtype=complex)
    u = np.exp(0.5j * phi)
    a = u * np.cos(phi / 2)
    b = -1j * u * np.sin(phi / 2)
    unitary[1:3, 1:3] = [[a, b], [b, a]]
    return unitary


def shared_preparation(sign):
    rho = np.zeros((4, 4), complex)
    for phase in [1, 1j, -1, -1j]:
        r = np.array([np.sqrt(P), phase * np.sqrt(1-P)])
        s = np.array([1, sign * phase]) / np.sqrt(2)
        rho += density(np.kron(r, s)) / 4
    return rho


def probe(rho, unitary, lam):
    """Path0 U, path1 V^\u2020 U V. Return <X>-i<Y> of ancilla."""
    v = np.diag(np.exp(-1j * lam * np.array([0, 0, 1, 1])))
    second_path = v.conj().T @ unitary @ v
    return np.trace(unitary @ rho @ second_path.conj().T)


def tpm(rho, u):
    projectors = [np.diag([1, 1, 0, 0]), np.diag([0, 0, 1, 1])]
    result = np.zeros(3)
    for i, first in enumerate(projectors):
        for f, last in enumerate(projectors):
            k = last @ u @ first
            result[f-i+1] += np.trace(k @ rho @ k.conj().T).real
    return result


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1.e-12, rtol=0)


def paired_transfer():
    """R is thermal, input S carries half of a Bell state with idle E."""
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    rho_in = np.kron(np.diag([P, 1-P]), density(bell))
    u = np.kron(exchange(np.pi), I2)
    rho_out = u @ rho_in @ u.conj().T
    rho_re = rho_out.reshape((2,)*6).trace(axis1=1, axis2=4).reshape(4, 4)
    dephased = (rho_re + D_R @ rho_re @ D_R) / 2
    close(rho_re, density(bell))
    close(dephased, np.diag([.5, 0, 0, .5]))
    return [float(np.vdot(bell, x @ bell).real) for x in [rho_re, dephased]]


def calculate():
    diagonal = np.kron(np.diag([P, 1-P]), I2 / 2)
    single_coherent = np.kron(density(np.sqrt([P, 1-P])), I2 / 2)
    plus, minus = [shared_preparation(s) for s in (1, -1)]
    for rho in (plus, minus):
        close(rho.diagonal(), diagonal.diagonal())
        close(rho.reshape((2,)*4).trace(axis1=1, axis2=3), np.diag([P, 1-P]))
        close(rho.reshape((2,)*4).trace(axis1=0, axis2=2), I2/2)

    by_gate = []
    for phi in [0., np.pi/2, np.pi]:
        u = exchange(phi)
        close(u.conj().T @ u, np.eye(4))
        outputs = [u @ rho @ u.conj().T for rho in (plus, minus, diagonal)]
        close(outputs[0].diagonal(), outputs[1].diagonal())
        close(outputs[0].diagonal(), outputs[2].diagonal())
        sign_y = []
        for s, rho in [(1, plus), (-1, minus)]:
            chi = probe(rho, u, np.pi)
            close(chi, (1+np.cos(phi))/2 - 1j*s*np.sqrt(P*(1-P))*np.sin(phi))
            sign_y.append(-chi.imag)
        probs = tpm(plus, u)
        close(probs, tpm(minus, u))
        close(probs, tpm(diagonal, u))
        fraction = np.sin(phi/2)**2
        close(probs, [(1-P)*fraction/2, 1-fraction/2, P*fraction/2])
        for lam in np.linspace(0, 2*np.pi, 31):
            close(probe(diagonal, u, lam),
                  probs @ np.exp(-1j*lam*np.array([-1, 0, 1])))
            close(probe(single_coherent, u, lam), probe(diagonal, u, lam))
            for rho in (diagonal, plus, minus):
                close(probe(rho, D_R @ u, lam), probe(rho, u, lam))
        by_gate.append(dict(phi_over_pi=phi/np.pi, tpm_minus_zero_plus=probs.tolist(),
                            parity_x=(1+np.cos(phi))/2, parity_y_plus_minus=sign_y))
    close(by_gate[1]["tpm_minus_zero_plus"], [1/16, 3/4, 3/16])
    return dict(primary="https://doi.org/10.1098/rspa.2015.0813",
                source_number="arXiv:1412.6490", coupled_spins="R,S",
                printed_J_RS_Hz=J_RS_HZ, sqrt_swap_free_interval_ms=1000/(4*J_RS_HZ),
                proposed_p0=P, original_system_mixed=True, phase_cycle_cardinality=4,
                conditional_protocol_prediction=True, shots_or_raw_signals_fitted=0,
                proposed_gates=by_gate,
                sqrt_swap_effective_mean_heat_in_gap=1/8,
                sqrt_swap_separation_in_ancilla_y=2*np.sqrt(P*(1-P)),
                equal_raw_gain_model_example_at_one_e_minus_five=np.sqrt(P*(1-P))*1.e-5,
                full_swap_external_bell_F_unmarked_or_dephased=paired_transfer())


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 11) + 0.
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(rounded(calculate()), sort_keys=True, indent=2) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_bytes() != raw:
            raise SystemExit("independent replay differs")
    else:
        target.write_bytes(raw)
    print("2305 independent", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
