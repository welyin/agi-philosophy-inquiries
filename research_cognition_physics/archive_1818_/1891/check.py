"""Two original six-state heat contacts interrogate a relative colour response."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def swap(d):
    return np.eye(d*d).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d*d, d*d)


def eigunit(h, t):
    energy, basis = np.linalg.eigh(h)
    return (basis*np.exp(-1j*t*energy)) @ basis.conj().T


def colour_block(u0, u1):
    return np.kron(np.diag([1, 0]), u0) + np.kron(np.diag([0, 1]), u1)


def compact(obj):
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [compact(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return 0.0 if abs(obj) < 1e-10 else float(f"{obj:.10g}")
    return obj


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["registered_exchange"]).read_bytes())
    first = next(item for item in old["material_trials"] if item["theta_over_pi"] == 0.25
                 and item["model"] == "whole_carrier")
    ready = first["either_nonzero_heat"]
    base = json.loads((HERE/cfg["registered_material"]).read_bytes())
    gap = base["equation_of_state"]["gap"]
    a = cfg["clock_splitting_in_gap_units"]*gap
    i3, i9, i36 = np.eye(3), np.eye(9), np.eye(36)
    colours, whole = swap(3), swap(6)
    splitter = (i36-1j*whole)/np.sqrt(2)
    # The physical positive 3*pi/4 pulse differs from this inverse by a global sign.
    code01 = np.array([6*j+3+k for j in range(3) for k in range(3)])
    code10 = np.array([6*(3+j)+k for j in range(3) for k in range(3)])
    p01 = np.eye(36)[:, code01] @ np.eye(36)[code01]
    p10 = np.eye(36)[:, code10] @ np.eye(36)[code10]
    parity = [(i9+colours)/2, (i9-colours)/2]
    priors = [pr.trace()/9 for pr in parity]
    assert np.allclose(priors, [2/3, 1/3])
    d = np.diag([-1, 0, 1])
    f = np.exp(2j*np.pi*np.outer(np.arange(3), np.arange(3))/3)/np.sqrt(3)
    rows = []
    for tag, d1 in (("aligned", d), ("rotated", f@d@f.conj().T)):
        for angle in cfg["registered_splitting_times_clock"]:
            t = angle/a
            u0a, u1a = eigunit(a*d, t), eigunit(gap*i3+a*d1, t)
            u0b, u1b = i3, np.exp(-1j*gap*t)*i3
            hold = np.kron(colour_block(u0a, u1a), colour_block(u0b, u1b))
            x, y = u0a.conj().T@u0b, u1b.conj().T@u1a
            predicted = np.trace(x@y)/3
            rates = []
            # Keep actual passive duals. Columns are the dual basis labels.
            input_vector = np.zeros((36, 9), complex)
            input_vector[code01] = np.eye(9)/3
            after = splitter.conj().T @ hold @ splitter @ input_vector
            for sign, (pr, prior) in enumerate(zip(parity, priors)):
                post = after @ pr.T
                return_rate = np.linalg.norm(post[code01])**2/prior
                target = (np.trace(x)*np.trace(y)+(-1)**sign*np.trace(x@y))/(3*(3+(-1)**sign))
                assert abs(return_rate-(1+target.real)/2) < 1e-12
                # Either ordering of the original heat receipt gives the same real comparison.
                backward = np.zeros_like(input_vector)
                backward[code10] = np.eye(9)/3
                back_after = splitter.conj().T @ hold @ splitter @ backward @ pr.T
                assert abs(np.linalg.norm(back_after[code10])**2/prior - return_rate) < 1e-12
                # Leave a which-energy record between the two new pulses.
                recorded = sum(np.linalg.norm((splitter.conj().T @ hold @ p @ splitter
                               @ input_vector @ pr.T)[code01])**2 for p in [p01, p10])/prior
                assert abs(recorded-0.5) < 1e-12
                rates.append(return_rate)
            reconstructed = 4*rates[0]-2*rates[1]-1
            assert abs(reconstructed-predicted.real) < 1e-12
            rows.append({"model": tag, "a_times_t": angle, "return_by_dual_parity": rates,
                         "unconditioned_return": float(np.dot(rates, priors)),
                         "relative_response_real": reconstructed,
                         "joint_return_and_parity_per_original_ready": [ready*p*r for p,r in zip(priors,rates)]})
    assert np.allclose(rows[2]["return_by_dual_parity"], [5/8, 1/4])
    assert np.allclose(rows[5]["return_by_dual_parity"], [1/2, 1/2])
    # In the aligned material an uncalibrated Fourier turn on one dual fakes
    # the rotated-material comparison without changing the parity priors.
    twist = np.kron(f, f.conj().T) @ colours
    assert np.allclose(twist, twist.conj().T) and np.allclose(twist @ twist, i9)
    x = eigunit(-a*d, 2*np.pi/(3*a))
    y = x.conj().T
    assert abs(np.trace(twist @ np.kron(x, y))/3) < 1e-12
    assert np.isclose(np.trace(twist), 3)
    parity_alignment = (np.trace(colours@twist)/9).real
    assert np.isclose(parity_alignment, abs(np.trace(f))**2/9)
    assert np.isclose(parity_alignment, 1/9)
    # General fixed loss/bias in the dual reader, including assigned-zero
    # no-clicks: the raw joint mean works without forcing 2:1 parity priors.
    for observable in (0.97*colours+0.02*i9, 0.8*twist-0.1*i9, -0.5*i9):
        calibration = np.trace(colours@observable).real/9
        assert np.max(np.abs(np.linalg.eigvalsh(observable))) <= 1
        raw = np.trace(np.kron(x,y)@observable).real/3
        ideal = np.trace(x@y).real/3
        assert abs(raw-ideal) <= 3*np.sqrt(2*(1-calibration))+1e-12
    def all_outputs(rates):
        out = [1-ready]
        for prior, rate in zip(priors, rates):
            out.extend([ready*prior*rate, ready*prior*(1-rate)])
        return np.array(out)
    p, q = [all_outputs(row["return_by_dual_parity"]) for row in [rows[2], rows[5]]]
    assert abs(p.sum()-1) < 1e-12 and abs(q.sum()-1) < 1e-12
    affinity = np.sqrt(p*q).sum()
    count = int(np.ceil(np.log(0.01)/np.log(affinity)))
    assert affinity**count <= 0.01 < affinity**(count-1)
    return compact({"first_receipt_available_per_original_ready": ready,
                    "fourier_models": rows, "dual_parity_prior": priors,
                    "dual_route_parity_product_control": {"aligned": 1, "fourier_misrouting": parity_alignment,
                        "unitary_error_upper_if_control_at_least_0999": 2*np.sqrt(1-.999),
                        "general_fixed_reader_error_upper_if_control_at_least_0999": 3*np.sqrt(2*(1-.999))},
                    "independent_ready_trial_test": {"one_trial_affinity": affinity,
                        "sufficient_ready_trials_for_both_errors_at_most_one_percent": count}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    body = json.dumps(result, indent=2)+"\n"
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert result == json.loads(path.read_bytes())
    else:
        path.write_text(body, encoding="utf-8")
    print("1891 primary", hashlib.sha256(body.encode()).hexdigest()[:12])
