"""Independently return the original energy carrier through a one-use covariant link."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = 2/27
Q = 1-P


def kraus(s0, s1, visibility):
    # Contact provides a vacuum/background port, a loss port and a surviving path tag.
    ops = [np.diag([np.sqrt(s0), np.sqrt(s1)*visibility]),
           np.diag([0., np.sqrt(s1*(1-abs(visibility)**2))]),
           np.array([[0., np.sqrt(1-s1)], [0., 0.]]),
           np.array([[0., 0.], [np.sqrt(1-s0), 0.]])]
    assert np.allclose(sum(z.conj().T @ z for z in ops), np.eye(2))
    return ops


def evaluate(s0, s1, visibility, phase=0.):
    # Written alternatives labelled a,b live at A. Its material input also contains
    # a neutral spectator which can be entangled with the task.
    a = np.sqrt(P)*np.eye(3)/3
    b = np.sqrt(P)*(np.diag([1., 0., 0.])-np.eye(3)/3)
    written_a, written_b = a/np.sqrt(P), b/np.sqrt(Q)
    packet = np.zeros((4,3,3), complex)
    packet[1], packet[2] = written_a, written_b  # a1,b0 at the initial location
    factor = 1/(P/s1 + Q/s0)
    # The read head is aligned to the independently calibrated phase. This
    # example keeps the same accepted intensities even if visibility changes.
    read = np.zeros(4, complex)
    read[1:3] = np.sqrt(factor)*np.array([np.sqrt(P/s1)*np.exp(1j*phase), np.sqrt(Q/s0)])
    assert np.isclose(read.conj() @ read, 1.)
    accepted = []
    link = kraus(s0, s1, visibility)
    for op in link:
        transported = np.einsum("ij,jab->iab", np.kron(np.eye(2), op), packet)
        accepted.append(np.einsum("i,iab->ab", read.conj(), transported))
    reg = sum(np.outer(k.ravel(), k.ravel().conj()) for k in accepted)
    # Full comparison of unnormalised Choi operators retains every old partner.
    v = visibility*np.exp(-1j*phase)
    av, bv = a.ravel(), b.ravel()
    wanted = factor*(np.outer(av,av)+np.outer(bv,bv)+v*np.outer(av,bv)+v.conjugate()*np.outer(bv,av))
    assert np.allclose(reg, wanted, atol=1e-13)
    rates = sum(k.conj().T @ k for k in accepted).diagonal().real
    heat_if_accepted = .75  # initial calibrated thermal ground population, paid swap
    assert np.isclose(rates[0], factor*P*(5+4*v.real)/9)
    assert np.allclose(rates[1:], factor*P*2*(1-v.real)/9)
    exact = np.isclose(abs(visibility),1.) and np.isclose(v.real,1.)
    if exact:
        assert np.linalg.matrix_rank(reg, tol=1e-12) == 1
    else:
        assert np.linalg.matrix_rank(reg, tol=1e-12) == 2
    def number(x):
        return round(float(x), 11)
    return {"survival_ground_excited": [s0,s1], "survival_visibility": number(abs(visibility)),
            "calibrated_relative_phase_rad":number(phase), "population_balanced_effect_scale": number(factor),
            "best_exact_effect_scale": number(factor if abs(visibility) == 1. else 0.),
            "business_click_aligned_orthogonal": [number(rates[0]),number(rates[1])],
            "paid_heat_aligned_orthogonal": [number(heat_if_accepted*rates[0]),number(heat_if_accepted*rates[1])],
            "joint_Choi_rank": int(np.linalg.matrix_rank(reg, tol=1e-12))}


def run():
    # Phase is calibrated once using independent relational references, not a
    # free time origin at both sites. No information from unreceived ports is used.
    cases = [evaluate(1.,1.,1.), evaluate(1.,.25,1.), evaluate(1.,.25,.6),
             evaluate(1.,.25,0.), evaluate(.8,.65,.5j, np.pi/2)]
    assert np.isclose(cases[1]["best_exact_effect_scale"], 9/11)
    assert np.isclose(cases[1]["paid_heat_aligned_orthogonal"][0], 1/22)
    assert np.isclose(cases[2]["paid_heat_aligned_orthogonal"][1], 2/495)
    return {"hypothetical_channel_settings": True, "scalar_sector_weight": "2/27",
            "other_sector_weight": "25/27", "conditional_thermal_ground": .75, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE / "independent_results.json"
    if args.check or path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Stored result differs")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2374 independent", hashlib.sha256(payload).hexdigest()[:12])
