"""Reciprocal all-pass bus/ring with two locally loaded clocks; units hbar=J=1."""
import json
import math
import sys
from pathlib import Path

import numpy as np


R = .65
T = 2.
GAPS = np.array([0., .1875, .6, .7875])   # 00,A,B,AB
EC = 2*(1-math.cos(1.13)) + 4*math.pi/T


def amplitude(energies):
    phase = np.exp(1j*T*(np.asarray(energies)[...,None]-GAPS))
    return (R-phase)/(1-R*phase)


def compute_window(half_width, nodes):
    energies = EC + half_width * (2*(np.arange(nodes)+.5)/nodes-1)
    amps = amplitude(energies)
    gram = amps.T @ amps.conj() / nodes
    assert np.max(abs(abs(amps)-1)) < 2e-13
    partial_t = (gram/4).reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    neg = max(0., -np.minimum(np.linalg.eigvalsh(partial_t),0.).sum())
    return {"half_width":half_width,
            "B_phase_change_on_filling_A":float(np.angle(gram[3,1]*gram[2,0].conj())),
            "B_visibility_A_empty":float(abs(gram[2,0])), "B_visibility_A_filled":float(abs(gram[3,1])),
            "negativity":float(neg)}, gram


def compute():
    amplitudes = amplitude(EC)
    z = np.exp(1j*T*(EC-GAPS))
    count = np.arange(100)
    coefficients = np.r_[R, -(1-R*R)*R**(count[1:]-1)]
    p = coefficients**2
    np.testing.assert_allclose(amplitudes, coefficients @ z[None,:]**count[:,None], atol=1e-14)
    np.testing.assert_allclose(p.sum(),1.,atol=1e-14)
    tau = T*(1-R*R)/abs(1-R*z)**2
    dE = 1e-6
    dphase = np.angle(amplitude(EC+dE)*amplitude(EC-dE).conj())/(2*dE)
    np.testing.assert_allclose(tau,dphase,rtol=3e-9)
    rows = []
    for width in [0.,.035,.2,math.pi/T]:
        row, gram = compute_window(width,4096)
        coarse, previous = compute_window(width,2048)
        assert np.max(abs(previous-gram))<1e-7
        rows.append(row)
    delay = np.exp(-1j*T*count[:,None]*GAPS[None,:])
    classical = (delay.T*p)@delay.conj()
    np.testing.assert_allclose(classical,gram,atol=1e-13)
    np.testing.assert_allclose(rows[0]["negativity"],abs(math.sin(rows[0]["B_phase_change_on_filling_A"]/2))/2)
    phaseA = np.angle(amplitudes[1]*amplitudes[0].conj())
    phaseB = np.angle(amplitudes[2]*amplitudes[0].conj())
    return {"coupler_through_amplitude":R, "ring_time":T, "carrier_energy":EC,
            "gaps_00_A_B_AB":GAPS.tolist(), "group_delays_00_A_B_AB":tau.tolist(),
            "A_only_inferred_time_principal":float(-phaseA/GAPS[1]),
            "B_phase_predicted_from_A":float(phaseA*GAPS[2]/GAPS[1]), "B_phase_actual":float(phaseB),
            "possible_phase_alias_min_residual_A_to_B":float(min(
                abs(np.angle(np.exp(1j*((phaseA+2*math.pi*j)*GAPS[2]/GAPS[1]-phaseB)))) for j in range(5))),
            "flat_energy_windows":rows, "full_period_classical_channel_discrepancy":float(np.max(abs(classical-gram))),
            "resolved_probability_prompt":float(p[0]), "resolved_mean_delay":float(np.dot(p,count)*T),
            "resolved_after_eight_loops":float(p[9:].sum())}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=1e-11,rtol=1e-11))


if __name__=="__main__":
    results=compute()
    path=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert equal(results,json.loads(path.read_text(encoding="utf-8")))
        print("3612 independent OK: reciprocal all-pass, loop returns and two-clock channel")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
