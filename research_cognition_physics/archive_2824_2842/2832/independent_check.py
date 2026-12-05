"""Round 2832 independent spin evolution, E/analysis reversals, and rate budgets."""
import argparse
from itertools import product
import json
from math import cos, sin, log, ceil
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
HBAR_EV_S=6.582119569e-16


def spin_labels(phi0, odd):
    # Density matrix includes imperfect polarization, analyzer POVM selects + or - y.
    sx=np.array([[0,1],[1,0]],complex)
    sy=np.array([[0,-1j],[1j,0]],complex)
    contrast=.90
    rho=(np.eye(2)+contrast*sx)/2
    probabilities={}
    for s,u in product((-1,1), repeat=2):
        phi=phi0+s*odd
        unit=np.diag(np.exp(1j*np.array([-phi/2,phi/2])))
        m=(np.eye(2)+u*sy)/2
        probabilities[s,u]=float(np.trace(m@unit@rho@unit.conj().T).real)
    return probabilities


def receipt(p, acceptance, phase0, odd):
    probs=spin_labels(phase0,odd)
    joint={key:acceptance*.88*value for key,value in probs.items()}
    parity=0.
    for (s,u),q in joint.items():
        # Before and after energy bit: actual trigger permutes D; both histories allowed.
        before_after=np.array([[(1-p)*(1-q),(1-p)*q],[p*q,p*(1-q)]])
        parity+=s*u*(before_after[0,1]+before_after[1,0])/2
    expected=acceptance*.88*.90*cos(phase0)*sin(odd)
    assert abs(parity-expected)<4e-16
    return parity


def evaluate():
    field_v_per_cm=1e6/100
    phi_per_ecm=2*100*field_v_per_cm/HBAR_EV_S
    edm_min=0.75e-16*1e-10-1e-27
    edm_max=2.3e-16*1e-10+1e-27
    min_phase=edm_min*phi_per_ecm-1e-6
    common=.70*cos(.05)*sin(min_phase)
    programs={"single_converter":(.5,.495),"four_full":(1.,.995),"four_half":(1/16,1/16-.005)}
    out={}
    for name,(nominal,minimum) in programs.items():
        y=receipt(.2480507469686566,nominal,.023,1.52e-26*phi_per_ecm)
        yp=receipt(.22197838392923494,nominal,.023,-1.52e-26*phi_per_ecm)
        assert abs(y+yp)<5e-16 and abs(receipt(.5,nominal,.023,0))<4e-16
        out[name]={"nominal_pos_d":y,"nominal_neg_d":yp,
                   "sign_margin_1e_minus6":minimum*common-2e-6,
                   "sign_margin_1e_minus3":minimum*common-.002}
    assert out["four_half"]["sign_margin_1e_minus6"]<0<out["single_converter"]["sign_margin_1e_minus6"]
    assert out["four_full"]["sign_margin_1e_minus3"]<0
    # A polarity correlated magnetic phase can null arbitrarily large EDM if free.
    assert abs(receipt(.248,1,.023,edm_min*phi_per_ecm-edm_min*phi_per_ecm))<1e-15
    return {"edm_magnitude_bounds_ecm":[edm_min,edm_max],"minimum_odd_phase_after_magnetic_budget":min_phase,
            "field_odd_magnetic_imbalance_T_if_only_source":1e-6/(1.83247e8*100),
            "single_setting_shots_sufficient_for_1e_minus6_sampling_at_simultaneous_95pct":ceil(log(8/.05)/(2e-12)),
            "four_sign_setting_witnesses":out}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    result=json.dumps(evaluate(),indent=2,allow_nan=False)+"\n"
    if p.parse_args().write:
        (ROOT/"independent_results.json").write_text(result,encoding="utf-8")
    print(result,end="")
