"""Thermal receipts and entanglement transmission on the same four colour carriers."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def vector_projector(v):
    return np.outer(v,v.conj())


def fraction_string(x):
    return str(x)


def ownership_readout(resource, columns):
    # Independent c,f in a maximally entangled pair. Contract the physical
    # c,bar-a,bar-b eps readout; output is logical (ab),f.
    anti = columns @ columns.T
    bell_cf = np.eye(3)/math.sqrt(3)
    epsilon = columns.T/math.sqrt(3)
    cap = np.einsum('cf,cj->fj',bell_cf,epsilon)
    assert np.allclose(cap, columns.T/3)
    effect = np.kron(columns.T @ anti,cap)
    sigma = effect @ resource @ effect.conj().T
    target = (np.eye(3)/math.sqrt(3)).ravel()
    return float(np.trace(sigma).real), float(np.vdot(target,sigma@target).real)


def run():
    original = runpy.run_path(str(HERE.parent/'../archive_1855_1892/1881'/'check.py'))
    minus = original['alternating'](2)
    triple = original['alternating'](3)
    epsilon = triple[:, 5].copy()
    epsilon /= np.linalg.norm(epsilon)
    columns = epsilon.reshape(3,9).T * math.sqrt(3)
    assert np.allclose(minus,columns@columns.T)
    assert np.allclose(np.kron(np.eye(3),minus)@triple,triple)
    plus = np.eye(9)-minus
    base = vector_projector(np.eye(9).ravel()/3)
    iq = np.kron(minus,minus)
    raw = np.trace(iq@base).real
    assert np.isclose(raw, 1/3)
    resource_exc = iq@base@iq/raw
    r = Fraction(1,5)
    s = Fraction(1,2)
    thermal = float(r)*minus/3+float(1-r)*plus/6
    weights = [float((1-s)**2),float(s*(1-s)),float(s*(1-s)),float(s*s)]
    old = [base,np.kron(thermal,np.eye(9)/9),np.kron(np.eye(9)/9,thermal),
           np.kron(thermal,thermal)]
    cases = np.array([ownership_readout(v,columns) for v in old])
    assert np.allclose(cases[:,0],[1/27,float(r)/27,float(r)/27,float(r*r)/9])
    assert np.allclose(cases[:,1]/cases[:,0],[1,1/9,1/9,1/9])
    overall = np.array(weights) @ cases
    assert np.isclose(overall[0],float(Fraction(19,1350)))
    assert np.isclose(overall[1]/overall[0],float(Fraction(119,171)))

    flag_pp = Fraction(1,3)*s*s*(1-r)**2
    coherent_score, coherent_bell = ownership_readout(resource_exc,columns)
    old_after_pp = np.kron(plus/6,plus/6)
    assert np.allclose(ownership_readout(old_after_pp,columns),0,atol=3e-15)
    dephased = np.zeros_like(resource_exc)
    for v in columns.T:
        proj = np.kron(vector_projector(v),np.eye(9))
        dephased += proj@resource_exc@proj
    marker_rows = {}
    for eta in (0,.5,1):
        mixture = (1-eta)*dephased+eta*resource_exc
        success,bell = ownership_readout(mixture,columns)
        assert np.isclose(success,1/9) and np.isclose(bell/success,(1+2*eta)/3)
        marker = np.array([(1+2*eta)/3,(1-eta)/3,(1-eta)/3])
        nonzero = marker[marker>0]
        marker_rows[str(eta)] = [round(success,10),round(bell/success,10),
                                 round(float(-nonzero@np.log(nonzero)),10)]
    assert np.isclose(coherent_score,1/9) and np.isclose(coherent_bell,1/9)
    # Explicit probability ledger; no independent assignment of the two original energy bits.
    table = {}
    for orig, a1, a2, t1, t2 in itertools.product((0,1),repeat=5):
        prob = (Fraction(1,3) if orig else Fraction(2,3))
        for on,thermal_exc in ((a1,t1),(a2,t2)):
            prob *= (s if on else 1-s)*(r if thermal_exc else 1-r)
        key = (a1*(orig-t1),a2*(orig-t2))
        table[key]=table.get(key,0)+prob
    assert sum(table.values())==1 and table[(1,1)]==flag_pp
    return {
        "assumptions":"Identical settings at both stations: beta*gap=ln(2), independent Gibbs and s=1/2; compatible material bath readouts.",
        "bath_excited_marginal":fraction_string(r),
        "joint_heat_probabilities_in_local_gap_units":{f"{q1},{q2}":str(table[q1,q2])
                                                          for q1,q2 in sorted(table)},
        "both_positive_per_ready":str(flag_pp), "old_slots_load_given_both_positive":0,
        "routed_slots_load_given_both_positive":round(coherent_score,10),
        "routed_load_and_double_positive_per_ready":str(flag_pp/9),
        "bell_success_fully_colour_marked_and_double_positive_per_ready":str(flag_pp/27),
        "old_slots_discarding_all_thermal_records_success_and_conditional_Bell_fidelity":
            [round(float(overall[0]),10),round(float(overall[1]/overall[0]),10)],
        "conditional_marker_rows_eta__load_Bell_fidelity_nats":marker_rows,
        "measured_with_original_epsilon_and_fresh_entangled_probe":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=run()
    path=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding='utf-8'))==data,'Stored results differ'
    else:
        path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('1926 independent',hashlib.sha256(path.read_bytes()).hexdigest()[:12])

