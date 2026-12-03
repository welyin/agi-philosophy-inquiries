"""Compare an entire delivery and returned reference with individual spin tests."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def coefficients(k):
    return [comb(k,w)/2**k for w in range(k+1)]


def compressed_translation(d,k):
    weights = coefficients(k)
    matrix = np.zeros((d,d))
    for n in range(d):
        for m in range(d):
            weight = k//2+n-m
            if 0 <= weight <= k:
                matrix[m,n] = weights[weight]
    np.testing.assert_allclose(matrix,matrix.T)
    return matrix


def overlap(state, shift):
    if shift < 0:
        return overlap(state,-shift).conjugate()
    return np.vdot(state[shift:], state[:len(state)-shift]) if shift<len(state) else 0j


def direct_joint(state,k,phi=0.):
    # Build the returned reference vector after projecting all old partner–spin
    # pairs on their target. All translated balances have an actual guard space.
    total = np.zeros(len(state)+k,complex)
    center = k//2
    for word in product((0,1),repeat=k):
        delta = center-sum(word)
        start = center+delta
        total[start:start+len(state)] += state*np.exp(1j*delta*phi)/2**k
    amp = np.vdot(state,total[center:center+len(state)])
    return abs(amp)**2, float(np.vdot(total,total).real)


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    table=[]
    for d in cfg["support_sizes"]:
        flat=np.ones(d)/np.sqrt(d)
        for k in cfg["deliveries"]:
            matrix=compressed_translation(d,k)
            eigen, basis=np.linalg.eigh(matrix)
            optimal=basis[:,-1]
            optimized=float(eigen[-1]**2)
            unaltered=float((flat@matrix@flat)**2)
            if k<=4:
                assert abs(direct_joint(optimal,k)[0]-optimized)<2.e-12
                assert abs(direct_joint(flat,k)[0]-unaltered)<2.e-12
            table.append({"levels":d,"deliveries":k,
                          "best_joint_return":round(optimized,12),
                          "flat_joint_return":round(unaltered,12),
                          "flat_one_partner_return_ignoring_others_and_reference":1-1/(2*d)})
    trials=[]
    for angles in cfg["same_population_phase_increments_units_pi_over_3"]:
        state=np.exp(1j*np.pi*np.cumsum([0]+angles)/3)/2
        assert abs(overlap(state,1)-.5)<1.e-12
        p2=direct_joint(state,2)[0]
        p4,p4_no_reference=direct_joint(state,4)
        assert abs(p4-abs(np.vdot(state,compressed_translation(4,4)@state))**2)<1.e-12
        trials.append({"increments":angles,"one_step_overlap":round(float(overlap(state,1).real),12),
                       "two_step_overlap_real_imag":np.round([overlap(state,2).real,overlap(state,2).imag],12).tolist(),
                       "two_joint_return":round(float(p2),12),"four_joint_return":round(float(p4),12),
                       "four_Bell_tests_reference_unchecked":round(p4_no_reference,12)})
    assert trials[0]["two_joint_return"]==trials[1]["two_joint_return"]
    assert abs(trials[0]["four_joint_return"]-trials[1]["four_joint_return"])>.02
    return {"complete_return":table,"same_one_site_hidden_relative_phase":trials}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=payload:
            raise SystemExit("2277 finite-reference benchmark differs")
    else:
        path.write_bytes(payload)
    print("2277",sha256(payload).hexdigest()[:12])
