"""Finite pulse words and exact lower ranks of their infinitesimal algebra."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EDGES = [(0,1),(1,2),(2,0)]


def matrices(signs):
    result = []
    for (i,j),s in zip(EDGES,signs):
        v = np.eye(3,dtype=int)[i]-s*np.eye(3,dtype=int)[j]
        result.append(np.outer(v,v))
    return result


def rank_certificate(mats):
    prime = 1009
    zeros = np.zeros((3,3),dtype=int)
    generators = [np.block([[zeros,h],[-h,zeros]]) for h in mats]
    basis = {}
    queue = generators.copy()
    while queue:
        word = queue.pop(0)
        row = word.ravel().copy() % prime
        for pivot,old in sorted(basis.items()):
            row = (row-row[pivot]*old) % prime
        if not np.any(row):
            continue
        pivot = int(np.flatnonzero(row)[0])
        basis[pivot] = row*pow(int(row[pivot]),-1,prime) % prime
        queue.extend((word@g-g@word) % prime for g in generators)
    return len(basis)


def execute(mats,edges,angles):
    op = np.eye(3,dtype=complex)
    for edge,angle in zip(edges,angles):
        op = (np.eye(3)+np.expm1(-2j*angle)*mats[edge]/2) @ op
    return op


def calculate():
    setup = json.loads((HERE/"../3697/inputs.json").read_text(encoding="utf8"))
    prev = json.loads((HERE/"../3695/inputs.json").read_text(encoding="utf8"))
    g = 2*np.pi*setup["link_frequency_Hz"]
    lifetime = prev["common_population_lifetime_s"]
    half,full = np.pi/4,np.pi/2
    outer = [0,0,1,0,2,0]
    phases = [half,full,full,full,full,half]
    central = [0,1,0,2]
    target_edges = [2,1,0,1,0,2]
    target_angles = [half,full,half,full,half,full]
    all_ranks = {}
    for signs in product((1,-1),repeat=3):
        branches = matrices(signs)
        chi = int(np.prod(signs))
        rank = rank_certificate(branches)
        assert rank == (4 if chi==1 else 9)
        all_ranks[",".join(map(str,signs))]=rank
        middle = execute(branches,central,[full]*4)
        np.testing.assert_allclose(middle,np.diag([chi,1,chi]),atol=2e-15)
        state = execute(branches,outer,phases)[:,0]
        np.testing.assert_allclose(abs(state)**2,[chi==-1,chi==1,False],atol=2e-15)
        bright = (np.eye(3)[0]-signs[0]*np.eye(3)[1])/np.sqrt(2)
        held = execute(branches,target_edges,target_angles)@bright
        if chi<0:
            np.testing.assert_allclose(abs(held[2])**2,1,atol=2e-15)
        else:
            assert abs(held[2])**2 < 2/3+1e-13
    error = setup["allowed_relative_pulse_area_error"]
    # Conservative pulse timing bound also covers entirely amplitude-driven errors.
    central_time = 4*full/g
    total_time = sum(phases)/g
    sc_min = np.exp(-central_time*(1+error)/lifetime)
    sc_max = np.exp(-central_time*(1-error)/lifetime)
    sf_min = np.exp(-total_time*(1+error)/lifetime)
    sf_max = np.exp(-total_time*(1-error)/lifetime)
    eps = 0.06     # preparation, nonloss channel, readout: 0.02 each
    retained_calibration_lower = sc_min*np.cos(4*full*error)**2-eps
    threshold = 0.88
    assert retained_calibration_lower>threshold
    diagonal_error = 1-(threshold-eps)/sc_max
    pos_bound = sf_max*(2*np.sqrt(diagonal_error)+2*half*error)**2+eps
    neg_bound = sf_min*np.cos(sum(phases)*error)**2-eps
    assert neg_bound>pos_bound
    return {
        "rational_lie_lower_rank_mod_1009":all_ranks,
        "primary_bright_transfer_duration_ns":sum(target_angles)/g*1e9,
        "product_input_same_internal_phase_sequence":{
            "central_duration_ns":central_time*1e9,"Ramsey_total_duration_ns":total_time*1e9,
            "ideal_return_probability_negative_loop_all_trials":np.exp(-total_time/lifetime),
            "conservative_central_diagonal_count_lower":retained_calibration_lower,
            "required_observed_minimum_central_diagonal":threshold,
            "positive_branch_maximum_R_return":pos_bound,"negative_branch_minimum_R_return":neg_bound},
    }


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=0)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    outcome=calculate()
    if args.check:
        compare(outcome,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3702 exact modular rank, rephasings and two finite gate witnesses checked")
    else:
        print(json.dumps(outcome,indent=2))
