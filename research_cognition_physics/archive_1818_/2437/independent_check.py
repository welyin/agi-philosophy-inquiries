"""Keep every two-packet start; a single true quantum can be faked by loss of one of two."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0,1],[1,0]], complex)
Y = np.array([[0,-1j],[1j,0]], complex)
Z = np.diag([1.,-1.])


def rail_detectors(g):
    logical = np.zeros((4,4),complex)
    logical[0,0] = logical[3,3] = 0.5
    logical[0,3],logical[3,0] = g/2,g.conjugate()/2
    def avg(op):
        return np.trace(logical@op).real
    bx = sum(avg(np.kron(X,s))*s for s in (X,Y,Z))
    b = [(Z+t*bx)/sqrt(1+abs(g)**2) for t in (1,-1)]
    def lift(o, address):
        out = np.eye(4,dtype=complex)
        out[np.ix_(address,address)] = o
        return out
    a = [lift(o,[2,1]) for o in (Z,X)]
    b = [lift(o,[1,2]) for o in b]
    bell = np.kron(a[0],b[0]+b[1])+np.kron(a[1],b[0]-b[1])
    indices = [4*aa+bb for aa in (2,1) for bb in (1,2)]
    good = np.zeros((16,16),complex)
    good[np.ix_(indices,indices)] = logical/2
    bad = np.zeros_like(good)
    bad[3,3] = bad[12,12] = .25
    return bell,good,bad


def after_loss(rho, eta):
    no_loss = np.diag([1.,sqrt(eta)])
    lost = np.array([[0,sqrt(1-eta)],[0,0.]])
    out = np.zeros_like(rho)
    for operations in product((no_loss,lost),repeat=4):
        k = np.array([[1.]])
        for op in operations:
            k = np.kron(k,op)
        out += k@rho@k.conj().T
    assert abs(np.trace(out)-np.trace(rho))<2e-13
    return out


def exhaustive(eta,g,early_flag):
    bell,good,bad = rail_detectors(g)
    genuine = np.trace(after_loss(good,eta)@bell).real
    rest = 2*np.trace(bad).real if early_flag else np.trace(after_loss(bad,eta)@bell).real
    return genuine+rest


def run():
    amp = sqrt(13)/4
    radius = sqrt(1+amp**2)
    rows = []
    for eta in (0.8,0.85,0.9,0.95,1):
        observed = exhaustive(eta,-.5-.75j,False)
        informed = exhaustive(eta,-.5-.75j,True)
        for sign in (-1,1):
            g=-.5+sign*.75j
            assert abs(exhaustive(eta,g,False) - (eta**2*(1+radius)+2*(1-eta)**2))<1e-12
            assert abs(exhaustive(eta,g,True) - (1+eta**2*radius+(1-eta)**2))<1e-12
        rows.append({"eta":eta,"direct":round(observed,10),"early_total_only":round(informed,10),
                     "early_total_all_original_roots_with_fixed_failed_outputs":round(2+(informed-2)/3,10)})
    marker = 2*sqrt(.1)/(.9*amp)
    assert abs(exhaustive(.9,(-.5-.75j)*marker,True)-2)<1e-12
    return {"source_branch_weight":{"split_one_each":"1/2","both_at_A":"1/4","both_at_B":"1/4",
                                   "old_root_herald":"1/3"},
            "unit_visibility_in_one_each_sector":round(amp,10),
            "single_quantum_independent_loss":{
                "critical_eta_direct":round(4/(3+radius),10),
                "critical_eta_direct_even_with_unit_overlap":round(4/(3+sqrt(2)),10),
                "critical_eta_with_prior_nondestructive_local_count":round(2/(1+radius),10),
                "false_single_among_all_starts_eta_0p9":0.09,
                "required_joint_marker_overlap_absolute_at_eta_0p9":round(marker,10),
                "required_each_equal_independent_marker_overlap":round(sqrt(marker),10)},
            "values_for_nontrivial_settings":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check or path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    print("2437 independent",sha256(blob).hexdigest()[:12])
