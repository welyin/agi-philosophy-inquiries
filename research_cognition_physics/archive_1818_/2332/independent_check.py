"""Certified coherent edge selection on the original two inventories and three-state business."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def module(name,path):
    spec = spec_from_file_location(name,path)
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def read(path):
    return json.loads(path.read_bytes())


def round_num(z):
    return round(float(np.real(z)), 9) or 0.


def balanced(total):
    number = np.arange(total+1)
    band = np.sqrt((number[:-1]+1)*(total-number[:-1]))
    mixer = np.diag(band,1)+np.diag(band,-1)
    e,u = np.linalg.eigh(mixer)
    return (u*np.exp(-1j*np.pi*e/4))@u.T


def parity_block(total, work, phase=0.):
    number = np.arange(total+1)
    bs = balanced(total)
    phased = bs*np.exp(-1j*phase*number)
    parity = phased.conj().T@(((-1.)**number)[:,None]*phased)
    return parity[np.ix_(work,work)]


def inventory():
    paths = read(HERE/"../2316/results.json")["daughter_parent_work_radiation_closed_paths"]
    daughter = [p[3] for p in paths]
    parent = [p[4] for p in paths]
    assert daughter==[[7,2,14],[7,6,10]] and parent==[[15,2,6],[15,6,2]]
    x = np.array([[0,1],[1,0]])
    y = np.array([[0,-1j],[1j,0]])
    np.testing.assert_allclose(parity_block(16,[2,6]),0,atol=2.e-13)
    np.testing.assert_allclose(parity_block(8,[2,6]),x,atol=2.e-13)
    np.testing.assert_allclose(parity_block(8,[2,6],np.pi/8),y,atol=2.e-13)
    kept = balanced(8)[[2,6],2]
    np.testing.assert_allclose(abs(kept),[.25,.25],atol=2.e-13)
    assert abs(np.vdot(kept,kept)-.125)<1.e-13
    return {"daughter_then_parent_work_radiation":[daughter,parent],
            "direct_daughter_balanced_parity_on_two_branches":"zero",
            "after_common_eight_packet_absorption_ordinary_parity":"logical_X",
            "additional_work_number_phase_pi_over_8_then_same_parity":"logical_Y",
            "coarse_herald_must_retain_coherence_between_passing_counts":True,
            "from_parent_work_2_probability_in_work_2_or_6_after_balanced":.125}


def contact_isometries():
    use = HERE/"../2331"
    cfg = read(use/"inputs.json")
    spin = module("contact_2331",use/"check.py")
    basis = module("six_spin_basis_2283",use/cfg["physical_spin_basis"]).physical_basis()
    d = np.eye(5)[:,1:4]
    ident = np.eye(64)
    h0 = cfg["dimer_triplet_cost_over_J"]*sum(
        (ident+spin.physical_swap(*p))/2 for p in cfg["dimer_pairs"])
    ideal, full = [], []
    for p,j in zip(cfg["zero_based_leaf_contacts"],cfg["contact_J_over_J"]):
        v = j*(spin.physical_swap(*p)/2-ident/4)
        h = basis.conj().T@(h0+v)@basis
        ideal.append(d@spin.evolution(d.T@h@d,2*np.pi))
        full.append(spin.evolution(h,2*np.pi)@d)
    return ideal,full


def compare():
    ideal, full = contact_isometries()
    q = 3
    # Branchwise signed comparison lives on the actual five singlet-sector states.
    k = ideal[0]@ideal[1].conj().T
    assert abs(np.trace(k))<1.e-12
    np.testing.assert_allclose(k@ideal[1],ideal[0],atol=2.e-12)
    basis = np.eye(4)

    def branch_choi(branch, isometry):
        return np.kron(basis[:,3*branch],isometry.reshape(-1)/np.sqrt(q))

    a,b = [branch_choi(i,u) for i,u in enumerate(ideal)]
    dyad = lambda x,y: np.outer(x,y.conj())
    p = dyad(a,a)+dyad(b,b)
    offdiag = np.kron(dyad(basis[:,0],basis[:,3]),np.kron(k,np.eye(q)))
    sx = offdiag+offdiag.conj().T
    sy = -1j*(offdiag-offdiag.conj().T)
    target = (a+b)/np.sqrt(2)
    fidelity = dyad(target,target)
    lower = p+(sx-np.eye(len(sx)))/2
    eig = np.linalg.eigvalsh(fidelity-lower)
    assert min(eig)>-2.e-12
    # The unconditioned inventory/reference comparison alone misses the ideal event.
    bare = np.kron(dyad(basis[:,0],basis[:,3]),np.eye(15))
    assert abs(np.vdot(target,(bare+bare.T)@target))<1.e-12
    z = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    wrong = sum(branch_choi(i,u@z) for i,u in enumerate(ideal))/np.sqrt(2)
    coherent_actual = sum(branch_choi(i,u) for i,u in enumerate(full))/np.sqrt(2)
    states = {"ideal":fidelity,"classical_schedule":p/2,
              "unseen_common_qutrit_phase_before_each_edge":dyad(wrong,wrong),
              "relative_i_phase":dyad((a+1j*b)/np.sqrt(2),(a+1j*b)/np.sqrt(2)),
              "2331_two_full_single_pulses_if_router_exact":dyad(coherent_actual,coherent_actual)}
    rows = {}
    for name,rho in states.items():
        probs,s,t,f = (round_num(np.trace(op@rho)) for op in (p,sx,sy,fidelity))
        rows[name] = {"branch_partner_pass":probs,"signed_x":s,"signed_y":t,
                      "full_choi":f,"lower_from_branch_and_signed_x":round_num(max(0.,probs-(1-s)/2))}
    assert rows["unseen_common_qutrit_phase_before_each_edge"]["signed_x"]==1
    assert rows["unseen_common_qutrit_phase_before_each_edge"]["full_choi"]==0
    assert rows["classical_schedule"]["branch_partner_pass"]==1
    assert rows["classical_schedule"]["full_choi"]==.5
    return rows


def thermal():
    # One independent, equilibrated, two-position flag for each interrogation.
    gap = np.log(3)
    p = 1/(1+np.exp(-gap))
    votes = {}
    for n in (1,3,5):
        good = sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(n//2+1,n+1))
        votes[str(n)] = round_num(good)
    return {"example_beta_gap":round_num(gap),"best_equal_prior_route_probability_by_flag_count":votes,
            "minimum_beta_gap_for_99_percent_per_one_flag":round_num(np.log(99))}


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check",action="store_true")
    checking = arg.parse_args().check
    out = {"round":2332,"inventory":inventory(),"choi":compare(),"thermal_flag":thermal()}
    data = (json.dumps(out,indent=2,allow_nan=False)+"\n").encode()
    dest = HERE/"independent_results.json"
    if checking:
        if data != dest.read_bytes():
            raise SystemExit("2332 independent results mismatch")
    else:
        with dest.open("xb") as file:
            file.write(data)
    print("2332 independent",sha256(data).hexdigest()[:12])
