"""Conditional two-pair test: count readout versus the actual coupled energy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
K = np.diag([0., 1., 1., 2.])
# Basis 00,01,10,11, with one excitation per pair in physical addresses (L,R).
CODE = [5, 6, 9, 10]  # 0101, 0110, 1001, 1010
PROJS = [np.diag(np.diag(K) == k).astype(float) for k in range(3)]


def apparatus(g, delta):
    bits = [[(i >> j) & 1 for j in (3,2,1,0)] for i in range(16)]
    excitation = np.diag([sum(b) for b in bits])
    total = np.diag([b[0]+b[2]+delta*(b[0]-b[2]) for b in bits]).astype(float)
    total[5,10] = total[10,5] = g
    np.testing.assert_allclose(total@excitation,excitation@total)
    for pair in ((0,1),(2,3)):
        count = np.diag([b[pair[0]]+b[pair[1]] for b in bits])
        np.testing.assert_allclose(total@count,count@total)
    bare = total[np.ix_(CODE,CODE)]
    return bare


def gibbs(h, beta):
    eig, vec = np.linalg.eigh(h)
    population = np.exp(-beta*eig)
    population /= sum(population)
    return eig, population, (vec*population)@vec.T


def read_probs(state):
    return np.array([np.trace(p@state) for p in PROJS])


def kl(p,q):
    return float(p@np.log(p/q))


def analyze(g, delta, beta=1.2, other_beta=.4):
    h = apparatus(g,delta)
    eig, p, rho = gibbs(h,beta)
    _, q, sig = gibbs(h,other_beta)
    omega = math.hypot(1.,g)
    spec = np.array([1-omega,1-delta,1+delta,1+omega])
    np.testing.assert_allclose(eig,spec,atol=1e-13)
    cross = (1-1/omega)/2
    trans = np.array([[1-cross,0,0,cross],[0,1,1,0],[cross,0,0,1-cross]])
    pk, qk = read_probs(rho), read_probs(sig)
    np.testing.assert_allclose(pk,trans@p,atol=1e-13)
    np.testing.assert_allclose(qk,trans@q,atol=1e-13)
    after = sum(project@rho@project for project in PROJS)
    h_off = apparatus(0,delta)
    work_to_off = float(np.trace((h_off-h)@rho))
    work_to_on = float(np.trace((h-h_off)@after))
    work = float(np.trace(h@(after-rho)))
    expected = g*g/omega*math.sinh(beta*omega)/(math.cosh(beta*omega)+math.cosh(beta*delta))
    np.testing.assert_allclose([work,work_to_off,work_to_on],[expected,expected,0],atol=1e-13)
    signs = []
    for pair in ([np.array([1,0,0,1])/math.sqrt(2),np.array([1,0,0,-1])/math.sqrt(2)],
                 [np.array([0,0,1,0]),np.array([0,1,0,0])]):
        a,b = [np.outer(v,v) for v in pair]
        np.testing.assert_allclose(read_probs(a),read_probs(b))
        signs.append(float((beta-other_beta)*np.trace(h@(a-b))))
    sharp = 2*abs(beta-other_beta)*max(abs(g),abs(delta))
    np.testing.assert_allclose(max(abs(x) for x in signs),sharp)
    # Spin-axis off-diagonal coupling can reverse its sign while all Gibbs count data and work agree.
    _,_,mirror = gibbs(apparatus(-g,delta),beta)
    np.testing.assert_allclose(read_probs(mirror),pk)
    full = kl(p,q)
    loss = full-kl(pk,qk)
    assert loss > -1e-14
    if delta == 0 and g == 0:
        assert abs(loss)<1e-14
    else:
        assert loss>0
    if g == 0:
        assert loss <= pk[1]*(beta-other_beta)**2*delta**2/2+1e-14
    # Purifying register remains in the test: entanglement fidelity under the bare Lüders read.
    eig, vec = np.linalg.eigh(rho)
    purification = ((vec*np.sqrt(eig))@vec.T).reshape(-1)
    partner_return = sum(float(purification@np.kron(project,np.eye(4))@purification)**2
                         for project in PROJS)
    np.testing.assert_allclose(partner_return,pk@pk)
    rounded = lambda val: round(float(val),12) + 0.
    return {"pair_hop_g":g,"single_occupancy_detuning_delta":delta,
            "count_probabilities_at_beta":list(map(rounded,pk)),
            "full_relative_entropy_nat":rounded(full),"count_relative_entropy_loss_nat":rounded(loss),
            "average_quench_on_to_off_work":rounded(work_to_off),
            "average_quench_off_to_on_work":rounded(work_to_on),
            "sharp_hidden_modular_change_for_equal_count_distributions_nat":rounded(sharp),
            "signed_challenge_even_phase_then_odd_subaddress_nat":list(map(rounded,signs)),
            "purified_source_return_after_unread_count":rounded(partner_return),
            "distinct_energy_labels_needed_for_exact_Gibbs_relative_entropy":int(len(set(np.round(spec,12))))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    rows=[analyze(g,delta) for g,delta in ((0.,0.),(0.,.04),(.08,0.),(.08,.04),(.04,.02),(-.08,.04))]
    out=json.dumps({"round":2489,"energy_unit":"Delta=1","beta_Delta":1.2,
                    "other_beta_Delta":.4,"cases":rows},indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        assert target.read_text(encoding="utf-8")==out
    else:
        target.write_text(out,encoding="utf-8")
    print("2489 independent",hashlib.sha256(out.encode()).hexdigest()[:12])
