"""Closed two-box charge counter for the free Hamiltonian Wilson material and a real gain mismatch."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
M=.25
L=8
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
ALPHA=[np.kron(X,s) for s in (X,Y,Z)]
BETA=np.kron(Z,np.eye(2))


def energies(size, rest=M, onsite=1., bond=1., naive=False):
    k=np.array(list(itertools.product(2*np.pi*np.arange(size)/size,repeat=3)))
    y=1-np.cos(k)
    if naive:
        # Same physical rest energy and the same quadratic coefficient of E^2.
        return np.sqrt(rest**2+(1+rest)*(np.sin(k)**2).sum(axis=1))
    m0=rest+3*(onsite-bond)
    ea=np.sqrt(bond**2*(np.sin(k)**2).sum(axis=1)+(m0+bond*y.sum(axis=1))**2)
    cross=y[:,0]*y[:,1]+y[:,1]*y[:,2]+y[:,2]*y[:,0]
    eb=np.sqrt(m0**2+2*bond*(m0+bond)*y.sum(axis=1)+2*bond*bond*cross)
    assert np.max(abs(ea-eb))<3e-15
    return ea


def ensemble(e,t,cap):
    # Independent Bernoulli factors in one box, before projection of A+B to fixed total charge.
    occupied_prob=np.repeat(1/(1+np.exp(e/t)),2)
    particles=np.array([1.])
    for p in occupied_prob:
        nxt=np.zeros(len(particles)+1)
        nxt[:-1]+=(1-p)*particles
        nxt[1:]+=p*particles
        particles=nxt
    prob=np.correlate(particles,particles,mode="full")
    q=np.arange(len(prob))-(len(particles)-1)
    normalization=np.sum(prob)
    assert abs(normalization-1)<2e-12
    grand_var=np.dot(q*q,prob)/normalization
    assert math.isclose(grand_var,2*np.sum(occupied_prob*(1-occupied_prob)),rel_tol=1e-12)
    fixed=prob**2*np.exp(-cap*q*q/(2*t))
    fixed/=np.sum(fixed)
    variance=np.dot(q*q,fixed)
    return dict(one_box_uncoupled_variance=grand_var,closed_pair_transfer_variance=variance,
                charge_bias_slope=2*variance/t, probability_one_transfer=float(fixed[abs(q)==1].sum()))


def physical_gauge(onsite):
    size=3
    sites=list(itertools.product(range(size),repeat=3))
    rng=np.random.default_rng(3493)
    phases=rng.normal(size=(len(sites),3))
    local=rng.normal(size=len(sites))
    def build(transform):
        h=np.kron(np.eye(len(sites)),(M+3*onsite)*BETA).astype(complex)
        for i,site in enumerate(sites):
            for a in range(3):
                target=list(site)
                target[a]=(target[a]+1)%size
                j=sites.index(tuple(target))
                phase=phases[i,a]+(local[i]-local[j] if transform else 0)
                jump=np.exp(1j*phase)*(ALPHA[a]/(2j)-BETA/2)
                h[4*i:4*i+4,4*j:4*j+4]+=jump
                h[4*j:4*j+4,4*i:4*i+4]+=jump.conj().T
        return h
    phase=np.repeat(np.exp(1j*local),4)
    expected=phase[:,None]*build(False)*phase.conj()
    error=np.max(abs(expected-build(True)))
    assert error<3e-15
    return error


def run():
    clean=energies(L)
    naive=energies(L,naive=True)
    drift=energies(L,onsite=1.01)
    assert sum(np.isclose(clean,M))==1 and sum(np.isclose(naive,M))==8
    table=[]
    for cap in (0.,.05):
        for t in (.025,.075,.15,.30):
            w,n,d=[ensemble(e,t,cap) for e in (clean,naive,drift)]
            table.append(dict(temperature=t,charging_coefficient=cap,wilson=w,matched_sine=n,
                              onsite_plus_one_percent=d,
                              eight_to_one_ratio=n["charge_bias_slope"]/w["charge_bias_slope"]))
    poles=[]
    for n in range(4):
        gap=M+2*n
        poles.append(dict(pi_components=n,multiplicity=math.comb(3,n), gap=gap,
                          gap_mismatched=gap+.03,
                          E2_curvature_coefficients=[1-gap]*n+[1+gap]*(3-n),
                          tag_force_equal_log_slopes=2*n,
                          tag_force_unequal_log_slopes=2*n+.03))
    return dict(sites_per_box=L**3, total_fermions_two_boxes=4*L**3, bare_mass=M,
                ramsey_corner_tags=poles, model_gauge_errors=[physical_gauge(x) for x in (1,1.01)],
                closed_charge=table)


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=5e-9,abs_tol=1e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    result=run()
    path=HERE/"independent_results.json"
    if check:
        assert close(result,json.loads(path.read_bytes()))
        print("3493 independent OK: single minimum, closed charge counter, protected charge and unprotected mass")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
