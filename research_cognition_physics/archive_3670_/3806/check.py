"""Opposite phase kicks and dipole absorption on an unchanged transverse electrostatic cut."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def thermal(energy,theta):
    if theta==0:
        p=np.zeros_like(energy)
        p[0]=1.
        return p
    p=np.exp(-(energy-energy[0])/theta)
    return p/p.sum()


def spectra(y,potential,links):
    h=np.diag(potential.copy())
    for stride,t in links:
        assert t>=0
        h+=2*t*np.eye(len(y))
        off=np.full(len(y)-stride,-t)
        h+=np.diag(off,stride)+np.diag(off,-stride)
    e,v=np.linalg.eigh(h)
    return h,e,v


def factors(y,links,states,p):
    return [(s*(y[1]-y[0]),t,float((states[:-s]*states[s:]).sum(axis=0)@p)) for s,t in links]


def work(k,c):
    return sum(4*t*overlap*math.sin(k*distance/2)**2 for distance,t,overlap in c)


def row(y,pot,links,theta,ks):
    h,e,v=spectra(y,pot,links)
    p=thermal(e,theta)
    coeff=factors(y,links,v,p)
    results=[work(k,coeff) for k in ks]
    dipoles=v.T@(y[:,None]*v)
    de=e[None,:]-e[:,None]
    weights=np.triu((p[:,None]-p[None,:])*de*dipoles**2,1)
    moment=weights.sum()
    closed=sum(t*overlap*distance**2 for distance,t,overlap in coeff)
    assert np.isclose(moment,closed,rtol=1e-9,atol=1e-7)
    rho=(v*p)@v.T
    for k,target in zip(ks,results):
        # Full positive / negative unitary evolution, independent of the hopping formula.
        phase=np.exp(1j*y*k)
        rr=rho*np.outer(phase,phase.conj())
        exact=np.sum(h.T*(rr.real-rho))
        assert np.isclose(exact,target,rtol=1e-9,atol=1e-8)
    return {"work_meV":results,"dipole_moment_meV_nm2":float(moment),
            "first_line_fraction":float(weights[0,1]/moment),
            "missing_above_5meV_fraction":float(weights[de>5].sum()/moment),
            "work_per_k2_over_full_moment":[w/k**2/moment for w,k in zip(results,ks)],
            "spatial_coherence":[c for _,_,c in coeff]}


def finite_work(y, pot, links, theta, k, duration, hbar):
    h, e, states = spectra(y,pot,links)
    p = thermal(e,theta)
    # The two signs are issued to independent copies. During the kick the original H remains on.
    energies = []
    for sign in [-1, 1]:
        field = h-np.diag(sign*hbar*k*(y-y.mean())/duration)
        ev, basis = np.linalg.eigh(field)
        transitions = states.T@((basis*np.exp(-1j*(ev-ev[0])*duration/hbar))@(basis.T@states))
        final = abs(transitions)**2@p
        energies.append(float((e-e[0])@(final-p)))
    return sum(energies)/2


def calculate(cfg):
    table=read(cfg["profiles"])
    params=read(cfg["parameters"])
    frac=(read(cfg["compensation"])["nominal"]["charge_compensation_mV"]-20)/20
    charge=(1-frac)*np.array(table["charged20"])+frac*np.array(table["charged40"])
    ys=np.array(table["y_nm"])
    step=cfg["grid_nm"]
    assert np.allclose(np.diff(ys),step)
    mass=params["nominal_effective_mass_ratio"]
    near=params["free_mass_kinetic_meV_nm2"]/(mass*step**2)
    far=cfg["far_hop_meV"]
    stride=round(cfg["far_hop_distance_nm"]/step)
    assert math.isclose(stride*step,cfg["far_hop_distance_nm"])
    ks=cfg["kick_nm_inverse"]
    mask=(ys<0)&(abs(ys)<cfg["outer_wall_nm"])
    yy=ys[mask]
    vv=1000*np.array(table["empty"])[mask]
    def cold_work(links):
        _,e,v=spectra(yy,vv,links)
        return work(ks[0],factors(yy,links,v,thermal(e,0)))
    target=cold_work([(1,near)])
    lo,hi=near/4,near
    def candidate(t):
        return cold_work([(1,t),(stride,far)])
    assert candidate(lo)<target<candidate(hi)
    for _ in range(40):
        mid=(lo+hi)/2
        if candidate(mid)>target:
            hi=mid
        else:
            lo=mid
    tuned=(lo+hi)/2
    assert abs(candidate(tuned)-target)<1e-9
    rows={}
    for gas in cfg["gas_temperatures_meV"]:
        for key,pot in [("empty",table["empty"]),("charge",charge)]:
            for side in [-1,1]:
                mask=(ys*side>0)&(abs(ys)<cfg["outer_wall_nm"])
                for law,links in [("nearest",[(1,near)]),("extended",[(1,tuned),(stride,far)])]:
                    rows[f"{gas},{key},{side},{law}"]=row(ys[mask],1000*np.asarray(pot)[mask],links,gas,ks)
    r=lambda k1,k2:(math.sin(k2*step/2)/math.sin(k1*step/2))**2
    eps=cfg["relative_k_calibration_halfwidth"]
    ratios=[r(ks[0]*(1+eps),ks[1]*(1-eps)),r(ks[0]*(1-eps),ks[1]*(1+eps))]
    cold=rows["0,empty,-1,extended"]
    cs=[(step,tuned,cold["spatial_coherence"][0]),(stride*step,far,cold["spatial_coherence"][1])]
    energy_error=cfg["force_pulse_readout_energy_halfwidth_meV"]
    first=[work(ks[0]*(1-eps),cs)-energy_error,work(ks[0]*(1+eps),cs)+energy_error]
    second=[work(ks[1]*(1-eps),cs)-energy_error,work(ks[1]*(1+eps),cs)+energy_error]
    # Nearest-neighbour compatibility of displayed meter readings admits both reading errors.
    lower_pred=(first[0]-energy_error)*ratios[0]-energy_error
    finite={}
    for law,links in [("nearest",[(1,near)]),("extended",[(1,tuned),(stride,far)])]:
        finite[law]={}
        for duration in cfg["flat_pulse_durations_ps"]:
            finite[law][str(duration)]=[finite_work(yy,vv,links,0.,k,duration,params["h_meV_ps"]/(2*math.pi)) for k in ks]
    return {"square_pulse_cold_empty_meV":finite,"nearest_hop_meV":near,"refitted_hop_meV":tuned,"nominal_ratio":r(*ks),
            "ratio_under_wavevector_error":ratios,"cold_rival_disjoint_margin_meV":lower_pred-second[1],
            "rows":rows}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=calculate(read("inputs.json"))
    if ap.parse_args().check:
        assert matches(result,read("results.json"))
        print("3806 inclusive kick work, complete dipole moment and alternative dispersion verified")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
