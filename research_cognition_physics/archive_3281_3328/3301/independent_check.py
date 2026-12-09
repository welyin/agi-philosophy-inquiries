"""Closed integer-source cycle and the division of endpoint charge in a compact factor."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"independent_inputs.json").read_bytes())
U,V,K1 = CFG["U"],CFG["V"],CFG["K1"]
L = CFG["geometry"][2]
site = CFG["write_at_z"]
write = np.eye(L)[site]
D = np.roll(np.eye(L),1,axis=0)-np.eye(L)
q = D@write


def read(e):
    div = D@e
    partner = q-div
    coeff_e = np.fft.rfft(div)[CFG["retained_ks"]]/np.fft.rfft(q)[CFG["retained_ks"]]
    np.testing.assert_allclose(coeff_e.imag,0,atol=3e-13)
    return {"e":e.tolist(),"div_e":div.tolist(),"partner":partner.tolist(),
            "div_e_over_source_fourier":coeff_e.real.tolist()}


def harmonic():
    # Constrained static calculation directly in position space with the pinned global flux.
    eye = np.eye(L)
    Hess = 2*U*eye+V*(D.T@D)
    B = np.ones((L,1))
    KKT = np.block([[Hess,B],[B.T,np.zeros((1,1))]])
    e = np.linalg.solve(KKT,np.r_[V*D.T@q,1.])[:L]
    energy = U*(e@e)+V/2*((q-D@e)@(q-D@e))
    # This e has one ordinary (not Kelvin) conjugate angle, hence K1/4.
    dynamic = K1/4*(D.T@D)@Hess
    vals,vec = np.linalg.eigh(dynamic)
    freq = np.sqrt(np.maximum(vals,0.))
    def time_e(t):
        return e+vec@(np.cos(t*freq)*(vec.T@(write-e)))
    return {"minimum_energy":energy,"static":read(e),"after_single_write":
            [{"time":t,"read":read(time_e(t))} for t in CFG["wait_times"]]}


def compact(cut):
    basis = [s for s in itertools.product(range(-cut,cut+1),repeat=L) if sum(s)==0]
    index = {s:i for i,s in enumerate(basis)}
    b = np.asarray(basis)
    n = -b@D.T
    H0 = np.diag(U*(b*b).sum(axis=1)+V/2*(n*n).sum(axis=1))
    outside_edges = {}
    for i,config in enumerate(b):
        for j in range(L):
            moved = config.copy()
            moved[j] += 1
            moved[(j+1)%L] -= 1
            dest = index.get(tuple(moved))
            if dest is not None:
                H0[i,dest] -= K1/8
                H0[dest,i] -= K1/8
            for sign in (1,-1):
                key = tuple(config+sign*(moved-config))
                if key not in index:
                    outside_edges.setdefault(key,[]).append(i)
    # A translated regulator makes external write/erase a unitary identification even at cutoff.
    delta_energy = U*(1+2*b[:,site])
    Hq = H0+np.diag(delta_energy)
    e0,v0 = np.linalg.eigh(H0)
    eq,vq = np.linalg.eigh(Hq)
    ground = v0[:,0]
    groundq = vq[:,0]
    pop0 = ground**2
    np.testing.assert_allclose(pop0@b,np.zeros(L),atol=1e-13)
    input_work = pop0@delta_energy
    np.testing.assert_allclose(input_work,U,atol=3e-13)
    coeff = vq.T@ground
    def residual(state,energy,H):
        missing = [-K1/8*state[sources].sum() for sources in outside_edges.values()]
        return np.hypot(np.linalg.norm(H@state-energy*state),np.linalg.norm(missing))
    # Min-max: at fixed unit winding, any other configuration costs at least 1.5 above write.
    # Subtract the full exchange-operator norm L*K1/4 from bare second eigenvalues.
    gap_sep_q = U+min(2*U,2*V)-L*K1/4-eq[0]
    gap_sep_0 = 2*U+2*V-L*K1/4-e0[0]
    rq,r0 = residual(groundq,eq[0],Hq),residual(ground,e0[0],H0)
    assert gap_sep_q>0 and gap_sep_0>0
    safe_overlap_distance = np.sqrt(2)*rq/gap_sep_q
    n_norm = np.sqrt(2*(eq[0]-U+L*K1/4)/V)
    def position(p):
        return read(write+p@b)
    def branch(t):
        state = vq@(np.exp(-1j*(eq-eq[0])*t)*coeff)
        pop = abs(state)**2
        net = input_work-pop@delta_energy
        after = np.vdot(state,H0@state).real-e0[0]
        np.testing.assert_allclose(net,after,atol=1e-12)
        assert net > -1e-12
        return {"time":t,"read":position(pop),"work_of_inverse_gate":-pop@delta_energy,
                "remanent_excitation_after_removing_pair":after}
    return {"cutoff":cut,"number_states":len(b),"actual_pair_q":q.tolist(),
            "insertion_work":input_work,"relaxed_pair_cost":eq[0]-e0[0],
            "excess_after_sudden_write":e0[0]+input_work-eq[0],
            "sudden_write_to_held_ground_probability":coeff[0]**2,
            "uncut_static_error_certificate":{"held_source_residual":rq,
                "empty_residual":r0,"excited_spectrum_distance_lower":gap_sep_q,
                "max_error_source_cost":rq**2/gap_sep_q+r0**2/gap_sep_0,
                "max_error_one_mean_partner":2*n_norm*safe_overlap_distance},
            "static":position(groundq**2),"cycle":[branch(t) for t in CFG["wait_times"]]}


def sanitize(x):
    if isinstance(x,(float,np.floating)):
        return 0. if abs(x)<1e-12 else float(f"{x:.11g}")
    if isinstance(x,list):
        return [sanitize(v) for v in x]
    if isinstance(x,dict):
        return {k:sanitize(v) for k,v in x.items()}
    return x


def compute():
    h = harmonic()
    cuts = [compact(c) for c in CFG["residual_flux_cutoffs"]]
    last,prev = cuts[-1],cuts[-2]
    convergence = {"pair_cost_change":abs(last["relaxed_pair_cost"]-prev["relaxed_pair_cost"]),
            "max_static_endpoint_change":np.max(abs(np.array(last["static"]["partner"])-prev["static"]["partner"])),
            "max_cycle_endpoint_change":max(np.max(abs(np.array(a["read"]["partner"])-b["read"]["partner"]))
                  for a,b in zip(last["cycle"],prev["cycle"]))}
    return sanitize({"real_space_harmonic":h, "compact_source_and_cycle":last,
            "cutoff_history":[{"cutoff":r["cutoff"],"states":r["number_states"],"pair_cost":r["relaxed_pair_cost"],
                              "ground_source_endpoint":r["static"]["partner"][1]} for r in cuts],
            "last_cutoff_changes":convergence})


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=3e-11,rtol=2e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = compute()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3301 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
