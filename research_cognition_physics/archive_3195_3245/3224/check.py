"""Two freely recoiling platforms, quantized relative motion and all five exchange bridges."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
B = runpy.run_path(str(HERE/C["bridge_material"]))
N = C["sector_cutoff_n"]
ER = C["relative_recoil_Jzz"]
PHI = math.pi*C["phase_over_pi"]
Ns = np.arange(-N,N+1)


def groups(orientations):
    # Terms per disjoint pair of orbital indices; shape (translated targets, sources).
    configs, lookup = B["CONFIGS"], B["INDEX"]
    orbital_pairs = [(a,0,1,2,3) for a in range(3)] + [(3,0,1,3,4),(3,1,2,5,6)]
    records = []
    for axis,l,r,ev,od in orbital_pairs:
        direction = orientations[axis == 3]
        for source,aux,kind in [(l,ev,"constant"),(r,ev,"cos"),(r,od,"sin")]:
            original, target = [], []
            for j,cfg in enumerate(configs):
                if cfg[axis] == source:
                    other = list(cfg)
                    other[axis] = aux
                    original.append(j)
                    target.append(lookup[tuple(other)])
            records.append((np.array(original),np.array(target),kind,direction))
    return records


def apply_parts(state, diagonal, records):
    out = diagonal[:,None]*state
    g = math.sqrt(2)*B["ARM"]
    for src,tgt,kind,sig in records:
        if kind == "constant":
            out[tgt] += g*state[src]
            out[src] += g*state[tgt]
        else:
            positive = -g*np.exp(1j*sig*PHI)/2
            if kind == "sin":
                positive *= -1j*sig
            # cos and sin are real multiplication operators; each is Hermitian.
            for dest,start in ((src,tgt),(tgt,src)):
                out[dest,1:] += positive*state[start,:-1]
                out[dest,:-1] += positive.conjugate()*state[start,1:]
    return out


def evolve(ori, initial, diagonal, q):
    rec = groups(ori)
    kinetic = ER*(Ns+q)**2
    def action(st):
        return apply_parts(st, diagonal, rec) + kinetic*st
    # Midpoint numerical shift; all coupling row sums are at most this bound.
    hopbound = 10*math.sqrt(2)*B["ARM"]
    low,high = min(diagonal)-hopbound,max(diagonal)+max(kinetic)+hopbound
    center, radius = (high+low)/2,(high-low)/2
    step, order = 0.005, 16
    y = initial.astype(complex)
    energy0 = np.vdot(y, action(y)).real
    records = {}
    for s in range(1, round(max(C["hold_times_hbar_over_Jzz"])/step)+1):
        term, updated = y, y.copy()
        for power in range(1,order+1):
            term = (-1j*step/power)*(action(term)-center*term)
            updated += term
        y = updated
        if not any(abs(s*step-t)<1e-12 for t in C["hold_times_hbar_over_Jzz"]):
            continue
        probs = np.sum(np.abs(y)**2,axis=0)
        e_kin = probs@kinetic
        e_total = np.vdot(y,action(y)).real
        excited = probs[(abs(Ns)>=2)&(abs(Ns)<=10)].sum()
        assert abs(probs.sum()-1)<2e-11 and abs(e_total-energy0)<2e-9
        records[str(round(s*step,3))] = {"p2_to_p10_inclusive": excited,
            "mean_relative_p":probs@(Ns+q), "relative_kinetic_energy": e_kin,
            "initial_internal_energy":energy0-initial_p2(initial,q),
            "internal_energy_change": e_total-e_kin-(energy0-initial_p2(initial,q)),
            "total_energy_drift":e_total-energy0}
    single_remainder = (step*radius)**(order+1)/math.factorial(order+1)
    remainder = math.expm1((max(C["hold_times_hbar_over_Jzz"])/step) * single_remainder)
    assert remainder<1e-10
    return records, remainder


def initial_p2(initial,q):
    return np.sum(np.abs(initial)**2,axis=0) @ (ER*(Ns+q)**2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt=parser.parse_args()
    diagonal=B["diagonals"](C["background"])
    h,_,_=B["path_operators"](PHI)
    _,vec=np.linalg.eigh(h+np.diag(diagonal))
    motor = np.zeros(len(Ns))
    motor[np.array(C["initial_n"])+N] = C["initial_amplitude_ratios"]
    motor /= np.linalg.norm(motor)
    initial = vec[:,[C["clamped_preparation_index"]]]*motor[None,:]
    out={}
    w=C["quasimomentum_halfwidth"]
    order_q=C["quasimomentum_gauss_order"]
    nodes,weights=np.polynomial.legendre.leggauss(order_q)
    max_numerical_error=0
    for name, signs in {"same":(1,1),"opposed":(1,-1)}.items():
        rows=[]
        for x in nodes:
            obs,err=evolve(signs,initial,diagonal,x*w)
            rows.append(obs)
            max_numerical_error=max(max_numerical_error,err)
        out[name]={s:{k:sum(z*r[s][k]/2 for z,r in zip(weights, rows))
                      for k in rows[0][s]} for s in rows[0]}
    # In the untruncated relative line, n moves at most one in each kinetic
    # coupling. Only the phi-dependent bounded part enters the interaction picture.
    # Its norm is bounded by four independent carriers, each of whose right
    # endpoint couples to (even,odd) along one unit vector. Neutral two links
    # have different right endpoints and independent auxiliary pairs.
    changing_bound = 4*math.sqrt(2)*B["ARM"]
    tmax = max(C["hold_times_hbar_over_Jzz"])
    x = changing_bound*tmax
    order=N # initial support |n|<=1; first omitted excursion requires N jumps.
    tail = x**order/math.factorial(order)/(1-x/(order+1))
    # Comparing full and truncated propagators termwise costs two tails.
    # Drop scalar q^2; order-m derivative of U(q) has norm at most (t*2ER*N)^m.
    # An expectation of an observable of norm 1 then has derivative <=(4tER*N)^m.
    # Both the positive quadrature and the true integral integrate degree 2r-1 exactly.
    degree=2*order_q
    q_error=2*(4*tmax*ER*N*w)**degree/math.factorial(degree)
    prob_error=2*(2*tail+max_numerical_error)+q_error
    assert abs(out["same"][str(tmax)]["p2_to_p10_inclusive"]-out["opposed"][str(tmax)]["p2_to_p10_inclusive"])>2*prob_error
    int_norm=(max(diagonal)-min(diagonal))/2+10*math.sqrt(2)*B["ARM"]
    out.update({"initial_relative_kinetic_energy":initial_p2(initial,0)+ER*w*w/3,
                "state_truncation_error_bound":2*tail, "quasimomentum_probability_quadrature_bound":q_error,
                "finite_evolution_state_error_bound":max_numerical_error,"window_probability_absolute_error_bound":prob_error,
                "relative_kinetic_energy_error_via_bounded_internal_energy":prob_error*int_norm,
                "maximum_norm_of_momentum_changing_terms":changing_bound})
    def rounded(x):
        if isinstance(x,dict):
            return {k:rounded(v) for k,v in x.items()}
        return float(f"{float(x):.9g}")
    result=rounded(out)
    path=HERE/"results.json"
    if opt.check:
        saved=json.loads(path.read_text(encoding="utf-8"))
        def compare(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
            return abs(a-b)<1e-9
        assert compare(saved,result)
        print("3224 translation invariant five-bridge recoil OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
