"""Finite population and coherence receipts, plus an actual accumulator circuit."""
import argparse
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
TOL = 1e-10


def local_gate(angle,phase):
    basis = np.array([[0,np.exp(1j*phase)],[np.exp(-1j*phase),0]],complex)
    return np.cos(angle)*np.eye(2)-1j*np.sin(angle)*basis


def gather(words,left,right,energy,angle,phase,rng):
    """Each reversible two-level exchange maps one material and the finite battery."""
    index = {w:i for i,w in enumerate(words)}
    top = energy[-1]+1
    rng_input = rng.normal(size=(len(words),2))+1j*rng.normal(size=(len(words),2))
    rng_input /= np.linalg.norm(rng_input)
    state = np.zeros((len(words),top+1,3,2),complex)
    state[:,0,0,:] = rng_input
    def compute_label():
        for tag,word in enumerate((left,right),start=1):
            selected = index[word]
            state[selected,:,[0,tag],:] = state[selected,:,[tag,0],:]
    def swap_leg(tag,site,high,low,initial_charge):
        final_charge = initial_charge+energy[high]-energy[low]
        assert 0<=initial_charge<final_charge<=top
        for j,word in enumerate(words):
            if word[site]!=high:
                continue
            word2 = word[:site]+(low,)+word[site+1:]
            k = index[word2]
            old = state[j,initial_charge,tag].copy()
            state[j,initial_charge,tag] = state[k,final_charge,tag]
            state[k,final_charge,tag] = old
    steps = []
    for tag,word in enumerate((left,right),start=1):
        charge = 0
        for pos,level in enumerate(word):
            for high in range(level,0,-1):
                steps.append((tag,pos,high,high-1,charge))
                charge += energy[high]-energy[high-1]
    compute_label()
    for s in steps:
        swap_leg(*s)
    before = state.copy()
    neutral = local_gate(angle,phase)
    state[:,:,1:3,:] = np.einsum("ab,ijbr->ijar",neutral,before[:,:,1:3,:])
    for s in reversed(steps):
        swap_leg(*s)
    compute_label()
    ref = rng_input.copy()
    slots = [index[left],index[right]]
    ref[slots] = neutral @ rng_input[slots]
    assert np.linalg.norm(state[:,0,0,:]-ref)<TOL
    state[:,0,0,:] = 0
    assert np.linalg.norm(state)<TOL
    return len(steps)*2


def deltas(rho,i,j,a):
    block = rho[np.ix_([i,j],[i,j])]
    out = []
    for k in range(4):
        gate = local_gate(a,k*np.pi/2)
        out.append(((gate@block@gate.conj().T)[0,0]-block[0,0]).real)
    even = (out[0]+out[2])/(2*np.sin(a)**2)
    odd = np.hypot(out[0]-out[2],out[1]-out[3])/(2*abs(np.sin(2*a)))
    return even,odd


def witnesses(rho,m,a):
    pair = np.kron(rho,rho)
    squared = []
    for i,j in [(0,1),(0,2),(1,2)]:
        even,odd = deltas(pair,3*i+j,3*j+i,a)
        assert abs(even)<TOL and abs(odd-abs(rho[i,j])**2)<TOL
        squared.append(odd)
    joint = np.ones((1,1))
    for _ in range(m):
        joint = np.kron(joint,rho)
    hot,mid = 2*3**(m-1),(3**m-1)//2
    j,_ = deltas(joint,hot,mid,a)
    p = rho.diagonal().real
    assert abs(j-(p[1]**m-p[2]*p[0]**(m-1)))<TOL
    weights = np.array([1,p[1]/p[0],(p[1]/p[0])**m])
    g = weights/weights.sum()
    bound = 3*np.sqrt(max(0,max(squared)))+(1-g[2])*abs(j)/p[0]**(m-1)
    distance = abs(np.linalg.eigvalsh(rho-np.diag(g))).sum()/2
    assert distance <= bound+TOL
    return {"coherence_squared":[round(float(y),8) for y in squared],
            "resonant_residual":round(float(j),8),"trace_distance":round(float(distance),8),
            "certified_upper_bound":round(float(min(1,bound)),8)}


def first_distinct_counts(m):
    for k in range(1,m+1):
        sectors = {}
        for high in range(k+1):
            for mid in range(k-high+1):
                e = high*m+mid
                if e in sectors:
                    return k
                sectors[e] = (mid,high)
    raise AssertionError("missing many-copy resonance")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    options = ap.parse_args()
    m = SPEC["model_m"]
    energy = (0,1,m)
    rho = np.diag(SPEC["source_populations"]).astype(complex)
    for i,j,key in [(0,1,"rho_01"),(0,2,"rho_0m"),(1,2,"rho_1m")]:
        rho[i,j] = complex(*SPEC[key])
        rho[j,i] = rho[i,j].conjugate()
    assert np.linalg.eigvalsh(rho).min()>0
    a = SPEC["pulse_angle"]
    thermal = np.diag(np.exp(-0.7*np.array(energy)))
    thermal /= np.trace(thermal)
    rng = np.random.default_rng(SPEC["seed"])
    jobs = [((i,j),(j,i)) for i,j in [(0,1),(0,2),(1,2)]]
    jobs.append(((2,)+(0,)*(m-1),(1,)*m))
    returns = [gather(list(product(range(3),repeat=len(w))),w,v,energy,a,0.61,rng)
               for w,v in jobs]
    first = [first_distinct_counts(k) for k in SPEC["comparison_ratios"]]
    assert first==SPEC["comparison_ratios"]
    outcome = {"round":2739,"first_population_resonance":first,
               "one_body_material_battery_swaps_per_job":returns,
               "gibbs":witnesses(thermal,m,a),"test_source":witnesses(rho,m,a)}
    # Clean signed zeros caused by algebraically zero finite floating point.
    data = (json.dumps(outcome,indent=2)+"\n").replace("-0.0,", "0.0,").encode()
    file = HERE/"results.json"
    if options.check:
        assert file.read_bytes()==data
    else:
        with file.open("xb") as f:
            f.write(data)
    print("2739 verified",hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
