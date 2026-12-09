"""A nonuniform clock, one quantum record, and two energy-preserving null tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ENERGY = np.array([0,15,48,80])
G = 0.4
H = np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
S = np.diag([1,1j])
GATES = [np.eye(2),np.array([[0,1],[1,0]]), H, S@H]
ROWS = np.array([[-1/np.sqrt(2),-1/np.sqrt(2),1,0],
                 [-1/np.sqrt(2),-1j/np.sqrt(2),0,1]])


def endpoint(t):
    # Each position has four relational energy nodes times two marker states.
    n = 7
    full = np.zeros((8*n,8*n),complex)
    marked = np.zeros((8,8),complex)
    for j,u in enumerate(GATES):
        marked[2*j:2*j+2,2*j:2*j+2] = u
    for x in range(n-1):
        amp = G*np.sqrt((x+1)*(n-1-x))
        block = marked if x==2 else np.eye(8)
        lo = slice(8*x,8*x+8)
        hi = slice(8*x+8,8*x+16)
        full[hi,lo] = amp*block
        full[lo,hi] = amp*block.conj().T
    e,v = np.linalg.eigh(full)
    arrival = (v[-8:]*np.exp(-1j*e*t))@v[:8:2].conj().T
    p = np.sin(G*t)**12
    np.testing.assert_allclose(arrival.conj().T@arrival,p*np.eye(4),atol=1e-13)
    psi = (arrival@np.full(4,.5)).reshape(4,2)/np.sqrt(p)
    rho = psi@psi.conj().T
    # Explicitly retain an arbitrary four-level partner, here in a Bell input.
    branch = arrival.reshape(4,2,4).transpose(0,2,1).reshape(16,2)/(2*np.sqrt(p))
    choi = branch@branch.conj().T
    pt = choi.reshape(4,4,4,4).transpose(0,3,2,1).reshape(16,16)
    return p,rho,-np.minimum(np.linalg.eigvalsh(pt),0).sum()


def compute():
    gaps = sorted(int(ENERGY[j]-ENERGY[i]) for j in range(4) for i in range(j))
    assert len(set(gaps))==6
    marker = np.array([u[:,0] for u in GATES])
    gram = marker@marker.conj().T
    np.testing.assert_allclose(ROWS@marker,0,atol=1e-14)
    effect = ROWS.conj().T@ROWS/4
    bound = (3-2*np.sqrt(2))/16
    sharp = np.array([1,1,1,(1+1j)/np.sqrt(2)])/2
    np.testing.assert_allclose(np.vdot(sharp,effect@sharp).real,bound)
    N = 2**18
    tick = np.arange(N)*(2*np.pi/N)
    phase_states = np.exp(-1j*np.outer(ENERGY,tick))
    clicks = np.sum(abs(ROWS@phase_states)**2,axis=0)/16
    derivative = (1+np.sqrt(2))*(ENERGY[2]+ENERGY[3]+np.sqrt(2)*ENERGY[1])/8
    k = clicks.argmin()
    sampled = clicks[k]
    certified_lo = max(bound,sampled-derivative*np.pi/N-1e-12)
    results = []
    for t in (np.pi/(2*G),np.pi/(2*G)-.55):
        p,rho,neg = endpoint(t)
        np.testing.assert_allclose(rho,gram/4,atol=1e-14)
        np.testing.assert_allclose(neg,5/(4*np.sqrt(2)))
        results.append(dict(t=t,arrival=p,conditional_click=abs(np.trace(effect@rho)),
                            partner_negativity=neg))
    count = math.ceil(math.log(.05)/math.log1p(-bound))
    return dict(energy=ENERGY.tolist(), gaps=gaps, compensated_reference=(80-ENERGY).tolist(),
                quantum_gram_eigenvalues=np.linalg.eigvalsh(gram).tolist(),
                random_phase_sharp_click_lower=bound,
                common_time_click_bounds=[certified_lo,sampled+1e-12],grid_size=N,
                derivative_bound=derivative,near_minimal_tick=tick[k],
                returned_samples_for_zero_clicks_95_percent=count,
                null_probability_after_count=(1-bound)**count,
                dephasing_fraction_at_conservative_limit=4*bound,windows=results)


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
        np.testing.assert_allclose(a,b,rtol=3e-10,atol=3e-10)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = compute()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3615 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
