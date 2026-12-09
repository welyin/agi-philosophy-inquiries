"""Local clock order, induced translations, and failure of nearest-link closure."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def hopping(cells,t1,t2):
    h=np.zeros((2*cells,2*cells))
    for j in range(cells):
        h[2*j,2*j+1]=h[2*j+1,2*j]=t1
        if j+1<cells:
            h[2*j+1,2*j+2]=h[2*j+2,2*j+1]=-t2
    return h


def weighted(h, profile):
    f=np.repeat(profile,2)
    return (f[:,None]+f[None,:])*h/2


def difference(weights):
    return np.kron(np.diag(weights,1)-np.diag(weights,-1), np.eye(2))


def unitary(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e))@v.T


def run(cfg):
    cells,j=cfg["cells"],cfg["step_after_cell"]
    f=np.ones(cells)
    g=f.copy()
    g[j+1:]+=cfg["step_increment"]
    ket=np.eye(2*cells)[:,2*j]
    read=(ket+np.eye(2*cells)[:,2*j+2])/math.sqrt(2)
    models=[]
    for t1,t2 in cfg["material_pairs"]:
        h=hopping(cells,t1,t2)
        # Nonmonotone profiles independently test all interior and boundary links.
        a=1.3+.2*np.sin(np.arange(cells)*1.2)
        b=1.1+.3*np.cos(np.arange(cells)*.9)
        first,second=weighted(h,a),weighted(h,b)
        wedge=a[:-1]*b[1:]-b[:-1]*a[1:]
        assert np.max(np.abs(first@second-second@first+.5*t1*t2*difference(wedge))) < 2e-15
        hf,hg=weighted(h,f),weighted(h,g)
        predicted=.5*t1*t2*(g[j+1]-g[j])
        pulses=[]
        for t in cfg["pulse_times"]:
            uf,ug=unitary(hf,t),unitary(hg,t)
            pfg=abs(read@(ug@uf@ket))**2
            pgf=abs(read@(uf@ug@ket))**2
            pulses.append((pfg-pgf)/t**2)
        assert abs(pulses[-1]-predicted)<.01
        # Physical orbital embedding inside the registered cell may affect velocity;
        # its anticommutator with a traceless two-band Hamiltonian cancels here.
        for q in cfg["qa_checks"]:
            z=cmath.exp(1j*q)
            hb=np.array([[0,t1-t2/z],[t1-t2*z,0]])
            derivative=np.array([[0,1j*t2/z],[-1j*t2*z,0]])
            off=np.diag([.07,.43])
            velocity=derivative+1j*(hb@off-off@hb)
            current=(hb@velocity+velocity@hb)/2
            assert np.allclose(current,t1*t2*math.sin(q)*np.eye(2),rtol=1e-12,atol=1e-13)
        models.append({"hoppings":[t1,t2],"gap_between_bands":2*abs(t1-t2),
                       "two_forward_order_probability_slope":predicted,
                       "finite_time_scaled_probability_differences":pulses})
    w,z=np.zeros(cells-1),np.zeros(cells-1)
    w[j],z[j+1]=1,1
    v1,v2=difference(w),difference(z)
    further=v1@v2-v2@v1
    assert abs(further[2*j,2*j+4]-1)<1e-14
    ratios=[math.sin(q)/q for q in cfg["qa_checks"]]
    lo,hi=0.,math.pi
    for _ in range(60):
        mid=(lo+hi)/2
        if math.sin(mid)/mid>.99:
            lo=mid
        else:
            hi=mid
    return {"material_models":models,"energy_translation_to_Bloch_momentum_ratios":ratios,
            "qa_max_one_percent_low_momentum_error":(lo+hi)/2,
            "two_cell_term_from_adjacent_translation_bracket":float(further[2*j,2*j+4])}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
