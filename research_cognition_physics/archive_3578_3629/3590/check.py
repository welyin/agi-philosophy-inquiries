"""Charged boundary of a boundary on four real Z3 flux registers with Gauss's law."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="results.json"


def compute(cfg):
    a=json.loads((HERE/cfg["equilibrium"]).read_bytes())["selected_spacing_in_s"]
    sx,sy=a*np.exp([cfg["strain"],-cfg["strain"]])
    x,y=[s*np.exp((1-s*s)/2) for s in (sx,sy)]
    n=cfg["clock_states_per_link"]
    edges=[(0,1),(1,3),(0,2),(2,3)]
    anchors=[0,1,2,3,1,3,2,3,3]
    keys=[]
    for role,anchor in enumerate(anchors):
        for electric in itertools.product(range(n),repeat=4):
            div=np.zeros(4,int)
            div[anchor]+=1
            div[0]-=1
            for field,(u,v) in zip(electric,edges):
                div[u]+=field
                div[v]-=field
            if np.all(div%n==0):
                keys.append((role,electric))
    ids={key:i for i,key in enumerate(keys)}
    assert len(keys)==9*n
    h=np.zeros((len(keys),len(keys)))
    def term(out,inp,which,weight):
        for i,(role,field) in enumerate(keys):
            if role==inp:
                v=list(field)
                if which is not None:
                    v[which]=(v[which]+1)%n
                j=ids[out,tuple(v)]
                h[j,i]+=weight
                h[i,j]+=weight
    for j,(u,v) in enumerate(edges):
        gamma=(x,y,y,x)[j]
        term(4+j,u,j,gamma)
        term(4+j,v,None,-gamma)
    for e,move,w in ((4,1,y),(5,None,x),(6,3,-x),(7,None,-y)):
        term(8,e,move,w)
    face=[i for i,(r,_) in enumerate(keys) if r==8]
    ring=[ids[0,(k,k,-k%n,-k%n)] for k in range(n)]
    energy=np.array([sum(1-np.cos(2*np.pi*np.asarray(v)/n)) for _,v in keys])
    entries={}
    for strength in cfg["electric_couplings"]:
        bare=strength*energy
        ham=h+np.diag(bare)
        val,vec=np.linalg.eigh(ham)
        for label in range(n):
            initial=np.zeros(len(keys),complex)
            initial[ring]=np.exp(2j*np.pi*label*np.arange(n)/n)/np.sqrt(n)
            second=(ham@ham@initial)[face]
            third=(ham@ham@ham@initial)[face]
            coeff=np.vdot(second,second).real/4
            expected=(x*y)**2*(2-2*np.cos(2*np.pi*label/n))/4
            np.testing.assert_allclose(coeff,expected,atol=1e-13)
            e0=abs(initial)**2@bare
            tests={}
            for t in cfg["times"]:
                final=vec@(np.exp(-1j*t*val)*(vec.T@initial))
                prob=sum(abs(final[face])**2)
                field_work=abs(final)**2@bare-e0
                switch_off=-np.vdot(final,h@final).real
                np.testing.assert_allclose(field_work,switch_off,atol=1e-12)
                tests[str(t)]=dict(face_record=prob,flux_energy_gain=field_work,
                                     coupling_switch_off_work=switch_off)
            entries[f"electric_{strength}_holonomy_{label}"]=dict(
                 prob_t4_coefficient=coeff,prob_t6_when_t4_zero=np.vdot(third,third).real/36
                 if label==0 else None,windows=tests)
    return dict(gauge_invariant_basis_states=len(keys),gx=x,gy=y,readouts=entries,
                initial_electric_diagonal_identical_for_all_input_labels=True)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    elif actual is None:
        assert saved is None
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
