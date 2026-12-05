"""Rank-two graph extraction: correlated repeats and mixed-band leakage."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np


def proj(v):
    return np.outer(v,v.conj())


def run():
    i2=np.eye(2)
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    u=(np.cos(.29)*i2+1j*np.sin(.29)*x)@(np.cos(.16)*i2+1j*np.sin(.16)*y)
    graph=np.vstack([i2,u])/np.sqrt(2)
    complement=np.vstack([i2,-u])/np.sqrt(2)
    # Remote Bell half receives the transposed effect.
    gp=graph.conj()
    gm=complement.conj()
    exterior=[]
    for a,b in itertools.combinations(range(4),2):
        row=np.zeros(16)
        row[4*a+b]=1/np.sqrt(2)
        row[4*b+a]=-1/np.sqrt(2)
        exterior.append(row)
    w=np.array(exterior)
    coords=np.array([np.linalg.det(gp[[a,b],:]) for a,b in itertools.combinations(range(4),2)])
    assert abs(np.linalg.norm(coords)-1)<1e-14
    assert abs(coords[0]-.5)<1e-14 and abs(coords[-1]-.5)<1e-14
    # Direct Pluecker minors in this coordinate convention recover the conjugate SU(2).
    q=2*np.array([[-coords[3],coords[1]],[-coords[4],coords[2]]]).conj()
    assert np.linalg.norm(q-u)<1e-14
    rot=np.array([[1,1j],[1j,1]])/np.sqrt(2)
    g=gp@rot
    eff=.39*proj(g[:,0])+.81*proj(g[:,1])
    success=w@np.kron(eff/4,eff/4)@w.T
    assert np.linalg.norm(success-(.39*.81/16)*proj(coords))<1e-14
    # Identical clock choice on both shots: fixed E on every isolated shot, different joint state.
    joint=sum(np.kron(proj(g[:,j])/4,proj(g[:,j])/4) for j in range(2))/2
    corr_success=float(np.trace(w@joint@w.T).real)
    marginal=(g@g.conj().T)/2
    independent=float(np.trace(w@np.kron(marginal/4,marginal/4)@w.T).real)
    assert abs(corr_success)<1e-14 and abs(independent-1/64)<1e-14
    rows=[]
    for nu in [0,.55,.91,.999,1]:
        plus=(1+nu)/2
        minus=(1-nu)/2
        effect=plus*(gp@gp.conj().T)+minus*(gm@gm.conj().T)
        acc=w@np.kron(effect/4,effect/4)@w.T
        p=float(np.trace(acc).real)
        fidelity=float(np.vdot(coords,acc@coords).real/p)
        assert abs(p-(3-nu**2)/32)<1e-14
        assert abs(fidelity-(1+nu)**2/(2*(3-nu**2)))<1e-14
        rows.append({"visibility":nu,"exterior_probability":round(p,10),
                     "conditional_true_graph_fidelity":round(fidelity,10)})
    return {"round":2711,"independent_uses":independent,"shared_hidden_axis":0,
            "anisotropic_exact_support_yield":round(.39*.81/16,10),"wrong_band_checks":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("independent_results.json")
    result=run()
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2711 independent checks passed")
