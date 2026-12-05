import json
import sys
from pathlib import Path

import numpy as np


def calculate():
    q=Path(__file__).resolve().parent
    # Three actual 2-state objects: D and two equally spaced work bits. Store
    # middle = 10, upper = 11, lower = 00; act only on the two accessible edges.
    states=[(d,w1,w2) for d in (0,1) for w1 in (0,1) for w2 in (0,1)]
    h=np.zeros((8,8))
    for left,right in [((0,1,0),(1,0,0)),((1,1,0),(0,1,1))]:
        i,j=states.index(left),states.index(right)
        h[i,j]=h[j,i]=1
    E=np.diag([sum(x) for x in states])
    assert np.linalg.norm(h@E-E@h)==0
    x,v=np.linalg.eigh(h)
    u=(v*np.exp(-1j*np.pi*x/2))@v.conj().T
    err=0.
    for d in (0,1):
        initial=states.index((d,1,0))
        dest=states.index((1-d,d,d))
        err=max(err,abs(1-abs(u[dest,initial])**2))
    assert err<1e-14
    bounds=[]
    for delta in np.linspace(-.01,.01,17):
        h2=np.array([[delta/2,1],[1,-delta/2]])
        lam,vec=np.linalg.eigh(h2)
        for t in np.linspace(.999,1.001,19):
            evo=(vec*np.exp(-1j*np.pi*t*lam/2))@vec.T
            bounds.append(1-float(abs(evo[0,1])**2))
    return dict(worst_flip_error_on_scan=max(bounds),ideal_joint_energy_commutator=0,
                decimal_ideal_receipts=[1.,1.],work_bits_final_if_cold=[0,0],work_bits_final_if_hot=[1,1])


if __name__=="__main__":
    d=calculate();f=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:
        old=json.loads(f.read_text(encoding="utf8"))
        for k in d:np.testing.assert_allclose(d[k],old[k],atol=1e-14,rtol=1e-12)
    else:f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2836 independent: eight-state exchange, real work stocks, full detuning and timing rectangle")
