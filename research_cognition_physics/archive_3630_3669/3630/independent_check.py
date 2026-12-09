"""Physical sublattice termination: shear-induced edge charge and its time cost."""
import json
import math
import sys
from pathlib import Path

import numpy as np


M,H,KY=.55,.4,2*math.pi/3


def g(s):
    # Fixed physical material axes and the two registered distance calibrations.
    plus=1-1.5*s+.45*s*s
    minus=.48+.30*s+.12*s*s
    return .75+plus*np.exp(1j*KY)+minus*np.exp(-1j*KY)


def matrix(L,s):
    T=H*np.eye(L,L+1,dtype=complex)
    T[np.arange(L),1+np.arange(L)]=g(s)
    return np.block([[M*np.eye(L+1),T.conj().T],[T,-M*np.eye(L)]])


def mode(L,s):
    a=(-H/g(s))**np.arange(L+1)
    a/=np.linalg.norm(a)
    return np.r_[a,np.zeros(L)]


def edge_data(L,s):
    h=matrix(L,s)
    u=mode(L,s)
    E,V=np.linalg.eigh(h)
    i=int(np.argmin(abs(E-M)))
    np.testing.assert_allclose(h@u,M*u,atol=3e-14)
    np.testing.assert_allclose(abs(np.vdot(V[:,i],u)),1.,atol=3e-13)
    p=abs(u[:L+1])**2
    smallest=(H-abs(g(s)))**2+4*H*abs(g(s))*math.sin(math.pi/(2*(L+1)))**2
    gap=smallest/(math.sqrt(M*M+smallest)+M)
    np.testing.assert_allclose(E[i+1]-E[i],gap,atol=3e-14)
    return {"shear":s,"intercell_amplitude_abs":float(abs(g(s))),
            "energy":float(E[i]),"next_line_gap":float(gap),"centre_cell":float(p@np.arange(L+1)),
            "right_half_probability":float(np.sum(p[L//2+1:])),
            "left_end_probability":float(p[0]),"right_end_probability":float(p[-1])}


def sample(L,critical):
    s0,s1=0.,.12
    e0=edge_data(L,s0)
    e1=edge_data(L,s1)
    u=mode(L,s0)
    h1=matrix(L,s1)
    moved=h1@u-M*u
    var=float(np.vdot(moved,moved).real)
    np.testing.assert_allclose(np.vdot(u,h1@u),M,atol=3e-14)
    np.testing.assert_allclose(var,abs(g(s1)-g(s0))**2*(1-e0["left_end_probability"]),atol=3e-14)
    weight=float(abs(np.vdot(mode(L,s1),u))**2)
    E,V=np.linalg.eigh(h1)
    p=abs(V.conj().T@u)**2
    np.testing.assert_allclose(p[np.argmin(abs(E-M))],weight,atol=3e-14)
    mean=float(p@(E-M))
    np.testing.assert_allclose(mean,0.,atol=1e-14)
    charge=e1["right_half_probability"]-e0["right_half_probability"]
    travel=e1["centre_cell"]-e0["centre_cell"]
    smallest=(H*math.sin(math.pi/(L+1)))**2
    gap_min=smallest/(math.sqrt(M*M+smallest)+M)
    return {"L_B_sites":L,"sites_total":2*L+1,"samples":[e0,edge_data(L,critical),e1],
            "minimum_gap_over_sweep":gap_min,
            "adiabatic_charge_across_central_cut":charge,"mean_cell_shift":travel,
            "time_lower_bound_if_B_weight_never_exceeds_1_percent":travel/(2*abs(g(s0))*math.sqrt(.01*.99)),
            "sudden_mean_work":mean,"sudden_work_variance":var,
            "sudden_final_edge_weight":weight,"sudden_lower_band_weight":float(p[E<0].sum())}


def compute():
    lo,hi=0.,.12
    for _ in range(65):
        mid=(lo+hi)/2
        if abs(g(mid))>H: lo=mid
        else: hi=mid
    sc=(lo+hi)/2
    return {"ky":KY,"m":M,"onsite_h":H,"critical_shear":sc,
            "rows":[sample(n,sc) for n in [12,24,48]]}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=2e-12,rtol=2e-12))


if __name__=="__main__":
    out=Path(__file__).with_name("independent_results.json")
    d=compute()
    if "--check" in sys.argv:
        assert equal(d,json.loads(out.read_text(encoding="utf-8")))
        print("3630 independent OK: exact termination state, charge travel, speed bound and quench work")
    else:
        out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
