"""Real four-site ring coupled to an actual shape-flip link at each site."""
import json
import math
import sys
from pathlib import Path

import numpy as np


J, OMEGA = 1., .65
SINGLE = np.array([1.,0.,0.,0.])
UNIFORM = np.full(4,.25)


def apparatus(weights,g,phi):
    H = np.zeros((8,8),complex)
    for s,z in enumerate([1,-1]):
        for j,w in enumerate(weights):
            i, k = 4*s+j, 4*s+(j+1)%4
            H[k,i] = -J*np.exp(1j*(phi/4+z*g*w))
            H[i,k] = H[k,i].conj()
    H[4:,:4] = H[:4,4:] = -OMEGA*np.eye(4)/2
    return H


def evolution(H,orbital,t):
    E,V = np.linalg.eigh(H)
    psi = V @ (np.exp(-1j*E*t)*(V[:4].conj().T @ orbital))
    return {"P_flip":float(np.linalg.norm(psi[4:])**2),
            "P_flip_and_site_2":float(abs(psi[6])**2),
            "P_site_2":float(abs(psi[6])**2+abs(psi[2])**2)}


def sample(g,phi):
    H = [apparatus(w,g,phi) for w in [SINGLE,UNIFORM]]
    E = [np.linalg.eigvalsh(h) for h in H]
    for sl in [slice(0,4),slice(4,8)]:
        np.testing.assert_allclose(np.linalg.eigvalsh(H[0][sl,sl]),
                                   np.linalg.eigvalsh(H[1][sl,sl]),atol=2e-14)
    phase = g*np.r_[0,np.cumsum((UNIFORM-SINGLE)[:-1])]
    W = np.diag(np.exp(1j*np.r_[phase,-phase]))
    completed = H[1].copy()
    completed[:4,4:] = np.diag(-OMEGA*np.exp(2j*phase)/2)
    completed[4:,:4] = completed[:4,4:].conj().T
    gauge_error = np.max(abs(W @ H[0] @ W.conj().T - completed))
    assert gauge_error < 2e-15
    difference = np.mean(E[0]**4)-np.mean(E[1]**4)
    expected = J**2*OMEGA**2/4*(3+math.cos(2*g)-4*math.cos(g/2))
    assert abs(difference-expected)<3e-14
    k = math.pi/2
    times = [2., math.pi/OMEGA]
    results={}
    for name,psi in [("at_site_zero",np.eye(4)[0]),
                     ("plane_k_pi_over_2",np.exp(1j*k*np.arange(4))/2)]:
        rows=[]
        for t in times:
            a,b = [evolution(h,psi,t) for h in H]
            if name=="plane_k_pi_over_2":
                detuning=-4*J*math.sin(k-phi/4)*math.sin(g/4)
                gap=math.hypot(detuning,OMEGA)
                assert abs(b["P_flip"]-(OMEGA/gap*math.sin(gap*t/2))**2)<2e-14
            if abs(g-math.pi)<1e-13:
                assert abs(a["P_flip"]-math.sin(OMEGA*t/2)**2)<2e-14
            rows.append({"t":t,"concentrated":a,"uniform":b})
        results[name]=rows
    return {"g":g,"phi":phi,"gauge_completion_error":float(gauge_error),
            "normalised_fourth_moment_fixed_minus_uniform":float(difference),
            "mixed_face_angles_concentrated":(2*g*SINGLE).tolist(),
            "mixed_face_angles_uniform":(2*g*UNIFORM).tolist(),"readouts":results}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=1e-12,rtol=1e-12))


if __name__=="__main__":
    data={"J":J,"Omega":OMEGA,"samples":[sample(.72,.38),sample(math.pi,0.)],
          "pi_uniform_k_pi_over_2_flip_bound":OMEGA**2/(OMEGA**2+8*J**2),
          "pi_uniform_local_flip_bound":.5*(1+OMEGA**2/(OMEGA**2+8*J**2))}
    path=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert same(data,json.loads(path.read_text(encoding="utf-8")))
        print("3622 independent OK: mixed plaquettes, exact time evolution and moving-frame completion")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
