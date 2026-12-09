"""Full triangle torus: loaded reconnection work and finite-frequency neutral port inductance."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SIZE=12
V=SIZE**2
TERMINALS={"A":(0,0),"B":(1,0),"C":(0,1),"D":(1,-1)}


def site(x,y):
    return (x%SIZE)*SIZE+(y%SIZE)


def graph(flip):
    edges=set()
    for x in range(SIZE):
        for y in range(SIZE):
            for dx,dy in ((1,0),(0,1),(1,-1)):
                edges.add(tuple(sorted((site(x,y),site(x+dx,y+dy)))))
    a,b,c,d=[site(*p) for p in TERMINALS.values()]
    if flip:
        edges.remove(tuple(sorted((a,b))))
        edges.add(tuple(sorted((c,d))))
    inc=np.zeros((len(edges),V))
    for row,(i,j) in enumerate(sorted(edges)):
        inc[row,i]=1.
        inc[row,j]=-1.
    L=inc.T@inc
    deg=np.diag(np.diag(L))
    ports=np.zeros((V,2))
    ports[a,0]=ports[c,1]=1.
    ports[b,0]=ports[d,1]=-1.
    assert len(edges)==3*V
    return inc,L,deg,ports


def energy_static(inc,L,ports):
    sol=np.linalg.solve(L+np.ones_like(L)/V,ports)
    R=ports.T@sol
    unit_flux_energies=[]
    energy_per_current=[]
    for j in range(2):
        unit_current=inc@sol[:,j]
        energy_per_current.append(float((unit_current@unit_current)/2))
        unit_flux_energies.append(float((unit_current@unit_current)/(2*R[j,j]**2)))
    assert np.max(abs(R-np.diag(np.diag(R))))<1e-14
    return {"effective_inductance_AB_CD":np.diag(R).tolist(),
            "cross_port_inductance":float(R[0,1]),"energy_at_unit_port_flux":unit_flux_energies,
            "energy_at_unit_port_current":energy_per_current}


def reactive(L,deg,ports,omega,extra_cap_at_E=0.):
    cap=np.full(V,.5)
    cap[site(2,1)]+=extra_cap_at_E
    A=deg-L
    K=omega/np.sin(omega)*(deg*np.cos(omega)-A)-np.diag(cap*omega**2)
    eig=np.linalg.eigvalsh(K)
    assert sum(eig<0)==1 and min(abs(eig))>1e-5
    Z=ports.T@np.linalg.solve(K,ports)
    return {"omega":omega,"point_extra_capacitance":extra_cap_at_E,
            "normalized_inductance_AB_CD":np.diag(Z).tolist(),"cross_port":float(Z[0,1]),
            "second_DtN_eigenvalue":float(eig[1])}


def results():
    rows={}
    for name,flip in (("AB_connected",False),("CD_connected",True)):
        inc,L,degree,ports=graph(flip)
        rows[name]={"static":energy_static(inc,L,ports),
                    "alternating_current":[reactive(L,degree,ports,w) for w in (.12,.28,.34)],
                    "unsymmetric_capacitor_test":reactive(L,degree,ports,.28,.5)}
    r0=np.array(rows["AB_connected"]["static"]["effective_inductance_AB_CD"])
    r1=np.array(rows["CD_connected"]["static"]["effective_inductance_AB_CD"])
    assert abs(r0[0]-(V-1)/(3*V))<1e-13
    assert abs(r1[0]-r0[0]/(1-r0[0]))<1e-13 and abs(r1[1]-r0[1]/(1+r0[1]))<1e-13
    delta_flux=.5*(1/r1-1/r0)
    delta_I=.5*(r1-r0)
    assert np.max(abs(delta_flux-[-.5,.5]))<1e-12
    return {"size":[SIZE,SIZE],"transmission_line_units":"length=Lprime=Cprime=Z0=tau=1",
            "identical_shunt_node_capacitance":.5,"port_orientations":["A minus B","C minus D"],
            "states":rows,"flip_at_unit_port_flux_delta_stored_energy":delta_flux.tolist(),
            "flip_at_unit_current_delta_stored_energy":delta_I.tolist(),
            "flip_at_unit_current_external_current_source_work":(2*delta_I).tolist(),
            "flip_at_unit_current_reversible_latch_work":(-delta_I).tolist()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    out=results()
    target=HERE/"independent_results.json"
    if opt.check:
        compare(out,json.loads(target.read_text(encoding="utf-8")))
        print("3427 independent --check passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
