"""Correlated-in-u finite contrasts of two published fits to one lattice ensemble."""
import argparse
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
U,V=.1,.4
M_PI=.169
SIGMA_M=.001
PARAMS={
    "gluon":{"a":(-2.57,.84),"mass":(.538,.065),"z":[(-.303,.028),(2.20,.30),(-5.2,1.1)]},
    "quark":{"a":(-1.30,.49),"mass":(.81,.14),"z":[(-.378,.043),(1.49,.45),(-1.1,1.7)]}
}


def zvalue(u,mpi):
    cut=4*mpi**2
    root=(cut*(cut+4.))**.25
    return (sqrt(cut+u)-root)/(sqrt(cut+u)+root)


def zbox(u):
    # Independent bounds on the two positive arguments, covering every allowed mass.
    low,high=[4*m**2 for m in (M_PI-2*SIGMA_M,M_PI+2*SIGMA_M)]
    a,b=(sqrt(low+u),sqrt(high+u))
    rl,rh=(low*(low+4))**.25,(high*(high+4))**.25
    return [(a-rh)/(a+rh),(b-rl)/(b+rl)]


def rectangle(v):
    mean,spread=v
    return [mean-2*spread,mean+2*spread]


def added(x):
    return [sum(e[0] for e in x),sum(e[1] for e in x)]


def mul(a,b):
    vals=[s*t for s,t in itertools.product(a,b)]
    return [min(vals),max(vals)]


def h(u,mass):
    return (mass*mass/(mass*mass+u))**2


def evaluate():
    w1,w2=zbox(U),zbox(V)
    assert w1[1]<w2[0]<w2[1]<0
    du=[w2[0]-w1[1],w2[1]-w1[0]]
    du2=[w2[1]**2-w1[0]**2,w2[0]**2-w1[1]**2]
    zs=[[p["z"][j] for p in PARAMS.values()] for j in range(3)]
    zc=[sum(c for c,d in row) for row in zs]
    zcoef=[added([rectangle(k) for k in row]) for row in zs]
    zb=added([mul(zcoef[1],du),mul(zcoef[2],du2)])
    stationary=(V-(V/U)**(1/3)*U)/((V/U)**(1/3)-1)
    db=[]
    for p in PARAMS.values():
        left,right=rectangle(p["mass"])
        candidates=[left,right]
        if left<sqrt(stationary)<right:
            candidates.append(sqrt(stationary))
        hs=[h(U,l)-h(V,l) for l in candidates]
        ab=rectangle(p["a"])
        db.append(mul([-ab[1],-ab[0]],[min(hs),max(hs)]))
    total_dipole=added(db)
    finite={}
    for u in (0.,U,V,2.):
        z=zvalue(u,M_PI)
        finite[str(u)]={"z":z,"D_z":float(np.polynomial.polynomial.polyval(z,zc)),
                        "D_dipole":sum(p["a"][0]*h(u,p["mass"][0]) for p in PARAMS.values())}
    cz=finite[str(V)]["D_z"]-finite[str(U)]["D_z"]
    cd=finite[str(V)]["D_dipole"]-finite[str(U)]["D_dipole"]
    assert 0<zb[0]<cz<zb[1] and 0<total_dipole[0]<cd<total_dipole[1]
    # Independent grid confirms the conservative common-mass interval calculation.
    grid=[]
    for m in np.linspace(M_PI-.002,M_PI+.002,65):
        q1,q2=zvalue(U,m),zvalue(V,m)
        for c1,c2 in itertools.product(zcoef[1],zcoef[2]):
            grid.append(c1*(q2-q1)+c2*(q2*q2-q1*q1))
    assert min(grid)>=zb[0] and max(grid)<=zb[1]
    turn=-zc[1]/(2*zc[2])
    cut=4*M_PI**2
    turn_u=sqrt(cut*(cut+4))*((1+turn)/(1-turn))**2-cut
    return {"finite_u_GeV2":finite,"contrast_D_at_minus_0.4_minus_D_at_minus_0.1":{
                "dipole_center":cd,"dipole_all_parameters_two_width_box":total_dipole,
                "z_center":cz,"z_conservative_all_parameters_and_mass_two_width_box":zb},
            "quadratic_z_central_UV_limit":sum(zc),"quadratic_z_central_turning_u_GeV2":turn_u,
            "z_coefficients_total":zc}


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:
            verify(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,atol=2e-12,rtol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=evaluate()
    target=HERE/"independent_results.json"
    if args.write:
        with target.open("x",encoding="utf-8") as f:
            json.dump(result,f,allow_nan=False,indent=2)
            f.write("\n")
    else:
        verify(result,json.loads(target.read_text(encoding="utf-8")))
        print("3013 independent: same-ensemble finite contrasts and quadratic-z UV obstruction verified")
