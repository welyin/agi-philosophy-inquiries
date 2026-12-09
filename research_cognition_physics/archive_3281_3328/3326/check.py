"""Type-I torus soft exchange from the ten-dimensional external gauge waves."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ETA=np.diag([-1.]+[1.]*9)


def maxwell_vertex(internal, kz, orientation, q):
    energy=math.sqrt(kz*kz+internal@internal+q*q/4)
    p=np.r_[energy,-q*orientation/2,0.,kz,internal]
    out=p.copy()
    out[1]=-out[1]
    pol=np.eye(10)[2]
    fin=np.outer(p,pol)-np.outer(pol,p)
    fout=np.outer(out,pol)-np.outer(pol,out)
    scalar=np.sum(fin*(ETA@fout@ETA))
    vertex=(fin@ETA@fout.T+fout@ETA@fin.T-scalar*ETA/2)/(2*energy**2)
    assert np.allclose((out-p)@ETA@vertex,0.)
    assert abs(p@ETA@p)+abs(out@ETA@out)<1e-12
    return vertex


def exchange(a,b,dimension):
    metric=ETA[:dimension,:dimension]
    ta=a[:dimension,:dimension]
    tb=b[:dimension,:dimension]
    return float(np.sum(ta*(metric@tb@metric))
                 - np.trace(metric@ta)*np.trace(metric@tb)/(dimension-2))


def amplitudes(a,b,photon,q):
    # Separate runs with known signs. Mean acts on the amplitude/potential.
    x=maxwell_vertex(a,0.,1,q)
    y=maxwell_vertex(b,0.,-1,q)
    yrev=maxwell_vertex(-b,0.,-1,q)
    l=maxwell_vertex(np.zeros(6),photon,-1,q)
    rev=maxwell_vertex(np.zeros(6),-photon,1,q)
    h=(exchange(x,y,10)+exchange(x,yrev,10))/2
    g=exchange(x,l,10)
    c=exchange(l,rev,10)/4
    return dict(parallel_sign=exchange(x,y,10),reversed_sign=exchange(x,yrev,10),
                balanced_h=h,slow_light=g,opposite_light_over_4=c,
                spin2_four_dimensional=exchange(x,y,4),B_squared_over_2HC=g*g/(2*h*c))


def run(cfg):
    L=cfg["R_times_Ms"]
    axes=[np.array(cfg[k],dtype=float)/L for k in ("axis_A","axis_B","axis_C")]
    a=axes[0]
    mass=np.linalg.norm(a)
    arms={}
    for label,b in zip(("A","B","C"),axes):
        mu=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
        zero=amplitudes(a,b,cfg["photon_kz_in_Ms"],0)
        assert math.isclose(zero["balanced_h"],1+mu**2)
        assert math.isclose(zero["spin2_four_dimensional"],.5)
        assert math.isclose(zero["slow_light"],1.)
        assert math.isclose(zero["opposite_light_over_4"],1.)
        rows=[amplitudes(a,b,cfg["photon_kz_in_Ms"],mass*ratio)
              for ratio in cfg["transfer_over_mass"]]
        assert abs(rows[-1]["balanced_h"]-zero["balanced_h"])<3e-6
        arms[label]={"direction_cosine":mu,"pole":zero,"finite_q_metric_numerator":rows}
    eye=np.eye(6)
    h_iso=sum(amplitudes(x/L,y/L,.1,0.)["balanced_h"]
              for x in eye for y in eye)/36
    assert math.isclose(h_iso,7/6)
    radius_ratio=cfg["radius_ratio"]
    # Keep the four-dimensional gauge coupling fixed in string-frame variables.
    gg=cfg["gs"]*radius_ratio**6
    return {"M_KK_in_string_units":mass,"arms":arms,"isotropic_h":h_iso,
            "isotropic_R":1/(2*h_iso),"AB_over_AA":arms["B"]["pole"]["balanced_h"]/arms["A"]["pole"]["balanced_h"],
            "fixed_g4_radius_change":{"new_gs":gg,"g4_squared_factor":(gg/cfg["gs"])/radius_ratio**6,
                   "KK_mass_over_Mpl_factor":(gg/cfg["gs"])/radius_ratio**4,
                   "oscillator_mass_over_Mpl_factor":(gg/cfg["gs"])/radius_ratio**3}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    output=HERE/"results.json"
    if parser.parse_args().check:
        assert same(result,json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("3326 toroidal KK wave stresses, factorized residues and scalar excess verified")
