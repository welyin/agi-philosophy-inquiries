"""Movable filled-ring support, independent elastic clock and finite neutral-mode ratios."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def ring_kernel():
    path=HERE.parent/"3344"/"independent_check.py"
    spec=importlib.util.spec_from_file_location("previous_neutral_ring_spectrum",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def filled_face(angles,hop):
    # Direct sixteen-orbital spectrum, with the entire holonomy on one ring edge.
    h=np.zeros((16,16),complex)
    for i in range(4):
        j=(i+1)%4
        edge=np.diag(np.exp(1j*angles)) if i==3 else np.eye(4)
        a,b=slice(4*i,4*i+4),slice(4*j,4*j+4)
        h[b,a]=-hop*edge
        h[a,b]=-hop*edge.conj().T
    levels=np.linalg.eigvalsh(h)
    return float(levels[:4].sum()),float(levels[4]-levels[3])


def equilibrium(cfg,theta):
    B,A=cfg["repulsive_coefficient"],cfg["bare_attractive_coefficient"]
    lam,t0=cfg["inverse_decay_length"],cfg["hopping_at_reference"]
    mass=cfg["relative_mass"]
    penalty=4*(1-math.cos(theta/4))
    z=(A+(48-penalty)*t0)/(2*B)
    s=-math.log(z)/lam
    def potential(q):
        factor=math.exp(-lam*q)
        flat=filled_face(np.zeros(4),t0*factor)[0]
        biased=filled_face(theta*np.array([1,-1,0,0]),t0*factor)[0]
        return B*factor**2-A*factor+5*flat+biased
    h=1.e-4
    assert abs((potential(s+h)-potential(s-h))/(2*h))<2e-6
    K=2*B*lam**2*z*z
    assert abs((potential(s+h)-2*potential(s)+potential(s-h))/h**2-K)<2e-5
    curvature_H=t0*z*math.cos(theta/4)/8
    mixing=-lam*t0*z*math.sin(theta/4)/math.sqrt(2)
    assert curvature_H-mixing**2/K>0
    return {"z":z,"displacement":s,"length":cfg["reference_support_length"]+s,
            "elastic_curvature":K,"mechanical_clock":math.sqrt(K/mass),
            "vertical_flat_ring_gap":filled_face(np.zeros(4),t0*z)[1],
            "source_cost_at_reference":penalty*t0,"initial_outward_force":lam*penalty*t0,
            "energy_above_new_minimum_at_release":B*(1-z)**2,
            "minimum_cost_relative_to_zero_field":penalty*t0-B*(1-z)**2,
            "H_curl_stiffness_after_static_relaxation":curvature_H-mixing**2/K,
            "minimum_fast_gap":filled_face(theta*np.array([1,-1,0,0]),t0*z)[1]}


def release(cfg,bg):
    B,M=cfg["repulsive_coefficient"],cfg["relative_mass"]
    l=cfg["inverse_decay_length"]
    z=bg["z"]
    energy=bg["energy_above_new_minimum_at_release"]
    true_half=math.pi/(l*math.sqrt(2*(B*z*z-energy)/M))
    def acc(q):
        v=math.exp(-l*q)
        return 2*l*B*v*(v-z)/M
    s,p=0.,0.
    dt=true_half/2400
    for _ in range(2400):
        p+=dt*acc(s)/2
        s+=dt*p
        p+=dt*acc(s)/2
    far=-math.log(2*z-1)/l
    assert abs(s-far)<1e-10 and abs(p)<1e-11
    return {"half_period":true_half,"farthest_displacement":s,"far_endpoint_velocity":p}


def frequencies(module,cfg,theta,hop):
    # H_fast(hop)=hop H_fast(1); K_hop(w)=hop K_1(w/hop) exactly in linear response.
    module.INERTIA=cfg["rotor_inertia"]*hop
    module.N=cfg["sites"]
    v=np.pi*np.array(cfg["internal_angles_over_pi"])
    result={}
    for n in cfg["mode_indices"]:
        table={}
        for axis in (0,2):
            values=module.spectra(axis,n,theta,v)["readouts"]
            for label in ("Y","Z"):
                table[label+"xz"[axis//2]]=hop*values["y"+label]["principal_frequency"]
        result[str(n)]=table
    return result


def compute(cfg):
    theta,t0=cfg["flux"],cfg["hopping_at_reference"]
    ref=equilibrium(cfg,0.)
    bg=equilibrium(cfg,theta)
    kern=ring_kernel()
    original=frequencies(kern,cfg,0.,t0*ref["z"])
    loaded=frequencies(kern,cfg,theta,t0*bg["z"])
    clock_ratio=bg["mechanical_clock"]/ref["mechanical_clock"]
    ruler_ratio=bg["length"]/ref["length"]
    rows={}
    for n,vals in loaded.items():
        by_clock={k:w/original[n][k]/clock_ratio for k,w in vals.items()}
        rows[n]={"frequencies":vals,"omega_over_mechanical_clock":{k:w/bg["mechanical_clock"] for k,w in vals.items()},
                 "clock_ratio_relative_to_zero_flux":by_clock,
                 "speed_in_local_lengths_per_tick_relative_to_zero":{k:r/ruler_ratio for k,r in by_clock.items()},
                 "direction_double_ratio":by_clock["Yx"]/by_clock["Yz"]*by_clock["Zz"]/by_clock["Zx"]}
    return {"empty_support_displacement":-math.log(cfg["bare_attractive_coefficient"]/(2*cfg["repulsive_coefficient"]))/cfg["inverse_decay_length"],
            "zero_flux":ref,"loaded":bg,"clock_ratio":clock_ratio,"ruler_ratio":ruler_ratio,
            "closed_release_from_old_length":release(cfg,bg),"wave_readouts":rows}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-8,abs_tol=4e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    result=compute(cfg)
    path=HERE/"results.json"
    if p.parse_args().check:
        assert equal(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3345 elastic support, actual clock, finite ring frequencies and released trajectory verified")
